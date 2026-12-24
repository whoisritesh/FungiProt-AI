#!/usr/bin/env python3
"""
Stage 4: Multi-Task Machine Learning Training with Leak-Free GroupKFold CV
Trains three calibrated predictors on fused features (1280-dim ESM-2 + 437-dim Physicochemical):
  1. Subcellular Localization Classifier (XGBoost multi-class, GroupKFold by 40%-ID cluster)
  2. Fungal Effector / Virulence Classifier (Calibrated XGBoost binary classifier, GroupKFold)
  3. Multi-Label Gene Ontology (GO) Predictor (OneVsRest LogisticRegression / Ridge-calibrated on top 50 GO terms)
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier


def load_fused_dataset():
    labels_df = pd.read_parquet("data/reference/fungi_training_labels.parquet")
    phys_df = pd.read_parquet("features/fungi_train_physicochemical.parquet")
    emb_data = np.load("embeddings/fungi_train_esm2.npz", allow_pickle=True)

    emb_df = pd.DataFrame(
        emb_data["embeddings"],
        columns=[f"esm2_{i}" for i in range(emb_data["embeddings"].shape[1])],
    )
    emb_df["protein_id"] = emb_data["ids"].astype(str)

    merged = labels_df.merge(phys_df, on="protein_id", how="inner").merge(emb_df, on="protein_id", how="inner")
    phys_cols = [c for c in phys_df.columns if c != "protein_id"]
    esm_cols = [c for c in emb_df.columns if c != "protein_id"]
    feature_cols = phys_cols + esm_cols
    return merged, feature_cols


def main():
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)

    print("=== 1. LOADING FUSED ESM-2 + PHYSICOCHEMICAL DATASET ===")
    df, feature_cols = load_fused_dataset()
    X_raw = df[feature_cols].to_numpy(dtype=np.float32)
    groups = df["cluster_id"].to_numpy()
    print(f"Dataset shape: {X_raw.shape[0]} proteins x {X_raw.shape[1]} features across {len(np.unique(groups))} clusters")

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, "models/feature_scaler.joblib")

    gkf = GroupKFold(n_splits=5)
    metrics_report = {}

    # ---------------------------------------------------------
    # TASK 1: Fungal Effector / Virulence Prediction (Calibrated XGBoost)
    # ---------------------------------------------------------
    print("\n=== 2. TRAINING EFFECTOR / VIRULENCE CLASSIFIER (5-FOLD GROUP CV) ===")
    y_eff = df["is_effector_virulence"].to_numpy(dtype=int)
    pos_weight = max((len(y_eff) - y_eff.sum()) / max(y_eff.sum(), 1), 1.0)

    oof_eff = np.zeros(len(y_eff), dtype=np.float32)
    for fold, (tr, va) in enumerate(gkf.split(X, y_eff, groups), 1):
        base_clf = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            scale_pos_weight=pos_weight,
            tree_method="hist",
            device="cuda",
            random_state=42 + fold,
            eval_metric="logloss",
        )
        cal_clf = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
        cal_clf.fit(X[tr], y_eff[tr])
        oof_eff[va] = cal_clf.predict_proba(X[va])[:, 1]

    eff_auroc = float(roc_auc_score(y_eff, oof_eff))
    eff_auprc = float(average_precision_score(y_eff, oof_eff))
    print(f"Effector 5-Fold GroupCV -> AUROC: {eff_auroc:.4f} | AUPRC: {eff_auprc:.4f}")
    metrics_report["effector"] = {"auroc": eff_auroc, "auprc": eff_auprc, "positives": int(y_eff.sum())}

    # Fit final production effector model on full dataset
    final_eff_base = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.6,
        scale_pos_weight=pos_weight,
        tree_method="hist",
        device="cuda",
        random_state=42,
        eval_metric="logloss",
    )
    final_eff = CalibratedClassifierCV(final_eff_base, method="isotonic", cv=5)
    final_eff.fit(X, y_eff)
    joblib.dump(final_eff, "models/effector_classifier.joblib")

    # ---------------------------------------------------------
    # TASK 2: Subcellular Localization Prediction (Known compartments)
    # ---------------------------------------------------------
    print("\n=== 3. TRAINING SUBCELLULAR LOCALIZATION CLASSIFIER ===")
    known_mask = ~df["localization"].isin(["Unknown", "Other"])
    X_loc = X[known_mask]
    groups_loc = groups[known_mask]
    le_loc = LabelEncoder()
    y_loc = le_loc.fit_transform(df.loc[known_mask, "localization"])

    oof_loc = np.zeros(len(y_loc), dtype=int)
    for fold, (tr, va) in enumerate(gkf.split(X_loc, y_loc, groups_loc), 1):
        loc_clf = XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.6,
            tree_method="hist",
            device="cuda",
            random_state=42 + fold,
            eval_metric="mlogloss",
        )
        loc_clf.fit(X_loc[tr], y_loc[tr])
        oof_loc[va] = loc_clf.predict(X_loc[va])

    loc_f1 = float(f1_score(y_loc, oof_loc, average="macro"))
    print(f"Localization 5-Fold GroupCV -> Macro-F1: {loc_f1:.4f} across classes {list(le_loc.classes_)}")
    metrics_report["localization"] = {"macro_f1": loc_f1, "classes": list(le_loc.classes_)}

    final_loc = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.6,
        tree_method="hist",
        device="cuda",
        random_state=42,
        eval_metric="mlogloss",
    )
    final_loc.fit(X_loc, y_loc)
    joblib.dump({"model": final_loc, "label_encoder": le_loc}, "models/localization_classifier.joblib")

    # ---------------------------------------------------------
    # TASK 3: Multi-Label Gene Ontology (GO) Prediction (Top 50 GO terms)
    # ---------------------------------------------------------
    print("\n=== 4. TRAINING MULTI-LABEL GO PREDICTOR (TOP 50 GO TERMS) ===")
    go_cols = [c for c in df.columns if c.startswith("GO:")]
    Y_go = df[go_cols].to_numpy(dtype=int)

    # Evaluate on fold 1 GroupKFold split for fast micro/macro F1 check
    tr0, va0 = next(gkf.split(X, Y_go[:, 0], groups))
    go_clf_cv = OneVsRestClassifier(LogisticRegression(C=0.5, max_iter=500, class_weight="balanced"), n_jobs=16)
    go_clf_cv.fit(X[tr0], Y_go[tr0])
    va_probs = go_clf_cv.predict_proba(X[va0])
    go_micro_f1 = float(f1_score(Y_go[va0], (va_probs >= 0.5).astype(int), average="micro"))
    print(f"GO Predictor Group-Holdout Micro-F1 (p>=0.5): {go_micro_f1:.4f}")
    metrics_report["go_predictor"] = {"micro_f1_at_0_5": go_micro_f1, "num_terms": len(go_cols)}

    final_go = OneVsRestClassifier(LogisticRegression(C=0.5, max_iter=500, class_weight="balanced"), n_jobs=16)
    final_go.fit(X, Y_go)
    joblib.dump({"model": final_go, "go_terms": go_cols}, "models/go_multilabel_classifier.joblib")

    with open("results/training_cv_metrics.json", "w") as fh:
        json.dump(metrics_report, fh, indent=2)
    print("\nAll models saved to models/ and metrics written to results/training_cv_metrics.json")


if __name__ == "__main__":
    main()
