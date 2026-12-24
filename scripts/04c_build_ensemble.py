#!/usr/bin/env python3
"""
Stage 4C: Leakage-Free Out-of-Fold Ensemble Optimization & Packaging (ensemble_model/)
Combines Model 1 (XGBoost + OneVsRest LR) and Model 2 (PyTorch GPU MLP) across the exact
same 5-fold 40%-identity MMseqs2 GroupKFold splits, optimizes per-task probability blend
weights on out-of-fold validation sets, and saves the unified ensemble configuration.
"""

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

spec_m2 = importlib.util.spec_from_file_location("m2_mod", "scripts/04b_train_model2_mlp.py")
m2_mod = importlib.util.module_from_spec(spec_m2)
spec_m2.loader.exec_module(m2_mod)


def optimize_binary_weight(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    best_w1, best_score = 1.0, -1.0
    for w1 in np.linspace(0.0, 1.0, 201):
        blend = w1 * p1 + (1.0 - w1) * p2
        # Optimize average of AUROC and AUPRC for imbalanced effector detection
        score = 0.5 * roc_auc_score(y_true, blend) + 0.5 * average_precision_score(y_true, blend)
        if score > best_score:
            best_score = score
            best_w1 = float(round(w1, 4))
    return best_w1


def optimize_multiclass_weight(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    best_w1, best_f1 = 0.5, -1.0
    for w1 in np.linspace(0.0, 1.0, 201):
        blend = w1 * p1 + (1.0 - w1) * p2
        preds = np.argmax(blend, axis=1)
        score = f1_score(y_true, preds, average="macro")
        if score > best_f1:
            best_f1 = score
            best_w1 = float(round(w1, 4))
    return best_w1


def optimize_multilabel_weight(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    best_w1, best_f1 = 0.5, -1.0
    for w1 in np.linspace(0.0, 1.0, 201):
        blend = w1 * p1 + (1.0 - w1) * p2
        preds = (blend >= 0.5).astype(int)
        score = f1_score(y_true, preds, average="micro")
        if score > best_f1:
            best_f1 = score
            best_w1 = float(round(w1, 4))
    return best_w1


def main():
    out_dir = Path("ensemble_model")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. LOADING FUSED DATASET FOR OUT-OF-FOLD ENSEMBLE BENCHMARK ===")
    df, feature_cols = m2_mod.load_fused_dataset()
    X_raw = df[feature_cols].to_numpy(dtype=np.float32)
    groups = df["cluster_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)

    # ---------------------------------------------------------
    # TASK 1: Effector / Virulence OOF Ensemble
    # ---------------------------------------------------------
    print("\n=== 2. COMPUTING 5-FOLD OOF PREDICTIONS: EFFECTOR / VIRULENCE ===")
    y_eff = df["is_effector_virulence"].to_numpy(dtype=int)
    oof_eff_m1 = np.zeros(len(y_eff), dtype=np.float32)
    oof_eff_m2 = np.zeros(len(y_eff), dtype=np.float32)

    for fold, (tr, va) in enumerate(gkf.split(X_raw, y_eff, groups), 1):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr])
        X_va = scaler.transform(X_raw[va])
        inner_splits = list(GroupKFold(n_splits=3).split(X_tr, y_eff[tr], groups[tr]))

        n_pos = max(int(y_eff[tr].sum()), 1)
        n_neg = max(int(len(y_eff[tr]) - n_pos), 1)
        xgb_base = xgb.XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=min(n_neg / n_pos, 25.0),
            tree_method="hist",
            device="cuda",
            eval_metric="logloss",
            random_state=100 + fold,
        )
        cal_m1 = CalibratedClassifierCV(xgb_base, method="isotonic", cv=inner_splits)
        cal_m1.fit(X_tr, y_eff[tr])
        oof_eff_m1[va] = cal_m1.predict_proba(X_va)[:, 1]

        mlp_base = m2_mod.SklearnTorchMLP(
            task="binary", hidden_dims=(512, 128), dropout=0.35, epochs=18, random_state=100 + fold
        )
        cal_m2 = CalibratedClassifierCV(mlp_base, method="isotonic", cv=inner_splits)
        cal_m2.fit(X_tr, y_eff[tr])
        oof_eff_m2[va] = cal_m2.predict_proba(X_va)[:, 1]

    w1_eff = optimize_binary_weight(y_eff, oof_eff_m1, oof_eff_m2)
    oof_eff_ens = w1_eff * oof_eff_m1 + (1.0 - w1_eff) * oof_eff_m2

    eff_res = {
        "weight_model1_xgb": w1_eff,
        "weight_model2_mlp": round(1.0 - w1_eff, 4),
        "model1_auroc": round(float(roc_auc_score(y_eff, oof_eff_m1)), 4),
        "model2_auroc": round(float(roc_auc_score(y_eff, oof_eff_m2)), 4),
        "ensemble_auroc": round(float(roc_auc_score(y_eff, oof_eff_ens)), 4),
        "model1_auprc": round(float(average_precision_score(y_eff, oof_eff_m1)), 4),
        "model2_auprc": round(float(average_precision_score(y_eff, oof_eff_m2)), 4),
        "ensemble_auprc": round(float(average_precision_score(y_eff, oof_eff_ens)), 4),
    }
    print(f"Effector Optimal Weights -> XGB: {w1_eff:.2f}, MLP: {1-w1_eff:.2f}")
    print(f"Effector AUROC -> M1: {eff_res['model1_auroc']} | M2: {eff_res['model2_auroc']} | Ensemble: {eff_res['ensemble_auroc']}")
    print(f"Effector AUPRC -> M1: {eff_res['model1_auprc']} | M2: {eff_res['model2_auprc']} | Ensemble: {eff_res['ensemble_auprc']}")

    # ---------------------------------------------------------
    # TASK 2: Subcellular Localization OOF Ensemble
    # ---------------------------------------------------------
    print("\n=== 3. COMPUTING 5-FOLD OOF PREDICTIONS: SUBCELLULAR LOCALIZATION ===")
    known_mask = ~df["localization"].isin(["Unknown", "Other"])
    X_loc_raw = X_raw[known_mask]
    groups_loc = groups[known_mask]
    le_loc = LabelEncoder()
    y_loc = le_loc.fit_transform(df.loc[known_mask, "localization"])
    n_classes = len(le_loc.classes_)

    oof_loc_m1 = np.zeros((len(y_loc), n_classes), dtype=np.float32)
    oof_loc_m2 = np.zeros((len(y_loc), n_classes), dtype=np.float32)

    for fold, (tr, va) in enumerate(gkf.split(X_loc_raw, y_loc, groups_loc), 1):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_loc_raw[tr])
        X_va = scaler.transform(X_loc_raw[va])

        xgb_loc = xgb.XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda",
            eval_metric="mlogloss",
            random_state=200 + fold,
        )
        xgb_loc.fit(X_tr, y_loc[tr])
        oof_loc_m1[va] = xgb_loc.predict_proba(X_va)

        mlp_loc = m2_mod.SklearnTorchMLP(
            task="multiclass", hidden_dims=(512, 128), dropout=0.35, epochs=20, random_state=200 + fold
        )
        mlp_loc.fit(X_tr, y_loc[tr])
        oof_loc_m2[va] = mlp_loc.predict_proba(X_va)

    w1_loc = optimize_multiclass_weight(y_loc, oof_loc_m1, oof_loc_m2)
    oof_loc_ens = w1_loc * oof_loc_m1 + (1.0 - w1_loc) * oof_loc_m2

    loc_res = {
        "weight_model1_xgb": w1_loc,
        "weight_model2_mlp": round(1.0 - w1_loc, 4),
        "model1_macro_f1": round(float(f1_score(y_loc, np.argmax(oof_loc_m1, axis=1), average="macro")), 4),
        "model2_macro_f1": round(float(f1_score(y_loc, np.argmax(oof_loc_m2, axis=1), average="macro")), 4),
        "ensemble_macro_f1": round(float(f1_score(y_loc, np.argmax(oof_loc_ens, axis=1), average="macro")), 4),
    }
    print(f"Localization Optimal Weights -> XGB: {w1_loc:.2f}, MLP: {1-w1_loc:.2f}")
    print(f"Localization Macro-F1 -> M1: {loc_res['model1_macro_f1']} | M2: {loc_res['model2_macro_f1']} | Ensemble: {loc_res['ensemble_macro_f1']}")

    # ---------------------------------------------------------
    # TASK 3: Gene Ontology (Top 50 GO Terms) Holdout Ensemble
    # ---------------------------------------------------------
    print("\n=== 4. COMPUTING GROUP-HOLDOUT PREDICTIONS: MULTI-LABEL GO ===")
    go_cols = [c for c in df.columns if c.startswith("GO:")]
    Y_go = df[go_cols].to_numpy(dtype=int)
    tr0, va0 = next(gkf.split(X_raw, Y_go[:, 0], groups))

    go_scaler = StandardScaler()
    X_tr0 = go_scaler.fit_transform(X_raw[tr0])
    X_va0 = go_scaler.transform(X_raw[va0])

    ovr_lr = OneVsRestClassifier(LogisticRegression(C=0.5, max_iter=500, class_weight="balanced"), n_jobs=8)
    ovr_lr.fit(X_tr0, Y_go[tr0])
    p_go_m1 = ovr_lr.predict_proba(X_va0)

    mlp_go = m2_mod.SklearnTorchMLP(
        task="multilabel", hidden_dims=(512, 256), dropout=0.30, epochs=20, pos_weight_cap=10.0, random_state=42
    )
    mlp_go.fit(X_tr0, Y_go[tr0])
    p_go_m2 = mlp_go.predict_proba(X_va0)

    w1_go = optimize_multilabel_weight(Y_go[va0], p_go_m1, p_go_m2)
    p_go_ens = w1_go * p_go_m1 + (1.0 - w1_go) * p_go_m2

    go_res = {
        "weight_model1_lr": w1_go,
        "weight_model2_mlp": round(1.0 - w1_go, 4),
        "model1_micro_f1": round(float(f1_score(Y_go[va0], (p_go_m1 >= 0.5).astype(int), average="micro")), 4),
        "model2_micro_f1": round(float(f1_score(Y_go[va0], (p_go_m2 >= 0.5).astype(int), average="micro")), 4),
        "ensemble_micro_f1": round(float(f1_score(Y_go[va0], (p_go_ens >= 0.5).astype(int), average="micro")), 4),
    }
    print(f"GO Optimal Weights -> OvR LR: {w1_go:.2f}, MLP: {1-w1_go:.2f}")
    print(f"GO Micro-F1 -> M1: {go_res['model1_micro_f1']} | M2: {go_res['model2_micro_f1']} | Ensemble: {go_res['ensemble_micro_f1']}")

    ensemble_cfg = {
        "effector": eff_res,
        "localization": loc_res,
        "go_predictor": go_res,
        "model1_dir": "models",
        "model2_dir": "model2",
    }
    joblib.dump(ensemble_cfg, out_dir / "ensemble_config.joblib")
    with open(out_dir / "ensemble_benchmark.json", "w") as fh:
        json.dump(ensemble_cfg, fh, indent=2)

    print("\nSaved unified ensemble configuration to ensemble_model/ensemble_config.joblib & ensemble_benchmark.json")


if __name__ == "__main__":
    main()
