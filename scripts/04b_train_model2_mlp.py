#!/usr/bin/env python3
"""
Stage 4B: Independent Orthogonal Model Family (PyTorch GPU Neural Networks) in model2/
Trains residual/regularized MLPs on the exact same 38,404 proteins, 1,717 features,
and 40%-identity MMseqs2 GroupKFold splits as models/ (XGBoost + OneVsRest LR)
to verify reproducibility, check for overfitting/leakage, and compare predictions.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from Bio import SeqIO
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularProteinMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims=(512, 128), dropout: float = 0.35):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SklearnTorchMLP(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible wrapper around PyTorch GPU MLP for binary, multiclass, or multilabel tasks."""
    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags.multi_class = (self.task == "multiclass")
        tags.classifier_tags.multi_label = (self.task == "multilabel")
        return tags

    def __init__(
        self,
        task: str = "binary",
        hidden_dims=(512, 128),
        dropout: float = 0.35,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 256,
        epochs: int = 18,
        pos_weight_cap: float = 25.0,
        random_state: int = 42,
    ):
        self.task = task
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.pos_weight_cap = pos_weight_cap
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        set_seed(self.random_state)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_t = torch.tensor(X, dtype=torch.float32)

        if self.task == "binary":
            self.classes_ = np.array([0, 1])
            out_dim = 1
            y_t = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
            n_pos = max(float(y.sum()), 1.0)
            n_neg = max(float(len(y) - y.sum()), 1.0)
            pw = torch.tensor([min(n_neg / n_pos, self.pos_weight_cap)], dtype=torch.float32, device=device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        elif self.task == "multiclass":
            self.classes_ = np.unique(y)
            out_dim = len(self.classes_)
            y_t = torch.tensor(y, dtype=torch.long)
            criterion = nn.CrossEntropyLoss()
        elif self.task == "multilabel":
            self.classes_ = np.arange(y.shape[1])
            out_dim = y.shape[1]
            y_t = torch.tensor(y, dtype=torch.float32)
            n_pos = np.maximum(y.sum(axis=0), 1.0)
            n_neg = np.maximum(len(y) - y.sum(axis=0), 1.0)
            pw = torch.tensor(np.minimum(n_neg / n_pos, self.pos_weight_cap), dtype=torch.float32, device=device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            raise ValueError(f"Unsupported task: {self.task}")

        model = TabularProteinMLP(X.shape[1], out_dim, hidden_dims=self.hidden_dims, dropout=self.dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=(len(ds) > self.batch_size))

        model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()

        # Move to CPU for clean serialization so model2 loads on any CPU or GPU machine
        self.model_ = model.eval().cpu()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_.to(device).eval()
        probs_list = []
        with torch.no_grad():
            for start in range(0, len(X), 1024):
                bx = torch.tensor(X[start : start + 1024], dtype=torch.float32, device=device)
                logits = self.model_(bx)
                if self.task == "binary":
                    p1 = torch.sigmoid(logits).cpu().numpy().reshape(-1, 1)
                    probs_list.append(np.hstack([1.0 - p1, p1]))
                elif self.task == "multiclass":
                    probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
                elif self.task == "multilabel":
                    probs_list.append(torch.sigmoid(logits).cpu().numpy())
        self.model_.cpu()
        return np.vstack(probs_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if self.task == "binary":
            return (probs[:, 1] >= 0.5).astype(int)
        elif self.task == "multiclass":
            return self.classes_[np.argmax(probs, axis=1)]
        return (probs >= 0.5).astype(int)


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
    return merged, phys_cols + esm_cols


def verify_on_unseen_test_proteins():
    """Compares models/ (XGBoost) vs model2/ (PyTorch MLP) on results/known_vs_unknown_test/."""
    test_fasta = Path("data/raw/known_vs_unknown_test.fasta")
    if not test_fasta.exists():
        return {}

    import importlib.util
    spec = importlib.util.spec_from_file_location("stage1", "scripts/01_validate_and_features.py")
    stage1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage1)

    spec5 = importlib.util.spec_from_file_location("stage5", "scripts/05_predict_protein.py")
    stage5 = importlib.util.module_from_spec(spec5)
    spec5.loader.exec_module(stage5)

    clean_records = []
    phys_rows = []
    for rec in SeqIO.parse(str(test_fasta), "fasta"):
        pid = rec.id.split("|")[1] if "|" in rec.id else rec.id
        seq, _ = stage1.validate_sequence(str(rec.seq), min_len=30)
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        clean_records.append(SeqRecord(Seq(seq), id=pid))
        phys_rows.append(stage1.extract_features(pid, seq))

    phys_df = pd.DataFrame(phys_rows)
    esm_mat = stage5.compute_esm2_embeddings(clean_records)
    esm_df = pd.DataFrame(esm_mat, columns=[f"esm2_{i}" for i in range(esm_mat.shape[1])])
    esm_df["protein_id"] = [r.id for r in clean_records]
    fused_df = phys_df.merge(esm_df, on="protein_id")

    # Model 1 (XGBoost)
    b1_scaler = joblib.load("models/feature_scaler.joblib")
    X1 = b1_scaler["scaler"].transform(fused_df[b1_scaler["feature_cols"]].to_numpy(dtype=np.float32))
    m1_eff = joblib.load("models/effector_classifier.joblib").predict_proba(X1)[:, 1]
    b1_loc = joblib.load("models/localization_classifier.joblib")
    m1_loc_p = b1_loc["model"].predict_proba(X1)
    m1_loc_c = list(b1_loc["label_encoder"].classes_)

    # Model 2 (PyTorch MLP)
    b2_scaler = joblib.load("model2/feature_scaler.joblib")
    X2 = b2_scaler["scaler"].transform(fused_df[b2_scaler["feature_cols"]].to_numpy(dtype=np.float32))
    m2_eff = joblib.load("model2/effector_classifier.joblib").predict_proba(X2)[:, 1]
    b2_loc = joblib.load("model2/localization_classifier.joblib")
    m2_loc_p = b2_loc["model"].predict_proba(X2)
    m2_loc_c = list(b2_loc["label_encoder"].classes_)

    comparison = {}
    print("\n=== 5. UNSEEN PROTEIN AGREEMENT CHECK (models/ XGBoost vs model2/ PyTorch MLP) ===")
    for i, rec in enumerate(clean_records):
        pid = rec.id
        l1_idx = int(np.argmax(m1_loc_p[i]))
        l2_idx = int(np.argmax(m2_loc_p[i]))
        comparison[pid] = {
            "model1_xgb_loc": f"{m1_loc_c[l1_idx]} ({m1_loc_p[i][l1_idx]:.2%})",
            "model2_mlp_loc": f"{m2_loc_c[l2_idx]} ({m2_loc_p[i][l2_idx]:.2%})",
            "model1_xgb_effector_prob": round(float(m1_eff[i]), 4),
            "model2_mlp_effector_prob": round(float(m2_eff[i]), 4),
        }
        print(
            f"Protein {pid}: "
            f"Loc [XGB={comparison[pid]['model1_xgb_loc']} vs MLP={comparison[pid]['model2_mlp_loc']}] | "
            f"Effector [XGB={m1_eff[i]:.4f} vs MLP={m2_eff[i]:.4f}]"
        )
    return comparison


def main():
    out_dir = Path("model2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. LOADING FUSED ESM-2 + PHYSICOCHEMICAL DATASET FOR MODEL2 (PYTORCH MLP) ===")
    df, feature_cols = load_fused_dataset()
    X_raw = df[feature_cols].to_numpy(dtype=np.float32)
    groups = df["cluster_id"].to_numpy()
    print(f"Dataset shape: {X_raw.shape[0]} proteins x {X_raw.shape[1]} features across {len(np.unique(groups))} clusters")

    gkf = GroupKFold(n_splits=5)
    m2_metrics = {}

    # ---------------------------------------------------------
    # TASK 1: Fungal Effector / Virulence (Calibrated PyTorch MLP)
    # ---------------------------------------------------------
    print("\n=== 2. TRAINING MODEL2 EFFECTOR CLASSIFIER (5-FOLD GROUP CV) ===")
    y_eff = df["is_effector_virulence"].to_numpy(dtype=int)
    oof_eff = np.zeros(len(y_eff), dtype=np.float32)

    for fold, (tr, va) in enumerate(gkf.split(X_raw, y_eff, groups), 1):
        fold_scaler = StandardScaler()
        X_tr = fold_scaler.fit_transform(X_raw[tr])
        X_va = fold_scaler.transform(X_raw[va])

        inner_splits = list(GroupKFold(n_splits=3).split(X_tr, y_eff[tr], groups[tr]))
        base_mlp = SklearnTorchMLP(task="binary", hidden_dims=(512, 128), dropout=0.35, epochs=18, random_state=100 + fold)
        cal_mlp = CalibratedClassifierCV(base_mlp, method="isotonic", cv=inner_splits)
        cal_mlp.fit(X_tr, y_eff[tr])
        oof_eff[va] = cal_mlp.predict_proba(X_va)[:, 1]

    eff_auroc = float(roc_auc_score(y_eff, oof_eff))
    eff_auprc = float(average_precision_score(y_eff, oof_eff))
    print(f"Model2 (MLP) Effector 5-Fold GroupCV -> AUROC: {eff_auroc:.4f} | AUPRC: {eff_auprc:.4f}")
    m2_metrics["effector"] = {"auroc": eff_auroc, "auprc": eff_auprc, "positives": int(y_eff.sum())}

    # Fit final production scaler + calibrated effector MLP on full dataset
    prod_scaler = StandardScaler()
    X_full = prod_scaler.fit_transform(X_raw)
    joblib.dump({"scaler": prod_scaler, "feature_cols": feature_cols}, out_dir / "feature_scaler.joblib")

    full_inner_splits = list(GroupKFold(n_splits=5).split(X_full, y_eff, groups))
    final_eff_base = SklearnTorchMLP(task="binary", hidden_dims=(512, 128), dropout=0.35, epochs=18, random_state=42)
    final_eff = CalibratedClassifierCV(final_eff_base, method="isotonic", cv=full_inner_splits)
    final_eff.fit(X_full, y_eff)
    joblib.dump(final_eff, out_dir / "effector_classifier.joblib")

    # ---------------------------------------------------------
    # TASK 2: Subcellular Localization (Multi-Class PyTorch MLP)
    # ---------------------------------------------------------
    print("\n=== 3. TRAINING MODEL2 SUBCELLULAR LOCALIZATION CLASSIFIER ===")
    known_mask = ~df["localization"].isin(["Unknown", "Other"])
    X_loc_raw = X_raw[known_mask]
    groups_loc = groups[known_mask]
    le_loc = LabelEncoder()
    y_loc = le_loc.fit_transform(df.loc[known_mask, "localization"])

    oof_loc = np.zeros(len(y_loc), dtype=int)
    for fold, (tr, va) in enumerate(gkf.split(X_loc_raw, y_loc, groups_loc), 1):
        fold_scaler = StandardScaler()
        X_tr = fold_scaler.fit_transform(X_loc_raw[tr])
        X_va = fold_scaler.transform(X_loc_raw[va])

        loc_mlp = SklearnTorchMLP(task="multiclass", hidden_dims=(512, 128), dropout=0.35, epochs=20, random_state=200 + fold)
        loc_mlp.fit(X_tr, y_loc[tr])
        oof_loc[va] = loc_mlp.predict(X_va)

    loc_f1 = float(f1_score(y_loc, oof_loc, average="macro"))
    print(f"Model2 (MLP) Localization 5-Fold GroupCV -> Macro-F1: {loc_f1:.4f} across {list(le_loc.classes_)}")
    m2_metrics["localization"] = {"macro_f1": loc_f1, "classes": list(le_loc.classes_)}

    final_loc = SklearnTorchMLP(task="multiclass", hidden_dims=(512, 128), dropout=0.35, epochs=20, random_state=42)
    final_loc.fit(X_full[known_mask], y_loc)
    joblib.dump({"model": final_loc, "label_encoder": le_loc}, out_dir / "localization_classifier.joblib")

    # ---------------------------------------------------------
    # TASK 3: Joint Multi-Label Gene Ontology (GO) MLP (Top 50 Terms)
    # ---------------------------------------------------------
    print("\n=== 4. TRAINING MODEL2 MULTI-LABEL GO CLASSIFIER (TOP 50 GO TERMS) ===")
    go_cols = [c for c in df.columns if c.startswith("GO:")]
    Y_go = df[go_cols].to_numpy(dtype=int)

    tr0, va0 = next(gkf.split(X_raw, Y_go[:, 0], groups))
    go_scaler = StandardScaler()
    X_tr0 = go_scaler.fit_transform(X_raw[tr0])
    X_va0 = go_scaler.transform(X_raw[va0])

    go_mlp_cv = SklearnTorchMLP(task="multilabel", hidden_dims=(512, 256), dropout=0.30, epochs=20, pos_weight_cap=10.0, random_state=42)
    go_mlp_cv.fit(X_tr0, Y_go[tr0])
    va_probs = go_mlp_cv.predict_proba(X_va0)
    go_micro_f1 = float(f1_score(Y_go[va0], (va_probs >= 0.5).astype(int), average="micro"))
    print(f"Model2 (MLP) GO Group-Holdout Micro-F1 (p>=0.5): {go_micro_f1:.4f}")
    m2_metrics["go_predictor"] = {"micro_f1_at_0_5": go_micro_f1, "num_terms": len(go_cols)}

    final_go = SklearnTorchMLP(task="multilabel", hidden_dims=(512, 256), dropout=0.30, epochs=20, pos_weight_cap=10.0, random_state=42)
    final_go.fit(X_full, Y_go)
    joblib.dump({"model": final_go, "go_terms": go_cols}, out_dir / "go_multilabel_classifier.joblib")

    with open(out_dir / "training_cv_metrics.json", "w") as fh:
        json.dump(m2_metrics, fh, indent=2)

    # Side-by-side comparison with Model 1 (models/)
    m1_path = Path("results/training_cv_metrics.json")
    unseen_cmp = verify_on_unseen_test_proteins()
    if m1_path.exists():
        m1_metrics = json.loads(m1_path.read_text())
        summary_cmp = {
            "model1_xgboost_lr": m1_metrics,
            "model2_pytorch_mlp": m2_metrics,
            "unseen_protein_comparison": unseen_cmp,
        }
        with open(out_dir / "comparison_report.json", "w") as fh:
            json.dump(summary_cmp, fh, indent=2)

        print("\n=== SIDE-BY-SIDE 5-FOLD 40%-ID GROUP CV SUMMARY ===")
        print(f"Effector AUROC      | Model1 (XGB): {m1_metrics['effector']['auroc']:.4f}  vs  Model2 (MLP): {m2_metrics['effector']['auroc']:.4f}")
        print(f"Effector AUPRC      | Model1 (XGB): {m1_metrics['effector']['auprc']:.4f}  vs  Model2 (MLP): {m2_metrics['effector']['auprc']:.4f}")
        print(f"Localization F1     | Model1 (XGB): {m1_metrics['localization']['macro_f1']:.4f}  vs  Model2 (MLP): {m2_metrics['localization']['macro_f1']:.4f}")
        print(f"GO Micro-F1 (>=0.5) | Model1 (LR) : {m1_metrics['go_predictor']['micro_f1_at_0_5']:.4f}  vs  Model2 (MLP): {m2_metrics['go_predictor']['micro_f1_at_0_5']:.4f}")

    print("\nAll Model 2 artifacts saved to model2/")


if __name__ == "__main__":
    main()
