#!/usr/bin/env python3
"""
FungiProt-AI: Unified Single-File Inference & Reporting Pipeline
Usage:
    python fungiprot_pipeline.py -i input.fasta -o results/my_run -t 16
"""

import argparse
import html
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TORCH_HOME", "/data/kanaka/ritesh/.cache/torch")

import esm
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.base import BaseEstimator, ClassifierMixin

import importlib.util
stage1 = None
if Path("scripts/01_validate_and_features.py").exists():
    _s1_spec = importlib.util.spec_from_file_location("stage1", "scripts/01_validate_and_features.py")
    stage1 = importlib.util.module_from_spec(_s1_spec)
    _s1_spec.loader.exec_module(stage1)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
AA_LIST = sorted(VALID_AA)
DIPEPTIDES = [a + b for a in AA_LIST for b in AA_LIST]


class TabularProteinMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims=(512, 128), dropout: float = 0.35):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SklearnTorchMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, task="binary", hidden_dims=(512, 128), dropout=0.35, **kwargs):
        self.task = task
        self.hidden_dims = hidden_dims
        self.dropout = dropout

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_.to(device).eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                bx = torch.tensor(X[i : i + 1024], dtype=torch.float32, device=device)
                logits = self.model_(bx)
                if self.task == "binary":
                    p1 = torch.sigmoid(logits).cpu().numpy().reshape(-1, 1)
                    out.append(np.hstack([1.0 - p1, p1]))
                elif self.task == "multiclass":
                    out.append(torch.softmax(logits, dim=1).cpu().numpy())
                else:
                    out.append(torch.sigmoid(logits).cpu().numpy())
        self.model_.cpu()
        return np.vstack(out)


def validate_sequence(seq: str, min_len: int = 30):
    s = re.sub(r"[\s\*]", "", seq.upper())
    if len(s) < min_len:
        return None, f"too_short ({len(s)} aa)"
    cleaned = "".join(c for c in s if c in VALID_AA)
    if len(cleaned) < min_len:
        return None, "too_many_non_standard_aa"
    return cleaned, "ok"


def extract_features(protein_id: str, seq: str) -> dict:
    pa = ProteinAnalysis(seq)
    aa_pct = pa.amino_acids_percent
    helix, turn, sheet = pa.secondary_structure_fraction()
    n = len(seq)
    dipep_counts = {dp: 0 for dp in DIPEPTIDES}
    for i in range(n - 1):
        dp = seq[i : i + 2]
        if dp in dipep_counts:
            dipep_counts[dp] += 1
    denom = max(n - 1, 1)

    nterm = seq[:30]
    hydro = set("AILMFVWY")
    pos = set("KRH")

    row = {
        "protein_id": protein_id,
        "length": n,
        "molecular_weight": pa.molecular_weight(),
        "isoelectric_point": pa.isoelectric_point(),
        "gravy": pa.gravy(),
        "aromaticity": pa.aromaticity(),
        "instability_index": pa.instability_index(),
        "helix_frac": helix,
        "turn_frac": turn,
        "sheet_frac": sheet,
        "nterm_hydro_frac": sum(c in hydro for c in nterm) / len(nterm),
        "nterm_pos_frac": sum(c in pos for c in nterm) / len(nterm),
    }
    for aa in AA_LIST:
        row[f"AAC_{aa}"] = aa_pct.get(aa, 0.0)
    for dp in DIPEPTIDES:
        row[f"DP_{dp}"] = dipep_counts[dp] / denom
    return row


def compute_esm2_embeddings(clean_records: list, max_len: int = 1022, stride: int = 512, batch_size: int = 16) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.eval().to(device)

    done = {}
    short_seqs = sorted([(r.id, str(r.seq)) for r in clean_records if len(r.seq) <= max_len], key=lambda x: len(x[1]))
    long_seqs = [(r.id, str(r.seq)) for r in clean_records if len(r.seq) > max_len]

    for start in range(0, len(short_seqs), batch_size):
        batch = short_seqs[start : start + batch_size]
        _, _, tokens = batch_converter(batch)
        tokens = tokens.to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            out = model(tokens, repr_layers=[33], return_contacts=False)
        reps = out["representations"][33].float()
        for i, (pid, seq) in enumerate(batch):
            done[pid] = reps[i, 1 : len(seq) + 1].mean(dim=0).cpu().numpy().astype(np.float32)

    for pid, seq in long_seqs:
        chunks = [seq[i : i + max_len] for i in range(0, len(seq), stride) if seq[i : i + max_len]]
        vecs = []
        for idx, ch in enumerate(chunks):
            _, _, tokens = batch_converter([(f"{pid}_{idx}", ch)])
            tokens = tokens.to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                out = model(tokens, repr_layers=[33], return_contacts=False)
            vecs.append(out["representations"][33][0, 1 : len(ch) + 1].float().mean(dim=0).cpu().numpy())
        done[pid] = np.mean(vecs, axis=0).astype(np.float32)

    return np.vstack([done[r.id] for r in clean_records]).astype(np.float32)


def run_blastp(query_fasta: str, out_tsv: str, db_prefix: str, threads: int) -> pd.DataFrame:
    cols = ["protein_id", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart", "send", "evalue", "bitscore", "stitle"]
    if not Path(f"{db_prefix}.pin").exists() and not Path(f"{db_prefix}.psq").exists():
        print(f"[WARN] BLAST DB not found at {db_prefix}; skipping BLASTp.")
        return pd.DataFrame(columns=cols + ["hit_accession"])
    subprocess.run([
        "blastp", "-query", query_fasta, "-db", db_prefix, "-out", out_tsv,
        "-evalue", "1e-5", "-max_target_seqs", "5", "-num_threads", str(threads),
        "-outfmt", "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore stitle",
    ], check=True)
    if Path(out_tsv).stat().st_size == 0:
        return pd.DataFrame(columns=cols + ["hit_accession"])
    df = pd.read_csv(out_tsv, sep="\t", names=cols)
    df["hit_accession"] = df["sseqid"].apply(lambda s: s.split("|")[1] if "|" in str(s) else str(s))
    return df


def run_hmmscan(query_fasta: str, out_domtbl: str, pfam_db: str, threads: int) -> pd.DataFrame:
    cols = ["pfam_name", "pfam_acc", "protein_id", "qlen", "evalue", "score", "ali_from", "ali_to", "description"]
    if not Path(pfam_db).exists():
        print(f"[WARN] Pfam DB not found at {pfam_db}; skipping HMMER.")
        return pd.DataFrame(columns=cols)
    subprocess.run(["hmmscan", "--cpu", str(threads), "-E", "1e-3", "--domtblout", out_domtbl, pfam_db, query_fasta], stdout=subprocess.DEVNULL, check=True)
    rows = []
    with open(out_domtbl, "r") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 23:
                continue
            rows.append({
                "pfam_name": parts[0],
                "pfam_acc": parts[1].split(".")[0],
                "protein_id": parts[3],
                "qlen": int(parts[5]),
                "evalue": float(parts[6]),
                "score": float(parts[7]),
                "ali_from": int(parts[17]),
                "ali_to": int(parts[18]),
                "description": " ".join(parts[22:]),
            })
    return pd.DataFrame(rows, columns=cols)


def parse_go_obo(obo_path: str) -> dict:
    meta, p = {}, Path(obo_path)
    if not p.exists():
        return meta
    cid, name, ns = None, "", ""
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line == "[Term]":
            if cid:
                meta[cid] = {"name": name, "namespace": ns}
            cid, name, ns = None, "", ""
        elif line.startswith("id: GO:"):
            cid = line.split("id: ")[1].strip()
        elif line.startswith("name: "):
            name = line.split("name: ")[1].strip()
        elif line.startswith("namespace: "):
            ns = line.split("namespace: ")[1].strip()
    if cid:
        meta[cid] = {"name": name, "namespace": ns}
    return meta


def parse_pfam2go(path: str) -> dict:
    mapping, p = {}, Path(path)
    if not p.exists():
        return mapping
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("!") or not line.strip():
            continue
        m_pf = re.search(r"Pfam:(PF\d+)", line)
        m_go = re.search(r"(GO:\d{7})", line)
        if m_pf and m_go:
            mapping.setdefault(m_pf.group(1), set()).add(m_go.group(1))
    return {k: sorted(v) for k, v in mapping.items()}


def build_html(results: list, input_fasta: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for d in results:
        pid = html.escape(d["protein_id"])
        doms = ", ".join(dict.fromkeys(x["pfam_name"] for x in d["pfam_domains"])) or "None"
        blast = f"{d['top_blast_hit']['hit_accession']} ({d['top_blast_hit']['pident']:.1f}%)" if d["top_blast_hit"] else "No Swiss-Prot hit"
        gos = "; ".join(f"{g['go_id']} ({g['name']}: {g['score']:.2f})" for g in (d["evidence_go_terms"] + d["ml_go_terms"])[:5]) or "None"
        rows.append(
            f"<tr><td><code>{pid}</code></td><td>{d['length']} aa</td><td>{d['cys_percent']:.2f}%</td>"
            f"<td>{html.escape(d['predicted_localization'])} ({d['localization_confidence']*100:.1f}%)</td>"
            f"<td>{d['effector_probability']:.4f} &middot; <strong>{html.escape(d['effector_classification'])}</strong></td>"
            f"<td>{html.escape(blast)}</td><td>{html.escape(doms)}</td><td>{html.escape(gos)}</td></tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>FungiProt-AI Report</title>
<style>body{{font-family:system-ui,sans-serif;margin:28px;color:#111}}table{{width:100%;border-collapse:collapse;font-size:.9rem}}
th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}}th{{background:#f5f5f5}}</style></head>
<body><h1>FungiProt-AI Functional Annotation Report</h1>
<p>Input: <code>{html.escape(input_fasta)}</code> &middot; Generated: {ts} &middot; Proteins: {len(results)}</p>
<table><thead><tr><th>Protein ID</th><th>Length</th><th>Cys%</th><th>Localization</th><th>Effector</th><th>BLASTp</th><th>Pfam</th><th>Top GO</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></body></html>"""


def main():
    parser = argparse.ArgumentParser(description="FungiProt-AI standalone end-to-end pipeline.")
    parser.add_argument("-i", "--input", required=True, help="Input protein FASTA")
    parser.add_argument("-o", "--output-dir", default="results/pipeline_run", help="Output directory")
    parser.add_argument("-t", "--threads", type=int, default=16, help="CPU threads for BLASTp/HMMER")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_records, phys_rows = [], []
    for rec in SeqIO.parse(args.input, "fasta"):
        pid = rec.id.split("|")[1] if "|" in rec.id else rec.id
        seq, _ = validate_sequence(str(rec.seq), min_len=30)
        if seq is None:
            continue
        clean_records.append(SeqRecord(Seq(seq), id=pid, description=rec.description))
        phys_rows.append(stage1.extract_features(pid, seq) if stage1 is not None else extract_features(pid, seq))

    if not clean_records:
        raise ValueError(f"No valid protein sequences (>=30 aa) found in {args.input}")

    clean_fasta = str(out_dir / "query_clean.fasta")
    SeqIO.write(clean_records, clean_fasta, "fasta")
    phys_df = pd.DataFrame(phys_rows)

    blast_df = run_blastp(clean_fasta, str(out_dir / "query_blastp.tsv"), "databases/uniprot/sprot_fungi_blastdb", args.threads)
    hmm_df = run_hmmscan(clean_fasta, str(out_dir / "query_pfam.domtblout"), "databases/pfam/Pfam-A.hmm", args.threads)
    go_meta = parse_go_obo("databases/go/go-basic.obo")
    pfam2go = parse_pfam2go("databases/go/pfam2go")

    sprot_path = Path("databases/uniprot/uniprot_sprot_fungi_annotations.tsv")
    sprot_ann = pd.read_csv(sprot_path, sep="\t").set_index("Entry") if sprot_path.exists() else None

    esm_mat = compute_esm2_embeddings(clean_records)
    esm_df = pd.DataFrame(esm_mat, columns=[f"esm2_{i}" for i in range(esm_mat.shape[1])])
    esm_df["protein_id"] = [r.id for r in clean_records]
    fused_df = phys_df.merge(esm_df, on="protein_id")

    sc1 = joblib.load("models/feature_scaler.joblib")
    X1 = sc1["scaler"].transform(fused_df[sc1["feature_cols"]].to_numpy(dtype=np.float32))
    eff_m1 = joblib.load("models/effector_classifier.joblib").predict_proba(X1)[:, 1]
    loc_b1 = joblib.load("models/localization_classifier.joblib")
    loc_m1 = loc_b1["model"].predict_proba(X1)
    loc_classes = list(loc_b1["label_encoder"].classes_)
    go_b1 = joblib.load("models/go_multilabel_classifier.joblib")
    go_m1 = go_b1["model"].predict_proba(X1)
    go_terms = go_b1["go_terms"]

    ens_path = Path("ensemble_model/ensemble_config.joblib")
    if ens_path.exists() and Path("model2/effector_classifier.joblib").exists():
        cfg = joblib.load(ens_path)
        sc2 = joblib.load("model2/feature_scaler.joblib")
        X2 = sc2["scaler"].transform(fused_df[sc2["feature_cols"]].to_numpy(dtype=np.float32))
        eff_m2 = joblib.load("model2/effector_classifier.joblib").predict_proba(X2)[:, 1]
        loc_m2 = joblib.load("model2/localization_classifier.joblib")["model"].predict_proba(X2)
        go_m2 = joblib.load("model2/go_multilabel_classifier.joblib")["model"].predict_proba(X2)
        w_e, w_l, w_g = cfg["effector"]["weight_model1_xgb"], cfg["localization"]["weight_model1_xgb"], cfg["go_predictor"]["weight_model1_lr"]
        eff_probs = w_e * eff_m1 + (1.0 - w_e) * eff_m2
        loc_probs = w_l * loc_m1 + (1.0 - w_l) * loc_m2
        go_probs = w_g * go_m1 + (1.0 - w_g) * go_m2
        ml_label = "Ensemble (XGBoost/LR + PyTorch MLP)"
    else:
        eff_probs, loc_probs, go_probs = eff_m1, loc_m1, go_m1
        ml_label = "Model 1 (XGBoost/LR)"

    intracellular_gos = {"GO:0005634", "GO:0005730", "GO:0000981", "GO:0003700", "GO:0005739"}
    detailed, summary_rows, md_lines = [], [], ["# FungiProt-AI Functional Annotation Report\n"]

    for i, rec in enumerate(clean_records):
        pid = rec.id
        prow = phys_df.iloc[i]
        cys_pct = float(prow["AAC_C"])
        pb = blast_df[blast_df["protein_id"] == pid].sort_values("evalue")
        top_blast = pb.iloc[0].to_dict() if len(pb) > 0 else None
        blast_gos = []
        if top_blast and sprot_ann is not None and top_blast["hit_accession"] in sprot_ann.index:
            raw = str(sprot_ann.loc[top_blast["hit_accession"], "Gene Ontology IDs"])
            blast_gos = [g.strip() for g in raw.split(";") if g.strip().startswith("GO:")]

        ph = hmm_df[hmm_df["protein_id"] == pid].sort_values("evalue")
        domains, domain_gos = [], set()
        for _, dr in ph.iterrows():
            mapped = pfam2go.get(dr["pfam_acc"], [])
            domain_gos.update(mapped)
            domains.append({"pfam_acc": dr["pfam_acc"], "pfam_name": dr["pfam_name"], "region": f"{dr['ali_from']}-{dr['ali_to']}", "evalue": dr["evalue"], "description": dr["description"]})

        loc_dict = {c: round(float(p), 4) for c, p in zip(loc_classes, loc_probs[i])}
        top_loc = max(loc_dict.items(), key=lambda x: x[1])
        suppress = (top_loc[0] == "Secreted" and top_loc[1] >= 0.90)

        ml_gos = []
        for gid, gp in sorted(zip(go_terms, go_probs[i]), key=lambda x: -x[1]):
            if suppress and gid in intracellular_gos:
                continue
            if gp >= 0.50 and len(ml_gos) < 8:
                info = go_meta.get(gid, {"name": gid, "namespace": ""})
                ml_gos.append({"go_id": gid, "name": info["name"], "aspect": info["namespace"], "score": round(float(gp), 4), "source": ml_label})

        ev_gos = []
        for gid in sorted(domain_gos.union(blast_gos if (top_blast and top_blast["pident"] >= 40.0) else [])):
            info = go_meta.get(gid, {"name": gid, "namespace": ""})
            ev_gos.append({"go_id": gid, "name": info["name"], "aspect": info["namespace"], "score": 1.0, "source": "Pfam2GO" if gid in domain_gos else "BLASTp"})

        eff_p = round(float(eff_probs[i]), 4)
        is_cys_rich = (int(prow["length"]) <= 250 and top_loc[0] == "Secreted" and top_loc[1] >= 0.90 and cys_pct >= 5.0)
        call = "High Effector Candidate" if eff_p >= 0.50 else ("Putative Cys-Rich Secreted Candidate" if is_cys_rich else ("Moderate / Secreted" if eff_p >= 0.20 else "Low / Non-Effector"))

        entry = {
            "protein_id": pid, "length": int(prow["length"]), "cys_percent": round(cys_pct, 2),
            "predicted_localization": top_loc[0], "localization_confidence": top_loc[1], "localization_probabilities": loc_dict,
            "effector_probability": eff_p, "effector_classification": call,
            "top_blast_hit": top_blast, "pfam_domains": domains, "evidence_go_terms": ev_gos, "ml_go_terms": ml_gos,
        }
        detailed.append(entry)
        summary_rows.append({
            "protein_id": pid, "length": entry["length"], "cys_percent": entry["cys_percent"],
            "predicted_localization": top_loc[0], "loc_confidence": top_loc[1],
            "effector_prob": eff_p, "effector_call": call,
            "top_blast_homolog": top_blast["stitle"][:70] if top_blast else "No Swiss-Prot hit",
            "pfam_domains": ";".join(dict.fromkeys(d["pfam_name"] for d in domains)) or "None",
        })
        md_lines.append(f"## `{pid}` ({entry['length']} aa | Cys {entry['cys_percent']:.2f}%)")
        md_lines.append(f"- **Localization:** `{top_loc[0]}` ({top_loc[1]:.2%}) | **Effector:** `{eff_p:.4f}` (**{call}**)")

    pd.DataFrame(summary_rows).to_csv(out_dir / "predictions_summary.csv", index=False)
    (out_dir / "predictions_detailed.json").write_text(json.dumps(detailed, indent=2))
    (out_dir / "FungiProt_Report.md").write_text("\n".join(md_lines))
    (out_dir / "FungiProt_Report.html").write_text(build_html(detailed, args.input), encoding="utf-8")
    print(f"Done -> {out_dir / 'FungiProt_Report.html'}")


if __name__ == "__main__":
    main()
