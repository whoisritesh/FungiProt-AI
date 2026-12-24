#!/usr/bin/env python3
"""
Stage 6: Full-Proteome Uncharacterized Protein Batch Screen for Magnaporthe oryzae 70-15
Extracts all 'Uncharacterized protein' entries from data/raw/m_oryzae_70_15_proteome.fasta,
runs the FungiProt-AI Ensemble (BLASTp + HMMER Pfam-A + ESM-2 650M + XGBoost/LR + PyTorch MLP),
and ranks novel High Effector & Putative Cys-Rich Secreted Candidates.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd
from Bio import SeqIO

# Load Stage 1, Stage 4B (for Torch MLP unpickling), and Stage 5
spec1 = importlib.util.spec_from_file_location("stage1", "scripts/01_validate_and_features.py")
stage1 = importlib.util.module_from_spec(spec1)
spec1.loader.exec_module(stage1)

if Path("scripts/04b_train_model2_mlp.py").exists():
    spec_m2 = importlib.util.spec_from_file_location("m2_mod", "scripts/04b_train_model2_mlp.py")
    m2_mod = importlib.util.module_from_spec(spec_m2)
    spec_m2.loader.exec_module(m2_mod)
    sys.modules["__main__"].SklearnTorchMLP = m2_mod.SklearnTorchMLP
    sys.modules["__main__"].TabularProteinMLP = m2_mod.TabularProteinMLP

spec5 = importlib.util.spec_from_file_location("stage5", "scripts/05_predict_protein.py")
stage5 = importlib.util.module_from_spec(spec5)
spec5.loader.exec_module(stage5)


def extract_uncharacterized_fasta(proteome_fasta: str, out_fasta: str) -> int:
    kept = []
    seen = set()
    for rec in SeqIO.parse(proteome_fasta, "fasta"):
        if "uncharacterized protein" not in rec.description.lower():
            continue
        acc = rec.id.split("|")[1] if "|" in rec.id else rec.id
        if acc in seen:
            continue
        valid_seq, _ = stage1.validate_sequence(str(rec.seq), min_len=30)
        if valid_seq is None:
            continue
        seen.add(acc)
        kept.append(rec)

    Path(out_fasta).parent.mkdir(parents=True, exist_ok=True)
    SeqIO.write(kept, out_fasta, "fasta")
    return len(kept)


def main():
    parser = argparse.ArgumentParser(description="Batch screen all uncharacterized proteins in M. oryzae 70-15.")
    parser.add_argument("-p", "--proteome", default="data/raw/m_oryzae_70_15_proteome.fasta")
    parser.add_argument("-o", "--output-dir", default="results/m_oryzae_uncharacterized_screen")
    parser.add_argument("-t", "--threads", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unchar_fasta = "data/processed/m_oryzae_uncharacterized.fasta"

    print("=== 1. EXTRACTING UNCHARACTERIZED PROTEINS FROM M. ORYZAE 70-15 PROTEOME ===")
    n_unchar = extract_uncharacterized_fasta(args.proteome, unchar_fasta)
    print(f"Extracted {n_unchar} valid uncharacterized proteins (>=30 aa) -> {unchar_fasta}")

    print("\n=== 2. RUNNING FUNGIPROT-AI ENSEMBLE PIPELINE (BLASTp + HMMER + ESM-2 + ML) ===")
    res = stage5.run_pipeline(unchar_fasta, output_dir=str(out_dir), threads=args.threads)
    summary_df = res["summary_df"]
    detailed = res["detailed"]

    # Enrich summary with Cys% and exact novelty status
    cys_map = {d["protein_id"]: d["cys_percent"] for d in detailed}
    summary_df["cys_percent"] = summary_df["protein_id"].map(cys_map)
    summary_df["is_novel_no_sprot"] = summary_df["top_blast_homolog"] == "No Swiss-Prot hit"

    # Rank and export prioritized effector & Cys-rich secretome candidates
    priority_mask = (
        (summary_df["effector_prob"] >= 0.50)
        | (summary_df["effector_call"] == "Putative Cys-Rich Secreted Candidate")
    )
    candidates_df = (
        summary_df[priority_mask]
        .sort_values(["effector_prob", "loc_confidence", "cys_percent"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    cand_csv = out_dir / "top_effector_and_secretome_candidates.csv"
    candidates_df.to_csv(cand_csv, index=False)

    # Build a fast-loading standalone HTML report specifically for the prioritized candidates
    priority_ids = set(candidates_df["protein_id"])
    priority_detailed = [d for d in detailed if d["protein_id"] in priority_ids]
    priority_detailed.sort(key=lambda d: (-d["effector_probability"], -d["localization_confidence"], -d["cys_percent"]))
    top_html = stage5.build_html_report(
        priority_detailed,
        input_fasta=f"{unchar_fasta} (Prioritized Effector & Cys-Rich Secretome Subset)",
        rejected=[],
    )
    top_html_path = out_dir / "Top_Candidates_Report.html"
    top_html_path.write_text(top_html, encoding="utf-8")

    # Localization distribution summary
    loc_counts = summary_df["predicted_localization"].value_counts().to_dict()
    call_counts = summary_df["effector_call"].value_counts().to_dict()
    stats = {
        "total_uncharacterized_analyzed": int(len(summary_df)),
        "novel_without_swissprot_hit": int(summary_df["is_novel_no_sprot"].sum()),
        "high_effector_candidates_ge_0_50": int((summary_df["effector_prob"] >= 0.50).sum()),
        "putative_cys_rich_secreted_candidates": int((summary_df["effector_call"] == "Putative Cys-Rich Secreted Candidate").sum()),
        "localization_breakdown": loc_counts,
        "effector_tier_breakdown": call_counts,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(out_dir / "screen_summary_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)

    print("\n=== 3. M. ORYZAE 70-15 UNCHARACTERIZED PROTEOME SCREEN COMPLETE ===")
    print(json.dumps(stats, indent=2))
    print("\nTop 15 Prioritized Novel Candidates:")
    print(
        candidates_df[
            ["protein_id", "length", "cys_percent", "predicted_localization", "loc_confidence", "effector_prob", "effector_call", "pfam_domains"]
        ]
        .head(15)
        .to_string(index=False)
    )
    print(f"\nSaved prioritized CSV  -> {cand_csv}")
    print(f"Saved Top HTML Report -> {top_html_path}")
    print(f"Saved Full HTML Report-> {out_dir / 'FungiProt_Report.html'}")


if __name__ == "__main__":
    main()
