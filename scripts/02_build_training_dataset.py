#!/usr/bin/env python3
"""
Stage 2: Leak-Free Fungal Training Dataset Builder
1. Clusters UniProtKB/Swiss-Prot Fungi (38,561 proteins) at 40% sequence identity using MMseqs2
   to generate cluster IDs for homology-aware GroupKFold splitting.
2. Parses GO terms, Subcellular Localization, and PHI-base v5.0 effector/virulence labels.
3. Outputs cleaned training FASTA and structured multi-task label table.
"""

import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Import sequence validator from Stage 1
import importlib.util
spec = importlib.util.spec_from_file_location("stage1", "scripts/01_validate_and_features.py")
stage1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage1)

LOC_KEYWORDS = {
    "Secreted": ["secreted", "extracellular"],
    "Nucleus": ["nucleus"],
    "Cytoplasm": ["cytoplasm", "cytosol"],
    "Mitochondrion": ["mitochondrion", "mitochondrial"],
    "Membrane": ["cell membrane", "plasma membrane", "membrane", "transmembrane"],
    "ER_Golgi": ["endoplasmic reticulum", "golgi"],
}


def run_mmseqs_clustering(fasta_path: str, prefix: str, threads: int = 16) -> dict:
    """Clusters proteins at 40% identity and returns {protein_id: cluster_rep_id}."""
    tsv_path = Path(f"{prefix}_cluster.tsv")
    tmp_dir = Path("/data/kanaka/ritesh/.cache/mmseqs_sprot_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if not tsv_path.exists():
        cmd = [
            "mmseqs", "easy-cluster",
            fasta_path, prefix, str(tmp_dir),
            "--min-seq-id", "0.40",
            "-c", "0.80",
            "--cov-mode", "0",
            "--threads", str(threads),
        ]
        subprocess.run(cmd, check=True)

    cluster_map = {}
    with open(tsv_path, "r") as fh:
        for line in fh:
            rep, member = line.strip().split("\t")
            rep_acc = rep.split("|")[1] if "|" in rep else rep
            mem_acc = member.split("|")[1] if "|" in member else member
            cluster_map[mem_acc] = rep_acc
    return cluster_map


def parse_phibase_effectors(phibase_json_path: str) -> set:
    """Extracts UniProt accessions annotated as effectors or virulence factors in PHI-base v5."""
    effector_accs = set()
    p = Path(phibase_json_path)
    if not p.exists():
        print(f"Warning: {phibase_json_path} not found; relying on UniProt effector annotations.")
        return effector_accs

    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
        raw_text = fh.read()

    # Extract UniProt accessions linked to effector / hypervirulence / virulence phenotypes
    # Works reliably across nested PHI-base v5 JSON schema structures
    data = json.loads(raw_text)
    entries = data if isinstance(data, list) else data.get("data", data.get("entries", []))
    if isinstance(entries, dict):
        entries = list(entries.values())

    for entry in entries:
        blob = json.dumps(entry).lower()
        if any(k in blob for k in ["effector", "avirulence", "plant avirulence determinant", "loss of pathogenicity", "reduced virulence"]):
            # Find standard 6- or 10-char UniProt accessions inside entry
            for acc in re.findall(r"\b[A-NR-Z][0-9][A-Z0-9]{3}[0-9](?:[A-Z0-9]{4})?\b", json.dumps(entry)):
                effector_accs.add(acc)
    return effector_accs


def map_localization(loc_text: str) -> str:
    """Maps verbose UniProt SUBCELLULAR LOCATION text to primary compartment."""
    if not isinstance(loc_text, str) or not loc_text.strip():
        return "Unknown"
    low = loc_text.lower()
    for label, kws in LOC_KEYWORDS.items():
        if any(kw in low for kw in kws):
            return label
    return "Other"


def main():
    Path("data/reference").mkdir(parents=True, exist_ok=True)
    sprot_fasta = "databases/uniprot/uniprot_sprot_fungi.fasta"
    sprot_tsv = "databases/uniprot/uniprot_sprot_fungi_annotations.tsv"
    phibase_json = "databases/phibase/phi-base_v5.0/phi-base_v5.0.json"

    print("=== 1. CLUSTERING SWISS-PROT FUNGI AT 40% IDENTITY (MMSEQS2) ===")
    cluster_map = run_mmseqs_clustering(sprot_fasta, "data/processed/sprot_fungi_clu40", threads=16)
    print(f"Mapped {len(cluster_map)} proteins into {len(set(cluster_map.values()))} sequence clusters.")

    print("\n=== 2. PARSING PHI-BASE v5.0 & SWISS-PROT ANNOTATIONS ===")
    phibase_accs = parse_phibase_effectors(phibase_json)
    print(f"Extracted {len(phibase_accs)} pathogen-host interaction accessions from PHI-base v5.0.")

    ann_df = pd.read_csv(sprot_tsv, sep="\t")
    ann_df = ann_df.rename(columns={
        "Entry": "protein_id",
        "Entry Name": "entry_name",
        "Gene Names": "gene_names",
        "Protein names": "protein_name",
        "Organism": "organism",
        "Gene Ontology IDs": "go_ids",
        "Subcellular location [CC]": "subcellular_raw",
    })

    # Validate sequences and filter training set
    valid_records = []
    valid_ids = set()
    for rec in SeqIO.parse(sprot_fasta, "fasta"):
        parts = rec.id.split("|")
        acc = parts[1] if len(parts) >= 2 else rec.id
        clean_seq, status = stage1.validate_sequence(str(rec.seq), min_len=30, max_len=10000)
        if clean_seq is not None and acc not in valid_ids:
            valid_ids.add(acc)
            valid_records.append(SeqRecord(Seq(clean_seq), id=acc, description=rec.description))

    SeqIO.write(valid_records, "data/reference/fungi_training_sequences.fasta", "fasta")
    ann_df = ann_df[ann_df["protein_id"].isin(valid_ids)].copy()

    # Assign MMseqs2 cluster ID for leak-free GroupKFold CV
    ann_df["cluster_id"] = ann_df["protein_id"].map(cluster_map).fillna(ann_df["protein_id"])

    # Assign primary subcellular localization
    ann_df["localization"] = ann_df["subcellular_raw"].apply(map_localization)

    # Assign binary effector/virulence label (PHI-base match OR explicit secreted effector annotation)
    def is_effector(row):
        pid = row["protein_id"]
        pname = str(row["protein_name"]).lower()
        loc = row["localization"]
        if pid in phibase_accs:
            return 1
        if loc == "Secreted" and any(w in pname for w in ["effector", "avirulence", "secreted protein", "elicitor", "necrosis"]):
            return 1
        return 0

    ann_df["is_effector_virulence"] = ann_df.apply(is_effector, axis=1)

    # Identify top 50 most frequent GO terms for multi-label GO prediction
    go_counter = Counter()
    parsed_gos = []
    for raw_go in ann_df["go_ids"].fillna(""):
        terms = [t.strip() for t in str(raw_go).split(";") if t.strip().startswith("GO:")]
        parsed_gos.append(terms)
        go_counter.update(terms)

    top_50_gos = [go for go, _ in go_counter.most_common(50)]
    ann_df["go_list"] = [";".join(t) for t in parsed_gos]
    for go in top_50_gos:
        ann_df[go] = [int(go in t_set) for t_set in map(set, parsed_gos)]

    out_path = "data/reference/fungi_training_labels.parquet"
    ann_df.to_parquet(out_path, index=False)

    print(f"\n=== 3. TRAINING DATASET SUMMARY ({len(ann_df)} PROTEINS) ===")
    print(f"Unique 40%-identity clusters: {ann_df['cluster_id'].nunique()}")
    print("\nSubcellular Localization distribution:")
    print(ann_df["localization"].value_counts().to_string())
    print(f"\nEffector / Virulence positives: {ann_df['is_effector_virulence'].sum()} / {len(ann_df)}")
    print(f"Top 5 GO terms: {go_counter.most_common(5)}")
    print(f"Saved training labels -> {out_path}")


if __name__ == "__main__":
    main()
