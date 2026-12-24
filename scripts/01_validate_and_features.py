#!/usr/bin/env python3
"""
Stage 1: FASTA Sequence Validation & Physicochemical Feature Extraction
Accepts any protein FASTA file, validates sequences, outputs cleaned FASTA,
and extracts 453 sequence-derived features (Biopython ProteinAnalysis + AAC + DPC + N-term signal proxies).
"""

import argparse
import itertools
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils.ProtParam import ProteinAnalysis

STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
DIPEPTIDES = ["".join(p) for p in itertools.product(STANDARD_AAS, repeat=2)]
HYDROPHOBIC_AAS = set("AILMFWV")
POSITIVE_AAS = set("KRH")
NEGATIVE_AAS = set("DE")


def validate_sequence(raw_seq: str, min_len: int = 30, max_len: int = 15000):
    """Cleans stop codons, replaces rare ambiguous residues (X/U/B/Z/O), and checks validity."""
    seq = str(raw_seq).strip().upper().rstrip("*")
    if "*" in seq:
        return None, "internal_stop_codon"
    if len(seq) < min_len:
        return None, f"too_short(<{min_len})"
    if len(seq) > max_len:
        return None, f"too_long(>{max_len})"

    # Map rare/ambiguous IUPAC codes so Biopython ProteinAnalysis does not crash
    ambiguous_map = {"U": "C", "O": "K", "B": "D", "Z": "E", "J": "L"}
    cleaned = []
    ambiguous_count = 0
    for aa in seq:
        if aa in STANDARD_AAS:
            cleaned.append(aa)
        elif aa in ambiguous_map:
            cleaned.append(ambiguous_map[aa])
            ambiguous_count += 1
        elif aa == "X":
            ambiguous_count += 1
        else:
            return None, f"invalid_char({aa})"

    if ambiguous_count / len(seq) > 0.05:
        return None, "excess_ambiguous_residues(>5%)"

    clean_seq = "".join(cleaned)
    if len(clean_seq) < min_len:
        return None, f"too_short_after_clean(<{min_len})"
    return clean_seq, "valid"


def extract_features(seq_id: str, seq: str) -> dict:
    """Computes physicochemical, compositional, dipeptide, and N-terminal features."""
    pa = ProteinAnalysis(seq)
    length = len(seq)
    helix, turn, sheet = pa.secondary_structure_fraction()
    aa_percent = pa.amino_acids_percent

    # 1. Global physicochemical properties
    feats = {
        "protein_id": seq_id,
        "length": length,
        "molecular_weight": pa.molecular_weight(),
        "aromaticity": pa.aromaticity(),
        "instability_index": pa.instability_index(),
        "isoelectric_point": pa.isoelectric_point(),
        "gravy": pa.gravy(),
        "sec_helix": helix,
        "sec_turn": turn,
        "sec_sheet": sheet,
        "charge_at_pH7": pa.charge_at_pH(7.0),
        "charge_at_pH5_5": pa.charge_at_pH(5.5),  # Apoplastic fungal infection pH
    }

    # 2. Single Amino Acid Composition (20 features)
    for aa in STANDARD_AAS:
        feats[f"AAC_{aa}"] = aa_percent.get(aa, 0.0)

    # 3. Dipeptide Composition (400 features)
    denom = max(length - 1, 1)
    dipep_counts = {dp: 0 for dp in DIPEPTIDES}
    for i in range(length - 1):
        dp = seq[i : i + 2]
        if dp in dipep_counts:
            dipep_counts[dp] += 1
    for dp in DIPEPTIDES:
        feats[f"DPC_{dp}"] = dipep_counts[dp] / denom

    # 4. N-terminal Signal Peptide Region Proxies (first 25 aa)
    nterm = seq[:25]
    n_len = len(nterm)
    feats["nterm25_hydrophobic_frac"] = sum(aa in HYDROPHOBIC_AAS for aa in nterm) / n_len
    feats["nterm25_pos_frac"] = sum(aa in POSITIVE_AAS for aa in nterm) / n_len
    feats["nterm25_neg_frac"] = sum(aa in NEGATIVE_AAS for aa in nterm) / n_len
    feats["nterm25_net_charge"] = (
        sum(aa in POSITIVE_AAS for aa in nterm) - sum(aa in NEGATIVE_AAS for aa in nterm)
    ) / n_len
    feats["cys_count"] = seq.count("C")
    feats["is_small_cys_rich"] = int(length <= 300 and aa_percent.get("C", 0.0) >= 0.04)

    return feats


def main():
    parser = argparse.ArgumentParser(description="Validate FASTA and extract physicochemical features.")
    parser.add_argument("-i", "--input", default="data/raw/m_oryzae_70_15_proteome.fasta", help="Input FASTA path")
    parser.add_argument("-f", "--clean-fasta", default="data/processed/m_oryzae_70_15_clean.fasta", help="Output cleaned FASTA")
    parser.add_argument("-o", "--output", default="features/m_oryzae_physicochemical.parquet", help="Output feature table (.parquet or .csv)")
    parser.add_argument("--min-len", type=int, default=30, help="Minimum protein length")
    args = parser.parse_args()

    Path(args.clean_fasta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    seen_ids = set()
    clean_records = []
    feature_rows = []
    rejected = {}

    for rec in SeqIO.parse(args.input, "fasta"):
        # Extract clean accession (e.g., sp|A0A151V4J3|AA13_PYRO7 -> A0A151V4J3 or full ID)
        parts = rec.id.split("|")
        clean_id = parts[1] if len(parts) >= 2 else rec.id

        if clean_id in seen_ids:
            rejected["duplicate_id"] = rejected.get("duplicate_id", 0) + 1
            continue

        valid_seq, status = validate_sequence(str(rec.seq), min_len=args.min_len)
        if valid_seq is None:
            rejected[status] = rejected.get(status, 0) + 1
            continue

        seen_ids.add(clean_id)
        clean_records.append(SeqRecord(Seq(valid_seq), id=clean_id, description=rec.description))
        feature_rows.append(extract_features(clean_id, valid_seq))

    SeqIO.write(clean_records, args.clean_fasta, "fasta")
    df = pd.DataFrame(feature_rows)

    if args.output.endswith(".parquet"):
        df.to_parquet(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)

    print(f"Input file:       {args.input}")
    print(f"Valid proteins:   {len(df)} (saved to {args.clean_fasta})")
    print(f"Feature matrix:   {df.shape[0]} proteins x {df.shape[1] - 1} features -> {args.output}")
    print(f"Rejected summary: {rejected if rejected else 'None'}")
    print(f"Small Cys-rich effector candidates (<=300 aa, >=4% Cys): {df['is_small_cys_rich'].sum()}")


if __name__ == "__main__":
    main()
