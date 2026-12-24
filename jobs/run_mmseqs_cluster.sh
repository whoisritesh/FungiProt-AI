#!/usr/bin/env bash
set -euo pipefail
cd /data/kanaka/ritesh/FungiProt-AI
INPUT_FASTA="${1:-data/raw/m_oryzae_70_15_proteome.fasta}"
OUT_PREFIX="${2:-data/processed/m_oryzae_clustered_40}"
TMP_DIR="/data/kanaka/ritesh/.cache/mmseqs_tmp"
THREADS="${3:-16}"
mkdir -p "$TMP_DIR"

nice -n 10 mmseqs easy-cluster \
  "$INPUT_FASTA" \
  "$OUT_PREFIX" \
  "$TMP_DIR" \
  --min-seq-id 0.40 \
  -c 0.80 \
  --cov-mode 0 \
  --threads "$THREADS"
