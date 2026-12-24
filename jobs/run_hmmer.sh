#!/usr/bin/env bash
set -euo pipefail
cd /data/kanaka/ritesh/FungiProt-AI
QUERY_FASTA="${1:-data/raw/m_oryzae_70_15_proteome.fasta}"
OUT_DOMTBL="${2:-features/pfam_domains.domtblout}"
THREADS="${3:-16}"

nice -n 10 hmmscan \
  --cpu "$THREADS" \
  -E 1e-3 \
  --domtblout "$OUT_DOMTBL" \
  databases/pfam/Pfam-A.hmm \
  "$QUERY_FASTA" > logs/hmmscan_stdout.log
