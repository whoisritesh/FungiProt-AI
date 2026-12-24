#!/usr/bin/env bash
set -euo pipefail
cd /data/kanaka/ritesh/FungiProt-AI
QUERY_FASTA="${1:-data/raw/m_oryzae_70_15_proteome.fasta}"
OUT_TSV="${2:-features/blastp_hits.tsv}"
THREADS="${3:-16}"

nice -n 10 blastp \
  -query "$QUERY_FASTA" \
  -db databases/uniprot/sprot_fungi_blastdb \
  -out "$OUT_TSV" \
  -evalue 1e-5 \
  -max_target_seqs 10 \
  -num_threads "$THREADS" \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore stitle"
