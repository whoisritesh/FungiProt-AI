#!/usr/bin/env python3
"""
Stage 3: Batch GPU ESM-2 Embedding Extractor (with Checkpointing & Sliding Windows)
Embeds all validated fungal training proteins (and optionally the M. oryzae proteome)
using Meta's ESM-2 (650M, 1280-dim) on GPU with bfloat16 acceleration.
"""

import argparse
import os
import time
from pathlib import Path

os.environ["TORCH_HOME"] = "/data/kanaka/ritesh/.cache/torch"

import esm
import numpy as np
import torch
from Bio import SeqIO


def embed_fasta(
    fasta_path: str,
    out_npz: str,
    batch_size: int = 16,
    max_len: int = 1022,
    stride: int = 512,
    ckpt_every: int = 2500,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        free_mem, total_mem = torch.cuda.mem_get_info(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {free_mem / 1e9:.1f} / {total_mem / 1e9:.1f} GB")

    records = [(rec.id, str(rec.seq).strip().rstrip("*").upper()) for rec in SeqIO.parse(fasta_path, "fasta")]
    print(f"Loaded {len(records)} sequences from {fasta_path}")

    # Resume from checkpoint if present
    ckpt_path = Path(out_npz).with_suffix(".ckpt.npz")
    done_map = {}
    if ckpt_path.exists():
        ckpt = np.load(ckpt_path, allow_pickle=True)
        for pid, vec in zip(ckpt["ids"], ckpt["embeddings"]):
            done_map[str(pid)] = vec
        print(f"Resumed {len(done_map)} embeddings from checkpoint {ckpt_path}")

    remaining = [(pid, seq) for pid, seq in records if pid not in done_map]
    if not remaining:
        print("All sequences already embedded.")
    else:
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        batch_converter = alphabet.get_batch_converter()
        model = model.eval().to(device)

        # Separate standard-length sequences (fast batched) from ultra-long (>1022 aa, sliding window)
        short_seqs = sorted([(pid, seq) for pid, seq in remaining if len(seq) <= max_len], key=lambda x: len(x[1]))
        long_seqs = [(pid, seq) for pid, seq in remaining if len(seq) > max_len]
        print(f"To embed: {len(short_seqs)} standard (<=1022 aa) + {len(long_seqs)} long (>1022 aa)")

        t0 = time.time()
        processed_since_ckpt = 0

        # 1. Batched inference for standard-length proteins
        for start in range(0, len(short_seqs), batch_size):
            batch = short_seqs[start : start + batch_size]
            _, _, tokens = batch_converter(batch)
            tokens = tokens.to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                out = model(tokens, repr_layers=[33], return_contacts=False)
            reps = out["representations"][33].float()

            for i, (pid, seq) in enumerate(batch):
                vec = reps[i, 1 : len(seq) + 1].mean(dim=0).cpu().numpy().astype(np.float32)
                done_map[pid] = vec

            processed_since_ckpt += len(batch)
            if processed_since_ckpt >= ckpt_every:
                np.savez_compressed(
                    ckpt_path,
                    ids=np.array(list(done_map.keys())),
                    embeddings=np.vstack(list(done_map.values())),
                )
                elapsed = time.time() - t0
                print(f"[Checkpoint] {len(done_map)}/{len(records)} embedded ({elapsed:.1f}s)")
                processed_since_ckpt = 0

        # 2. Sliding-window inference for long proteins (>1022 aa)
        for pid, seq in long_seqs:
            chunks = [seq[i : i + max_len] for i in range(0, len(seq), stride) if len(seq[i : i + max_len]) > 0]
            chunk_vecs = []
            for idx, chunk in enumerate(chunks):
                _, _, tokens = batch_converter([(f"{pid}_{idx}", chunk)])
                tokens = tokens.to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    out = model(tokens, repr_layers=[33], return_contacts=False)
                rep = out["representations"][33][0, 1 : len(chunk) + 1].float().mean(dim=0)
                chunk_vecs.append(rep.cpu().numpy())
            done_map[pid] = np.mean(chunk_vecs, axis=0).astype(np.float32)

    # Save final ordered arrays matching input FASTA order
    ordered_ids = [pid for pid, _ in records]
    ordered_vecs = np.vstack([done_map[pid] for pid in ordered_ids]).astype(np.float32)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, ids=np.array(ordered_ids), embeddings=ordered_vecs)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"Finished! Saved {ordered_vecs.shape} embeddings -> {out_npz}")


def main():
    parser = argparse.ArgumentParser(description="Batch extract ESM-2 embeddings on GPU.")
    parser.add_argument("-i", "--input", default="data/reference/fungi_training_sequences.fasta")
    parser.add_argument("-o", "--output", default="embeddings/fungi_train_esm2.npz")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    embed_fasta(args.input, args.output, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
