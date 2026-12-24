import os
os.environ["TORCH_HOME"] = "/data/kanaka/ritesh/.cache/torch"

import torch
import esm
import numpy as np
from Bio import SeqIO

# Check GPU availability & current memory usage
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    free_mem, total_mem = torch.cuda.mem_get_info(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {free_mem / 1e9:.1f} / {total_mem / 1e9:.1f} GB")

# Load ESM-2 (650M parameter, 33 layers, 1280-dim embeddings)
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
batch_converter = alphabet.get_batch_converter()
model = model.eval().to(device)

def embed_sequence_safe(seq: str, max_len: int = 1022, stride: int = 512) -> np.ndarray:
    """Embeds any protein length safely using sliding windows for sequences > 1022 aa."""
    seq = seq.strip().rstrip("*").upper()
    chunks = [seq] if len(seq) <= max_len else [
        seq[i : i + max_len] for i in range(0, len(seq), stride) if len(seq[i : i + max_len]) > 0
    ]
    chunk_embeddings = []
    for idx, chunk in enumerate(chunks):
        _, _, tokens = batch_converter([(f"chunk_{idx}", chunk)])
        tokens = tokens.to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            out = model(tokens, repr_layers=[33], return_contacts=False)
        # Mean pool over amino acid residues (exclude <cls> at 0 and <eos> at end)
        rep = out["representations"][33][0, 1 : len(chunk) + 1].float().mean(dim=0)
        chunk_embeddings.append(rep.cpu().numpy())
    return np.mean(chunk_embeddings, axis=0).astype(np.float32)

# Test on the first 5 proteins from M. oryzae 70-15 proteome
records = list(SeqIO.parse("data/raw/m_oryzae_70_15_proteome.fasta", "fasta"))[:5]
ids, vectors = [], []
for rec in records:
    vec = embed_sequence_safe(str(rec.seq))
    ids.append(rec.id)
    vectors.append(vec)
    print(f"Embedded {rec.id} (len={len(rec.seq)} aa) -> shape {vec.shape}, norm={np.linalg.norm(vec):.2f}")

np.savez_compressed("embeddings/test_m_oryzae_esm2.npz", ids=np.array(ids), embeddings=np.vstack(vectors))
print("Saved test embeddings to embeddings/test_m_oryzae_esm2.npz")
