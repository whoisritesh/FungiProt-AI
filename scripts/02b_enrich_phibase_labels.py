#!/usr/bin/env python3
import json
import re
import pandas as pd

with open("databases/phibase/phi-base_v5.0/phi-base_v5.0.json", "r", encoding="utf-8", errors="ignore") as f:
    data = json.load(f)

sessions = data.get("curation_sessions", {})
effector_accs = set()
virulence_accs = set()

for session_id, session_obj in sessions.items():
    blob = json.dumps(session_obj)
    low = blob.lower()
    accs = set(re.findall(r"\b[A-NR-Z][0-9][A-Z0-9]{3}[0-9](?:[A-Z0-9]{4})?\b", blob))
    if any(k in low for k in ["effector", "avirulence", "plant avirulence determinant"]):
        effector_accs.update(accs)
    if any(k in low for k in ["loss of pathogenicity", "reduced virulence", "hypervirulence", "effector"]):
        virulence_accs.update(accs)

df = pd.read_parquet("data/reference/fungi_training_labels.parquet")
before = int(df["is_effector_virulence"].sum())

df["in_phibase_effector"] = df["protein_id"].isin(effector_accs).astype(int)
df["in_phibase_virulence"] = df["protein_id"].isin(virulence_accs).astype(int)
df["is_effector_virulence"] = (
    (df["is_effector_virulence"] == 1)
    | (df["in_phibase_effector"] == 1)
    | ((df["localization"] == "Secreted") & (df["in_phibase_virulence"] == 1))
).astype(int)

df.to_parquet("data/reference/fungi_training_labels.parquet", index=False)
after = int(df["is_effector_virulence"].sum())
print(f"PHI-base sessions parsed: {len(sessions)}")
print(f"Matched effector accessions in Swiss-Prot Fungi: {df['in_phibase_effector'].sum()}")
print(f"Effector/virulence positives updated: {before} -> {after} / {len(df)}")
