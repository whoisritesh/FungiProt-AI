#!/usr/bin/env python3
"""
Stage 5: Unified FungiProt-AI Inference & Report Generator
Runs end-to-end functional annotation on any input protein FASTA:
  1. Sequence validation & 437 physicochemical features
  2. BLASTp similarity search against Swiss-Prot Fungi
  3. HMMER (hmmscan) Pfam-A domain identification + pfam2go mapping
  4. ESM-2 (650M) embedding extraction + ML predictions (Localization, Effector, GO)
  5. Integrated CSV, JSON, Markdown, and self-contained HTML report generation on every run
"""

import argparse
import html
import importlib.util
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

os.environ["TORCH_HOME"] = "/data/kanaka/ritesh/.cache/torch"

import esm
import joblib
import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Import Stage 1 validator & physicochemical feature extractor
spec = importlib.util.spec_from_file_location("stage1", "scripts/01_validate_and_features.py")
stage1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage1)

if Path("scripts/04b_train_model2_mlp.py").exists():
    spec_m2 = importlib.util.spec_from_file_location("m2_mod", "scripts/04b_train_model2_mlp.py")
    m2_mod = importlib.util.module_from_spec(spec_m2)
    spec_m2.loader.exec_module(m2_mod)
    import sys
    sys.modules["__main__"].SklearnTorchMLP = m2_mod.SklearnTorchMLP
    sys.modules["__main__"].TabularProteinMLP = m2_mod.TabularProteinMLP



def parse_go_obo(obo_path: str) -> dict:
    """Parses go-basic.obo into {GO:xxxxxxx: {'name': ..., 'namespace': ...}}."""
    go_meta = {}
    p = Path(obo_path)
    if not p.exists():
        return go_meta
    cur_id, cur_name, cur_ns = None, "", ""
    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if line == "[Term]":
                if cur_id:
                    go_meta[cur_id] = {"name": cur_name, "namespace": cur_ns}
                cur_id, cur_name, cur_ns = None, "", ""
            elif line.startswith("id: GO:"):
                cur_id = line.split("id: ")[1].strip()
            elif line.startswith("name: "):
                cur_name = line.split("name: ")[1].strip()
            elif line.startswith("namespace: "):
                cur_ns = line.split("namespace: ")[1].strip()
        if cur_id:
            go_meta[cur_id] = {"name": cur_name, "namespace": cur_ns}
    return go_meta


def parse_pfam2go(pfam2go_path: str) -> dict:
    """Parses pfam2go into {PFxxxxx: [GO:xxxxxxx, ...]}."""
    mapping = {}
    p = Path(pfam2go_path)
    if not p.exists():
        return mapping
    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!") or not line.strip():
                continue
            m_pf = re.search(r"Pfam:(PF\d+)", line)
            m_go = re.search(r"(GO:\d{7})", line)
            if m_pf and m_go:
                mapping.setdefault(m_pf.group(1), set()).add(m_go.group(1))
    return {k: sorted(v) for k, v in mapping.items()}


def run_blastp(query_fasta: str, out_tsv: str, threads: int = 8) -> pd.DataFrame:
    cols = [
        "protein_id", "sseqid", "pident", "length", "mismatch", "gapopen",
        "qstart", "qend", "sstart", "send", "evalue", "bitscore", "stitle"
    ]
    cmd = [
        "blastp", "-query", query_fasta,
        "-db", "databases/uniprot/sprot_fungi_blastdb",
        "-out", out_tsv,
        "-evalue", "1e-5",
        "-max_target_seqs", "5",
        "-num_threads", str(threads),
        "-outfmt", "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore stitle",
    ]
    subprocess.run(cmd, check=True)
    if Path(out_tsv).stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(out_tsv, sep="\t", names=cols)
    df["hit_accession"] = df["sseqid"].apply(lambda s: s.split("|")[1] if "|" in str(s) else str(s))
    return df


def run_hmmscan(query_fasta: str, out_domtbl: str, threads: int = 8) -> pd.DataFrame:
    cmd = [
        "hmmscan", "--cpu", str(threads), "-E", "1e-3",
        "--domtblout", out_domtbl,
        "databases/pfam/Pfam-A.hmm", query_fasta,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)
    rows = []
    with open(out_domtbl, "r") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 23:
                continue
            pfam_acc = parts[1].split(".")[0]
            rows.append({
                "pfam_name": parts[0],
                "pfam_acc": pfam_acc,
                "protein_id": parts[3],
                "qlen": int(parts[5]),
                "evalue": float(parts[6]),
                "score": float(parts[7]),
                "ali_from": int(parts[17]),
                "ali_to": int(parts[18]),
                "description": " ".join(parts[22:]),
            })
    cols = ["pfam_name", "pfam_acc", "protein_id", "qlen", "evalue", "score", "ali_from", "ali_to", "description"]
    return pd.DataFrame(rows, columns=cols)


def compute_esm2_embeddings(clean_records: list, max_len: int = 1022, stride: int = 512, batch_size: int = 16) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.eval().to(device)

    done_map = {}
    short_seqs = sorted(
        [(r.id, str(r.seq)) for r in clean_records if len(r.seq) <= max_len],
        key=lambda x: len(x[1]),
    )
    long_seqs = [(r.id, str(r.seq)) for r in clean_records if len(r.seq) > max_len]

    for start in range(0, len(short_seqs), batch_size):
        batch = short_seqs[start : start + batch_size]
        _, _, tokens = batch_converter(batch)
        tokens = tokens.to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            out = model(tokens, repr_layers=[33], return_contacts=False)
        reps = out["representations"][33].float()
        for i, (pid, seq) in enumerate(batch):
            done_map[pid] = reps[i, 1 : len(seq) + 1].mean(dim=0).cpu().numpy().astype(np.float32)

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

    return np.vstack([done_map[r.id] for r in clean_records]).astype(np.float32)


def build_html_report(detailed_results: list, input_fasta: str, rejected: list) -> str:
    """Builds a standalone, interactive HTML report with search/filter and scientific layout."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_n = len(detailed_results)
    high_eff_n = sum(1 for d in detailed_results if d["effector_probability"] >= 0.50 or "Cys-Rich" in d["effector_classification"])
    secreted_n = sum(1 for d in detailed_results if d["predicted_localization"] == "Secreted")
    novel_n = sum(1 for d in detailed_results if d["top_blast_hit"] is None)

    cv_html = ""
    ens_path = Path("ensemble_model/ensemble_benchmark.json")
    cv_path = Path("results/training_cv_metrics.json")
    if ens_path.exists():
        ens = json.loads(ens_path.read_text())
        cv_html = (
            f"<span><strong>Ensemble Benchmarks (5-Fold 40%-ID GroupCV):</strong> "
            f"Effector AUROC {ens['effector']['ensemble_auroc']:.4f} | "
            f"Localization Macro-F1 {ens['localization']['ensemble_macro_f1']:.4f} | "
            f"GO Micro-F1 {ens['go_predictor']['ensemble_micro_f1']:.4f}</span>"
        )
    elif cv_path.exists():
        cv = json.loads(cv_path.read_text())
        cv_html = (
            f"<span><strong>Model Benchmarks (5-Fold 40%-ID GroupCV):</strong> "
            f"Effector AUROC {cv['effector']['auroc']:.4f} | "
            f"Localization Macro-F1 {cv['localization']['macro_f1']:.4f} | "
            f"GO Micro-F1 {cv['go_predictor']['micro_f1_at_0_5']:.4f}</span>"
        )

    table_rows_html = []
    cards_html = []

    for d in detailed_results:
        pid = html.escape(d["protein_id"])
        loc = html.escape(d["predicted_localization"])
        loc_conf = f"{d['localization_confidence'] * 100:.1f}%"
        eff_p = d["effector_probability"]
        eff_call = html.escape(d["effector_classification"])

        if eff_p >= 0.50:
            badge_cls = "badge-high"
        elif "Cys-Rich" in eff_call or eff_p >= 0.20:
            badge_cls = "badge-mod"
        else:
            badge_cls = "badge-low"

        if d["top_blast_hit"]:
            bh = d["top_blast_hit"]
            blast_short = f"<code>{html.escape(bh['hit_accession'])}</code> ({bh['pident']:.1f}% ID)"
            blast_full = (
                f"<code>{html.escape(bh['hit_accession'])}</code> &mdash; {html.escape(str(bh['stitle']))} "
                f"(<strong>{bh['pident']:.1f}%</strong> identity, alignment {bh['length']} aa, "
                f"E-value <code>{bh['evalue']:.2e}</code>, bitscore {bh['bitscore']})"
            )
        else:
            blast_short = "<span class='muted'>No Swiss-Prot hit</span>"
            blast_full = "<span class='muted'>No significant homolog in UniProtKB/Swiss-Prot Fungi (E &lt; 1e-5)</span>"

        if d["pfam_domains"]:
            dom_short = ", ".join(f"<code>{html.escape(n)}</code>" for n in dict.fromkeys(x["pfam_name"] for x in d["pfam_domains"]))
            dom_rows = "".join(
                f"<tr><td><code>{html.escape(x['pfam_acc'])}</code></td>"
                f"<td><strong>{html.escape(x['pfam_name'])}</strong></td>"
                f"<td>{html.escape(x['region'])}</td>"
                f"<td><code>{x['evalue']:.2e}</code></td>"
                f"<td>{html.escape(x['description'])}</td></tr>"
                for x in d["pfam_domains"]
            )
            dom_block = (
                "<table class='inner-table'><thead><tr>"
                "<th>Pfam ID</th><th>Domain</th><th>Region</th><th>E-value</th><th>Description</th>"
                f"</tr></thead><tbody>{dom_rows}</tbody></table>"
            )
        else:
            dom_short = "<span class='muted'>None</span>"
            dom_block = "<p class='muted'>No conserved Pfam-A domains detected (E &lt; 1e-3).</p>"

        # Localization bars
        loc_bars = []
        for comp, prob in sorted(d["localization_probabilities"].items(), key=lambda x: -x[1]):
            pct = prob * 100
            loc_bars.append(
                f"<div class='bar-row'>"
                f"<span class='bar-label'>{html.escape(comp)}</span>"
                f"<div class='bar-track'><div class='bar-fill' style='width:{pct:.1f}%'></div></div>"
                f"<span class='bar-val'>{pct:.1f}%</span>"
                f"</div>"
            )
        loc_bars_html = "".join(loc_bars)

        # Combined GO table
        seen_go = set()
        go_rows = []
        for g in d["evidence_go_terms"] + d["ml_go_terms"]:
            if g["go_id"] in seen_go:
                continue
            seen_go.add(g["go_id"])
            go_rows.append(
                f"<tr><td><code>{html.escape(g['go_id'])}</code></td>"
                f"<td><strong>{html.escape(g['name'])}</strong></td>"
                f"<td>{html.escape(g['aspect'])}</td>"
                f"<td>{html.escape(g['source'])}</td>"
                f"<td><code>{g['score']:.2f}</code></td></tr>"
            )
        if go_rows:
            go_block = (
                "<table class='inner-table'><thead><tr>"
                "<th>GO ID</th><th>Term Name</th><th>Aspect</th><th>Evidence Source</th><th>Score</th>"
                f"</tr></thead><tbody>{''.join(go_rows)}</tbody></table>"
            )
        else:
            go_block = "<p class='muted'>No Gene Ontology terms exceeded the confidence threshold.</p>"

        search_blob = html.escape(
            f"{d['protein_id']} {d['predicted_localization']} {d['effector_classification']} "
            f"{d['top_blast_hit']['stitle'] if d['top_blast_hit'] else 'novel'} "
            f"{' '.join(x['pfam_name'] for x in d['pfam_domains'])} "
            f"{' '.join(g['name'] for g in d['evidence_go_terms'] + d['ml_go_terms'])}".lower()
        )

        table_rows_html.append(
            f"<tr class='searchable-row' data-search='{search_blob}' data-effector='{int(eff_p >= 0.50 or 'Cys-Rich' in eff_call)}'>"
            f"<td><a href='#card-{pid}'><strong><code>{pid}</code></strong></a></td>"
            f"<td>{d['length']} aa</td>"
            f"<td>{loc} <span class='muted'>({loc_conf})</span></td>"
            f"<td><span class='badge {badge_cls}'>{eff_p:.3f} &middot; {eff_call}</span></td>"
            f"<td>{blast_short}</td>"
            f"<td>{dom_short}</td>"
            f"</tr>"
        )

        cards_html.append(
            f"""
            <article class="protein-card searchable-card" id="card-{pid}" data-search="{search_blob}" data-effector="{int(eff_p >= 0.50 or 'Cys-Rich' in eff_call)}">
              <div class="card-header">
                <div>
                  <h3><code>{pid}</code></h3>
                  <span class="meta-line">{d['length']} aa &middot; {d['molecular_weight_da']:,.1f} Da &middot; pI {d['isoelectric_point']:.2f} &middot; GRAVY {d['gravy']:.3f} &middot; Cys {d['cys_percent']:.2f}%</span>
                </div>
                <span class="badge {badge_cls}">Effector Score: {eff_p:.4f} ({eff_call})</span>
              </div>

              <div class="card-grid">
                <div>
                  <h4>Subcellular Localization (Top: {loc}, {loc_conf})</h4>
                  {loc_bars_html}
                </div>
                <div>
                  <h4>Homology &amp; Sequence Evidence</h4>
                  <p class="evidence-box">{blast_full}</p>
                  <h4>Conserved Pfam-A Domains (HMMER)</h4>
                  {dom_block}
                </div>
              </div>

              <h4>Integrated Gene Ontology (GO) Annotations</h4>
              {go_block}
            </article>
            """
        )

    rejected_banner = ""
    if rejected:
        rejected_banner = f"<p class='warn-note'>Skipped {len(rejected)} invalid/short sequence(s) during FASTA validation.</p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FungiProt-AI Functional Annotation Report</title>
  <style>
    :root {{
      --bg: #ffffff;
      --fg: #111111;
      --muted: #555555;
      --border: #d8d8d8;
      --surface: #f8f8f8;
      --accent: #111111;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--fg);
      margin: 0;
      padding: 28px 36px;
      line-height: 1.5;
      font-variant-numeric: tabular-nums;
    }}
    header {{
      border-bottom: 2px solid var(--fg);
      padding-bottom: 16px;
      margin-bottom: 22px;
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      flex-wrap: wrap;
      gap: 12px;
    }}
    h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 14px;
      margin-bottom: 22px;
    }}
    .kpi {{
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      background: var(--surface);
    }}
    .kpi-label {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
    .toolbar {{
      display: flex;
      gap: 12px;
      align-items: center;
      margin-bottom: 18px;
      flex-wrap: wrap;
    }}
    input[type="text"] {{
      flex: 1;
      min-width: 260px;
      padding: 9px 12px;
      border: 1px solid #999;
      border-radius: 5px;
      font-size: 0.95rem;
    }}
    .btn {{
      padding: 9px 14px;
      border: 1px solid var(--fg);
      background: var(--bg);
      color: var(--fg);
      border-radius: 5px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.88rem;
    }}
    .btn.active {{ background: var(--fg); color: var(--bg); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 28px;
      font-size: 0.9rem;
    }}
    th, td {{
      text-align: left;
      padding: 9px 11px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{ background: var(--surface); font-weight: 700; border-top: 1px solid var(--border); }}
    .inner-table {{ margin-bottom: 8px; font-size: 0.85rem; }}
    .badge {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 4px;
      font-size: 0.8rem;
      font-weight: 600;
      border: 1px solid var(--border);
    }}
    .badge-high {{ background: #111111; color: #ffffff; border-color: #111111; }}
    .badge-mod {{ background: #e6e6e6; color: #111111; border-color: #999999; }}
    .badge-low {{ background: #ffffff; color: #444444; }}
    .protein-card {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
      margin-bottom: 20px;
      background: #ffffff;
    }}
    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 10px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
      margin-bottom: 14px;
    }}
    .card-header h3 {{ margin: 0; font-size: 1.2rem; }}
    .meta-line {{ color: var(--muted); font-size: 0.86rem; }}
    .card-grid {{
      display: grid;
      grid-template-columns: 1fr 1.6fr;
      gap: 22px;
      margin-bottom: 12px;
    }}
    @media (max-width: 850px) {{ .card-grid {{ grid-template-columns: 1fr; }} }}
    h4 {{ margin: 6px 0 8px 0; font-size: 0.95rem; text-transform: uppercase; letter-spacing: 0.03em; color: #222; }}
    .evidence-box {{ background: var(--surface); padding: 10px 12px; border-radius: 5px; border: 1px solid var(--border); margin: 0 0 12px 0; font-size: 0.88rem; }}
    .bar-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 0.85rem; }}
    .bar-label {{ width: 105px; font-weight: 500; }}
    .bar-track {{ flex: 1; height: 9px; background: #ececec; border-radius: 4px; overflow: hidden; }}
    .bar-fill {{ height: 100%; background: #111111; }}
    .bar-val {{ width: 46px; text-align: right; color: var(--muted); }}
    .muted {{ color: var(--muted); }}
    a {{ color: var(--fg); text-decoration: underline; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.88em; }}
    footer {{ margin-top: 32px; padding-top: 12px; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.82rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>FungiProt-AI Functional Annotation Report</h1>
      <div class="subtitle">Input: <code>{html.escape(str(input_fasta))}</code> &middot; Generated: {timestamp}</div>
    </div>
    <div class="subtitle">{cv_html}</div>
  </header>

  {rejected_banner}

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Proteins Analyzed</div><div class="kpi-val">{total_n}</div></div>
    <div class="kpi"><div class="kpi-label">High Effector Candidates (&ge;0.50)</div><div class="kpi-val">{high_eff_n}</div></div>
    <div class="kpi"><div class="kpi-label">Predicted Secreted</div><div class="kpi-val">{secreted_n}</div></div>
    <div class="kpi"><div class="kpi-label">Novel (No Swiss-Prot Hit)</div><div class="kpi-val">{novel_n}</div></div>
  </section>

  <div class="toolbar">
    <input type="text" id="searchInput" placeholder="Filter by protein ID, localization, Pfam domain, homolog, or GO term..." onkeyup="filterReport()" />
    <button class="btn" id="effToggle" onclick="toggleEffectors()">Show High Effector Candidates Only</button>
  </div>

  <table>
    <thead>
      <tr>
        <th>Protein ID</th>
        <th>Length</th>
        <th>Predicted Localization</th>
        <th>Effector / Virulence</th>
        <th>Top Swiss-Prot Hit</th>
        <th>Pfam Domains</th>
      </tr>
    </thead>
    <tbody>
      {''.join(table_rows_html)}
    </tbody>
  </table>

  <section>
    {''.join(cards_html)}
  </section>

  <footer>
    <span>FungiProt-AI Pipeline &middot; ESM-2 (650M) + 437 Physicochemical Features + BLASTp + Pfam-A HMMER</span>
    <span>Reference Databases: UniProtKB/Swiss-Prot Fungi (38,561) &middot; Pfam-A (53,275) &middot; PHI-base v5.0</span>
  </footer>

  <script>
    let effectorsOnly = false;
    function toggleEffectors() {{
      effectorsOnly = !effectorsOnly;
      document.getElementById('effToggle').classList.toggle('active', effectorsOnly);
      filterReport();
    }}
    function filterReport() {{
      const q = document.getElementById('searchInput').value.toLowerCase().trim();
      document.querySelectorAll('.searchable-row, .searchable-card').forEach(el => {{
        const hay = el.getAttribute('data-search') || '';
        const isEff = el.getAttribute('data-effector') === '1';
        const matchText = !q || hay.includes(q);
        const matchEff = !effectorsOnly || isEff;
        el.style.display = (matchText && matchEff) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""


def run_pipeline(input_fasta: str, output_dir: str = "results", threads: int = 8) -> dict:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Validate FASTA & extract physicochemical features
    clean_records = []
    phys_rows = []
    rejected = []
    for rec in SeqIO.parse(input_fasta, "fasta"):
        parts = rec.id.split("|")
        clean_id = parts[1] if len(parts) >= 2 else rec.id
        valid_seq, status = stage1.validate_sequence(str(rec.seq), min_len=30)
        if valid_seq is None:
            rejected.append({"id": rec.id, "reason": status})
            continue
        clean_records.append(SeqRecord(Seq(valid_seq), id=clean_id, description=rec.description))
        phys_rows.append(stage1.extract_features(clean_id, valid_seq))

    if not clean_records:
        raise ValueError(f"No valid protein sequences (>=30 aa) found in {input_fasta}. Rejected: {rejected}")

    clean_fasta_path = str(out_path / "query_clean.fasta")
    SeqIO.write(clean_records, clean_fasta_path, "fasta")
    phys_df = pd.DataFrame(phys_rows)

    # 2. BLASTp & HMMER domain search
    blast_df = run_blastp(clean_fasta_path, str(out_path / "query_blastp.tsv"), threads=threads)
    hmm_df = run_hmmscan(clean_fasta_path, str(out_path / "query_pfam.domtblout"), threads=threads)

    # 3. ESM-2 Embeddings & Ensemble ML Inference (Model 1 XGB/LR + Model 2 PyTorch MLP)
    esm_mat = compute_esm2_embeddings(clean_records)
    esm_df = pd.DataFrame(esm_mat, columns=[f"esm2_{i}" for i in range(esm_mat.shape[1])])
    esm_df["protein_id"] = [r.id for r in clean_records]

    fused_df = phys_df.merge(esm_df, on="protein_id")
    scaler_bundle = joblib.load("models/feature_scaler.joblib")
    X1 = scaler_bundle["scaler"].transform(fused_df[scaler_bundle["feature_cols"]].to_numpy(dtype=np.float32))

    eff_model = joblib.load("models/effector_classifier.joblib")
    loc_bundle = joblib.load("models/localization_classifier.joblib")
    go_bundle = joblib.load("models/go_multilabel_classifier.joblib")

    eff_probs_m1 = eff_model.predict_proba(X1)[:, 1]
    loc_probs_m1 = loc_bundle["model"].predict_proba(X1)
    loc_classes = list(loc_bundle["label_encoder"].classes_)
    go_probs_m1 = go_bundle["model"].predict_proba(X1)
    go_terms = go_bundle["go_terms"]

    ens_cfg_path = Path("ensemble_model/ensemble_config.joblib")
    if ens_cfg_path.exists() and Path("model2/effector_classifier.joblib").exists():
        ens_cfg = joblib.load(ens_cfg_path)
        scaler2_bundle = joblib.load("model2/feature_scaler.joblib")
        X2 = scaler2_bundle["scaler"].transform(fused_df[scaler2_bundle["feature_cols"]].to_numpy(dtype=np.float32))

        eff_probs_m2 = joblib.load("model2/effector_classifier.joblib").predict_proba(X2)[:, 1]
        loc_probs_m2 = joblib.load("model2/localization_classifier.joblib")["model"].predict_proba(X2)
        go_probs_m2 = joblib.load("model2/go_multilabel_classifier.joblib")["model"].predict_proba(X2)

        w1_eff = ens_cfg["effector"]["weight_model1_xgb"]
        w1_loc = ens_cfg["localization"]["weight_model1_xgb"]
        w1_go = ens_cfg["go_predictor"]["weight_model1_lr"]

        eff_probs = w1_eff * eff_probs_m1 + (1.0 - w1_eff) * eff_probs_m2
        loc_probs = w1_loc * loc_probs_m1 + (1.0 - w1_loc) * loc_probs_m2
        go_probs = w1_go * go_probs_m1 + (1.0 - w1_go) * go_probs_m2
        ml_source_label = "Ensemble (XGBoost/LR + PyTorch MLP)"
    else:
        eff_probs = eff_probs_m1
        loc_probs = loc_probs_m1
        go_probs = go_probs_m1
        ml_source_label = "ML (ESM-2 + Physicochemical)" 

    # Load GO names, pfam2go, and Swiss-Prot annotation lookup
    go_meta = parse_go_obo("databases/go/go-basic.obo")
    pfam2go = parse_pfam2go("databases/go/pfam2go")
    sprot_ann = pd.read_csv("databases/uniprot/uniprot_sprot_fungi_annotations.tsv", sep="\t").set_index("Entry")

    # 4. Assemble integrated predictions per protein
    detailed_results = []
    summary_rows = []
    md_lines = ["# FungiProt-AI Functional Annotation Report\n"]

    for idx, rec in enumerate(clean_records):
        pid = rec.id
        p_row = phys_df.iloc[idx]

        p_blast = blast_df[blast_df["protein_id"] == pid].sort_values("evalue")
        top_blast = p_blast.iloc[0].to_dict() if len(p_blast) > 0 else None
        blast_gos = []
        if top_blast and top_blast["hit_accession"] in sprot_ann.index:
            raw_bgo = str(sprot_ann.loc[top_blast["hit_accession"], "Gene Ontology IDs"])
            blast_gos = [g.strip() for g in raw_bgo.split(";") if g.strip().startswith("GO:")]

        p_hmm = hmm_df[hmm_df["protein_id"] == pid].sort_values("evalue")
        domains = []
        domain_gos = set()
        for _, drow in p_hmm.iterrows():
            mapped_gos = pfam2go.get(drow["pfam_acc"], [])
            domain_gos.update(mapped_gos)
            domains.append({
                "pfam_acc": drow["pfam_acc"],
                "pfam_name": drow["pfam_name"],
                "region": f"{drow['ali_from']}-{drow['ali_to']}",
                "evalue": drow["evalue"],
                "description": drow["description"],
                "mapped_go": mapped_gos,
            })

        loc_dict = {cls: round(float(prob), 4) for cls, prob in zip(loc_classes, loc_probs[idx])}
        top_loc = max(loc_dict.items(), key=lambda x: x[1])

        intracellular_only_gos = {"GO:0005634", "GO:0005730", "GO:0000981", "GO:0003700", "GO:0005739"}
        suppress_nuclear_gos = (top_loc[0] == "Secreted" and top_loc[1] >= 0.90)

        ml_go_hits = []
        for g_id, g_prob in sorted(zip(go_terms, go_probs[idx]), key=lambda x: -x[1]):
            if suppress_nuclear_gos and g_id in intracellular_only_gos:
                continue
            if g_prob >= 0.50 and len(ml_go_hits) < 8:
                info = go_meta.get(g_id, {"name": "Unknown term", "namespace": ""})
                ml_go_hits.append({
                    "go_id": g_id,
                    "name": info["name"],
                    "aspect": info["namespace"],
                    "score": round(float(g_prob), 4),
                    "source": ml_source_label,
                })

        evidence_gos = []
        for g_id in sorted(domain_gos.union(blast_gos if (top_blast and top_blast["pident"] >= 40.0) else [])):
            info = go_meta.get(g_id, {"name": "Unknown term", "namespace": ""})
            src = "Pfam2GO" if g_id in domain_gos else "BLASTp Homology"
            evidence_gos.append({
                "go_id": g_id,
                "name": info["name"],
                "aspect": info["namespace"],
                "score": 1.0,
                "source": src,
            })

        eff_score = round(float(eff_probs[idx]), 4)
        cys_pct_val = float(p_row["AAC_C"])
        is_cys_rich_secretome = (
            int(p_row["length"]) <= 250
            and top_loc[0] == "Secreted"
            and top_loc[1] >= 0.90
            and cys_pct_val >= 5.0
        )
        if eff_score >= 0.50:
            eff_call = "High Effector Candidate"
        elif is_cys_rich_secretome:
            eff_call = "Putative Cys-Rich Secreted Candidate"
        elif eff_score >= 0.20:
            eff_call = "Moderate / Secreted"
        else:
            eff_call = "Low / Non-Effector"

        entry = {
            "protein_id": pid,
            "length": int(p_row["length"]),
            "molecular_weight_da": round(float(p_row["molecular_weight"]), 1),
            "isoelectric_point": round(float(p_row["isoelectric_point"]), 2),
            "gravy": round(float(p_row["gravy"]), 3),
            "cys_percent": round(float(p_row["AAC_C"]), 2),
            "predicted_localization": top_loc[0],
            "localization_confidence": top_loc[1],
            "localization_probabilities": loc_dict,
            "effector_probability": eff_score,
            "effector_classification": eff_call,
            "top_blast_hit": top_blast,
            "pfam_domains": domains,
            "evidence_go_terms": evidence_gos,
            "ml_go_terms": ml_go_hits,
        }
        detailed_results.append(entry)

        summary_rows.append({
            "protein_id": pid,
            "length": entry["length"],
            "predicted_localization": entry["predicted_localization"],
            "loc_confidence": entry["localization_confidence"],
            "effector_prob": eff_score,
            "effector_call": eff_call,
            "top_blast_homolog": top_blast["stitle"][:70] if top_blast else "No Swiss-Prot hit",
            "blast_pident": top_blast["pident"] if top_blast else 0.0,
            "pfam_domains": ";".join(dict.fromkeys(d["pfam_name"] for d in domains)) if domains else "None",
            "top_go_terms": ";".join(f"{g['go_id']} ({g['name']})" for g in (evidence_gos[:3] + ml_go_hits[:3])),
        })

        md_lines.append(f"## Protein: `{pid}` ({entry['length']} aa | {entry['molecular_weight_da']} Da | pI {entry['isoelectric_point']})")
        md_lines.append(f"- **Predicted Subcellular Localization:** `{top_loc[0]}` (confidence: `{top_loc[1]:.2%}`)")
        md_lines.append(f"- **Fungal Effector / Virulence Score:** `{eff_score:.4f}` (**{eff_call}**)")
        if top_blast:
            md_lines.append(f"- **Top Fungal Homolog (BLASTp):** `{top_blast['hit_accession']}` — {top_blast['stitle']} (`{top_blast['pident']}%` identity, E-value `{top_blast['evalue']:.2e}`)")
        else:
            md_lines.append("- **Top Fungal Homolog (BLASTp):** No significant match in Swiss-Prot Fungi (`E < 1e-5`)")
        if domains:
            dom_str = ", ".join(f"`{d['pfam_name']}` ({d['pfam_acc']}, {d['region']}, E={d['evalue']:.1e})" for d in domains)
            md_lines.append(f"- **Pfam Domains (HMMER):** {dom_str}")
        else:
            md_lines.append("- **Pfam Domains (HMMER):** No conserved Pfam-A domains detected (`E < 1e-3`)")
        all_gos = (evidence_gos[:5] + [g for g in ml_go_hits if g["go_id"] not in {e["go_id"] for e in evidence_gos}][:5])
        if all_gos:
            md_lines.append("- **Predicted Gene Ontology (GO) Annotations:**")
            for g in all_gos:
                md_lines.append(f"  - `{g['go_id']}` — **{g['name']}** (*{g['aspect']}*, {g['source']}, score `{g['score']:.2f}`)")
        md_lines.append("")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_path / "predictions_summary.csv", index=False)
    with open(out_path / "predictions_detailed.json", "w") as fh:
        json.dump(detailed_results, fh, indent=2)
    report_md = "\n".join(md_lines)
    with open(out_path / "FungiProt_Report.md", "w") as fh:
        fh.write(report_md)
    report_html = build_html_report(detailed_results, input_fasta=input_fasta, rejected=rejected)
    with open(out_path / "FungiProt_Report.html", "w", encoding="utf-8") as fh:
        fh.write(report_html)

    return {
        "summary_df": summary_df,
        "detailed": detailed_results,
        "report_md": report_md,
        "report_html": report_html,
        "html_path": str(out_path / "FungiProt_Report.html"),
    }


def main():
    parser = argparse.ArgumentParser(description="Run FungiProt-AI unified prediction pipeline on a FASTA file.")
    parser.add_argument("-i", "--input", required=True, help="Input query FASTA file")
    parser.add_argument("-o", "--output-dir", default="results/latest_run", help="Output directory")
    parser.add_argument("-t", "--threads", type=int, default=8, help="CPU threads for BLASTp & HMMER")
    args = parser.parse_args()

    res = run_pipeline(args.input, output_dir=args.output_dir, threads=args.threads)
    print(f"Generated CSV, JSON, Markdown, and HTML report -> {res['html_path']}")


if __name__ == "__main__":
    main()
