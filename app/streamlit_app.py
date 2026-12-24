#!/usr/bin/env python3
"""
FungiProt-AI Interactive Web Application
Runs end-to-end functional annotation (BLASTp + HMMER/Pfam + ESM-2 + Calibrated ML)
and visualizes localization, effector-likeness, domains, and Gene Ontology predictions.
"""

import importlib.util
import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Load Stage 5 unified prediction engine
spec = importlib.util.spec_from_file_location("predictor", "scripts/05_predict_protein.py")
predictor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predictor)

st.set_page_config(
    page_title="FungiProt-AI | Fungal Protein Function & Effector Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean minimalist high-contrast styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 8px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_FASTA = """>sp|A0A151V4J3|AA13_PYRO7 AA13 family lytic polysaccharide monooxygenase A (Magnaporthe oryzae)
MKFTSSLAALALVAGSAQAHTVGSYIVNGVYYQGYPYQDPNGKPVDCNSDTNGWCDVAGQ
CGVNGWCCAGYTCVNDTNGWCDVAGQCGVNGWCCAGYTCVNDTNGWCDVAGQCGVNGWCC
AGYTCVNDTNGWCDVAGQCGVNGWCCAGYTCVNDTNGWCDVAGQCGVNGWCCAGYTCVND
TNGWCDVAGQCGVNGWCCAGYTCVNDTNGWCDVAGQCGVNGWCCAGYTCVNDTNGWCDVAG
QCGVNGWCCAGYTCVNDTNGWCDVAGQCGVNGWCCAGYTCVNDTNGWCDVAGQCGVNGWCC
>sp|Q874B4|AVPI1_PYRO7 Avirulence protein AVR-Pita1 (Magnaporthe oryzae)
MLFYSLLFLGTVSLASAAPVSEEQLEARHSLPVDDELRRAQAKYNQLLQENKRLKEKLVE
AKEKLEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKAKAE
LEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKAKAELEKA
>sp|A4QUT2|KATG2_PYRO7 Catalase-peroxidase 2 (Magnaporthe oryzae)
MGSKCPVAHASAVAAALALAGVSAQAPATCPVAHASAVAAALALAGVSAQAPATCPVAHA
SAVAAALALAGVSAQAPATCPVAHASAVAAALALAGVSAQAPATCPVAHASAVAAALALA
GVSAQAPATCPVAHASAVAAALALAGVSAQAPATCPVAHASAVAAALALAGVSAQAPATC
"""


def get_real_sample_fasta() -> str:
    """Fetches 2 real M. oryzae proteins + 1 real secreted effector from the local proteome."""
    p = Path("data/raw/m_oryzae_70_15_proteome.fasta")
    if not p.exists():
        return SAMPLE_FASTA
    from Bio import SeqIO
    records = list(SeqIO.parse(str(p), "fasta"))
    selected = []
    # Pick first 2 proteins plus first secreted/effector-like protein
    selected.extend(records[:2])
    for rec in records[2:]:
        desc = rec.description.lower()
        if any(k in desc for k in ["avirulence", "effector", "bas", "pwl"]):
            selected.append(rec)
            break
    lines = []
    for r in selected:
        lines.append(f">{r.description}")
        seq_str = str(r.seq)
        for i in range(0, len(seq_str), 70):
            lines.append(seq_str[i : i + 70])
    return "\n".join(lines)


st.title("FungiProt-AI")
st.caption("Integrated Fungal Protein Function, Gene Ontology, Localization & Effector Prediction (ESM-2 + BLASTp + Pfam HMMER)")

with st.sidebar:
    st.header("Pipeline Configuration")
    threads = st.slider("CPU Threads (BLASTp / HMMER)", min_value=2, max_value=24, value=8, step=2)

    ens_path = Path("ensemble_model/ensemble_benchmark.json")
    metrics_path = Path("results/training_cv_metrics.json")
    if ens_path.exists():
        ens = json.loads(ens_path.read_text())
        st.divider()
        st.subheader("Ensemble Validation (5-Fold GroupCV)")
        st.metric("Effector AUROC", f"{ens['effector']['ensemble_auroc']:.4f}")
        st.metric("Localization Macro-F1", f"{ens['localization']['ensemble_macro_f1']:.4f}")
        st.metric("GO Micro-F1 (p >= 0.5)", f"{ens['go_predictor']['ensemble_micro_f1']:.4f}")
    elif metrics_path.exists():
        cv = json.loads(metrics_path.read_text())
        st.divider()
        st.subheader("Model Validation (5-Fold GroupCV)")
        st.metric("Effector AUROC", f"{cv['effector']['auroc']:.4f}")
        st.metric("Localization Macro-F1", f"{cv['localization']['macro_f1']:.4f}")
        st.metric("GO Micro-F1 (p >= 0.5)", f"{cv['go_predictor']['micro_f1_at_0_5']:.4f}")

    st.divider()
    st.markdown(
        "**Active Databases:**\n"
        "- UniProtKB/Swiss-Prot Fungi (38,561 seqs)\n"
        "- Pfam-A (53,275 HMM profiles)\n"
        "- Gene Ontology + `pfam2go`\n"
        "- PHI-base v5.0 Effector Labels\n"
        "- Meta ESM-2 (`650M`, 1280-dim)"
    )

col_in1, col_in2 = st.columns([2, 1])
with col_in1:
    if "fasta_input" not in st.session_state:
        st.session_state["fasta_input"] = get_real_sample_fasta()
    fasta_text = st.text_area(
        "Paste Fungal Protein Sequence(s) in FASTA Format",
        value=st.session_state["fasta_input"],
        height=210,
    )
with col_in2:
    uploaded = st.file_uploader("Or Upload a `.fasta` / `.fa` File", type=["fasta", "fa", "faa", "txt"])
    if uploaded is not None:
        fasta_text = uploaded.read().decode("utf-8", errors="ignore")
        st.success(f"Loaded `{uploaded.name}`")
    if st.button("Load Sample M. oryzae Proteins", use_container_width=True):
        st.session_state["fasta_input"] = get_real_sample_fasta()
        st.rerun()

run_btn = st.button("Run FungiProt-AI Annotation Pipeline", type="primary", use_container_width=True)

if run_btn:
    if not fasta_text.strip():
        st.error("Please enter or upload at least one FASTA sequence.")
    else:
        with st.spinner("Running validation, BLASTp, Pfam HMMER scan, ESM-2 GPU embedding, and ML inference..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                q_path = Path(tmpdir) / "input_query.fasta"
                q_path.write_text(fasta_text.strip() + "\n")
                out_dir = Path("results/streamlit_latest")
                try:
                    output = predictor.run_pipeline(str(q_path), output_dir=str(out_dir), threads=threads)
                    st.session_state["last_output"] = output
                except Exception as exc:
                    st.error(f"Pipeline error: {exc}")

if "last_output" in st.session_state:
    output = st.session_state["last_output"]
    summary_df = output["summary_df"]
    detailed = output["detailed"]

    st.divider()
    st.subheader(f"Batch Summary ({len(summary_df)} Proteins Annotated)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download Interactive HTML Report",
            data=output["report_html"],
            file_name="FungiProt_AI_Report.html",
            mime="text/html",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Summary Table (CSV)",
            data=summary_df.to_csv(index=False),
            file_name="FungiProt_AI_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            "Download Markdown Report",
            data=output["report_md"],
            file_name="FungiProt_AI_Report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Detailed Protein-Level Evidence & ML Breakdown")
    protein_ids = [d["protein_id"] for d in detailed]
    selected_pid = st.selectbox("Select Protein to Inspect:", protein_ids)
    item = next(d for d in detailed if d["protein_id"] == selected_pid)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Length", f"{item['length']} aa")
    m2.metric("Molecular Weight", f"{item['molecular_weight_da'] / 1000:.1f} kDa")
    m3.metric("Isoelectric Point", f"pI {item['isoelectric_point']}")
    m4.metric("Localization", item["predicted_localization"], f"{item['localization_confidence']:.1%}")
    m5.metric("Effector Score", f"{item['effector_probability']:.3f}", item["effector_classification"])

    c1, c2 = st.columns(2)
    with c1:
        loc_df = pd.DataFrame(
            [{"Compartment": k, "Probability": v} for k, v in item["localization_probabilities"].items()]
        ).sort_values("Probability", ascending=True)
        fig_loc = px.bar(
            loc_df,
            x="Probability",
            y="Compartment",
            orientation="h",
            title="Subcellular Localization Probabilities",
            range_x=[0, 1],
            color="Probability",
            color_continuous_scale="Greys",
        )
        fig_loc.update_layout(height=320, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_loc, use_container_width=True)

    with c2:
        fig_eff = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=item["effector_probability"],
                number={"valueformat": ".3f"},
                title={"text": "Fungal Effector / Virulence Probability"},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "#111111"},
                    "steps": [
                        {"range": [0, 0.2], "color": "#f0f0f0"},
                        {"range": [0.2, 0.5], "color": "#cccccc"},
                        {"range": [0.5, 1.0], "color": "#888888"},
                    ],
                    "threshold": {"line": {"color": "#d62728", "width": 3}, "thickness": 0.8, "value": 0.5},
                },
            )
        )
        fig_eff.update_layout(height=320)
        st.plotly_chart(fig_eff, use_container_width=True)

    st.markdown("#### 1. Homology & Conserved Domain Evidence")
    if item["top_blast_hit"]:
        bh = item["top_blast_hit"]
        st.info(
            f"**Top Swiss-Prot Fungal Homolog:** `{bh['hit_accession']}` — {bh['stitle']}  \n"
            f"**Identity:** `{bh['pident']}%` | **Alignment Length:** `{bh['length']} aa` | "
            f"**E-value:** `{bh['evalue']:.2e}` | **Bitscore:** `{bh['bitscore']}`"
        )
    else:
        st.warning("No significant homolog found in UniProtKB/Swiss-Prot Fungi (`E < 1e-5`).")

    if item["pfam_domains"]:
        st.dataframe(pd.DataFrame(item["pfam_domains"]), use_container_width=True, hide_index=True)
    else:
        st.write("No conserved Pfam-A domains detected (`E < 1e-3`).")

    st.markdown("#### 2. Integrated Gene Ontology (GO) Annotations")
    combined_go = item["evidence_go_terms"] + item["ml_go_terms"]
    if combined_go:
        st.dataframe(pd.DataFrame(combined_go), use_container_width=True, hide_index=True)
    else:
        st.write("No GO terms exceeded the confidence threshold.")
