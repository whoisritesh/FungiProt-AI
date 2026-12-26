# FungiProt-AI

Hybrid deep learning and multi-evidence bioinformatics pipeline for fungal protein functional annotation, subcellular localization, effector/virulence prediction, and Gene Ontology (GO) assignment.

Built and benchmarked on the *Magnaporthe oryzae* 70-15 proteome using **ESM-2 (650M)** sequence embeddings, **437** physicochemical descriptors, **BLASTp** homology (UniProtKB/Swiss-Prot Fungi), **HMMER (`hmmscan`)** Pfam-A domain profiling, and an out-of-fold optimized **XGBoost/Logistic Regression + PyTorch MLP Ensemble**.

---

## Key Features

- **Unified One-File Pipeline (`fungiprot_pipeline.py`)**: End-to-end inference from raw FASTA to CSV, JSON, Markdown, and interactive searchable HTML reports.
- **Orthogonal Dual-Model Ensemble**:
  - **Model 1 (`models/`)**: Isotonic-calibrated `XGBClassifier` (Effector & Localization) + `OneVsRestClassifier(LogisticRegression)` (Top 50 GO terms).
  - **Model 2 (`model2/`)**: PyTorch GPU Multi-Layer Perceptrons (`BatchNorm1d + GELU + Dropout + AdamW`).
  - **Combined Ensemble (`ensemble_model/`)**: Out-of-fold weighted blend tuned on 40%-identity MMseqs2 `GroupKFold` splits.
- **Biological Consistency Guardrails**:
  - Localization-aware GO filtering suppresses contradictory intracellular/nuclear GO terms when `Secreted` confidence is >= 90%.
  - Cysteine-rich secretome flagging highlights short (<= 250 aa), secreted (>= 90%), Cys-rich (>= 5%) candidates even below the 0.50 effector threshold.
- **Interactive Web App (`app/streamlit_app.py`)**: Browser-based upload, visualization, and one-click HTML/CSV/Markdown report downloads.

---

## 5-Fold 40%-Identity GroupKFold Benchmarks

Evaluated on **38,404** Swiss-Prot fungal proteins clustered into **16,540** clusters at 40% sequence identity using **MMseqs2** to prevent homology leakage.

| Task | Model 1 (XGBoost / OvR LR) | Model 2 (PyTorch MLP) | Combined Ensemble | Optimal Weights |
| :--- | :---: | :---: | :---: | :--- |
| **Effector / Virulence** | AUROC `0.9622` / AUPRC `0.3668` | AUROC `0.8619` / AUPRC `0.3197` | **AUROC `0.9604` / AUPRC `0.3716`** | `0.93 XGB + 0.07 MLP` |
| **Subcellular Localization** | Macro-F1 `0.7094` | Macro-F1 `0.7741` | **Macro-F1 `0.7796`** | `0.54 XGB + 0.46 MLP` |
| **Multi-Label GO (Top 50)** | Micro-F1 `0.5458` | Micro-F1 `0.6082` | **Micro-F1 `0.6161`** | `0.32 LR + 0.69 MLP` |

---

## *Magnaporthe oryzae* 70-15 Uncharacterized Proteome Screen

Screened all **4,068** uncharacterized proteins (>= 30 aa) from *M. oryzae* 70-15 (`results/m_oryzae_uncharacterized_screen/`):

- **Novel proteins (no Swiss-Prot hit, E < 1e-5)**: `3,815` (`93.8%`)
- **High Effector Candidates (score >= 0.50)**: `140` (led by `G4MMM5` at `0.9086`, `G4N1I1` at `0.8985`, and `G4N6S9` carrying the `MoCEP3` domain at `0.8541`)
- **Putative Cys-Rich Secreted Candidates**: `37`
- **Localization Breakdown**: Nucleus (`1,466`), Membrane (`1,059`), Secreted (`627`), Cytoplasm (`461`), Mitochondrion (`451`), ER_Golgi (`4`)

---

## Repository Structure

FungiProt-AI/
├── fungiprot_pipeline.py                  # Standalone one-file end-to-end runner
├── app/
│   └── streamlit_app.py                   # Interactive web interface
├── scripts/
│   ├── 01_validate_and_features.py        # FASTA QC + 437 physicochemical descriptors
│   ├── 04b_train_model2_mlp.py            # Orthogonal PyTorch GPU MLP training
│   ├── 04c_build_ensemble.py              # Out-of-fold ensemble weight optimizer
│   ├── 05_predict_protein.py              # Modular inference + HTML report generator
│   └── 06_screen_uncharacterized_proteome.py # Full-proteome batch screening
├── ensemble_model/
│   └── ensemble_benchmark.json            # OOF validation benchmarks & blend weights
├── results/
│   ├── training_cv_metrics.json           # Model 1 CV metrics
│   └── m_oryzae_uncharacterized_screen/   # Summary JSON & ranked candidate CSV
├── requirements.txt
├── SOFTWARE_AND_DATABASES.txt
└── .gitignore

---

## Quick Start

### 1. Environment Setup (Rootless via micromamba)
micromamba create -n fungiprot python=3.11 -c conda-forge -c bioconda blast hmmer mmseqs2 -y
micromamba activate fungiprot
pip install -r requirements.txt

### 2. Run the One-File Pipeline on Any FASTA
python fungiprot_pipeline.py -i path/to/input.fasta -o results/my_run -t 16

Outputs generated in `results/my_run/`:
- `FungiProt_Report.html` (interactive searchable report)
- `predictions_summary.csv`
- `predictions_detailed.json`
- `FungiProt_Report.md`

### 3. Launch the Streamlit Web App
streamlit run app/streamlit_app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true

---

## Author
Ritesh Kumar Padhan (`whoisritesh`) — Integrated MSc Life Science, NIT Rourkela


Repo Structure details

FungiProt-AI/
├── fungiprot_pipeline.py                          # Standalone one-file end-to-end runner (FASTA -> HTML/CSV/JSON/MD)
├── requirements.txt                               # Python dependencies for pip install
├── .gitignore                                     # Excludes heavy databases/, embeddings/, features/, *.joblib weights
├── README.md                                      # GitHub project overview & quick-start guide
├── SOFTWARE_AND_DATABASES.txt                     # Exact tool versions, install sources & database links
├── PROJECT_DOCUMENTATION.txt                      # Full technical write-up, problem statement & outputs (above)
│
├── app/
│   └── streamlit_app.py                           # Interactive web UI (FASTA upload, ensemble metrics, downloads)
│
├── config/
│   └── pipeline_config.yaml                       # Pipeline configuration parameters
│
├── scripts/                                       # Modular pipeline stages (development, training & screening)
│   ├── 01_validate_and_features.py                # FASTA validation + 437 physicochemical descriptors
│   ├── 02_build_training_dataset.py               # Builds Swiss-Prot fungal training dataset & labels
│   ├── 02b_enrich_phibase_labels.py               # Integrates PHI-base v5.0 effector/virulence labels
│   ├── 03_extract_esm2_embeddings.py              # GPU ESM-2 (650M) embedding extraction
│   ├── 04_train_models.py                         # Trains Model 1 (XGBoost + OvR Logistic Regression)
│   ├── 04b_train_model2_mlp.py                    # Trains Model 2 (PyTorch GPU MLPs)
│   ├── 04c_build_ensemble.py                      # Optimizes OOF blend weights & saves ensemble_config.joblib
│   ├── 05_predict_protein.py                      # Modular inference + BLASTp/HMMER + full HTML report
│   ├── 06_screen_uncharacterized_proteome.py      # Full-proteome batch screen (M. oryzae 70-15)
│   └── test_esm2_gpu.py                           # Quick GPU sanity check for ESM-2 loading
│
├── jobs/                                          # HPC helper shell scripts
│   ├── launch_gpu_job.sh                          # Launches GPU embedding/training jobs
│   ├── run_blastp.sh                              # Runs NCBI BLASTp against Swiss-Prot Fungi
│   ├── run_hmmer.sh                               # Runs HMMER hmmscan against Pfam-A
│   └── run_mmseqs_cluster.sh                      # Runs MMseqs2 40%-ID clustering for GroupKFold
│
├── data/
│   ├── raw/
│   │   └── m_oryzae_70_15_proteome.fasta          # Complete Magnaporthe oryzae 70-15 proteome (tracked on GitHub)
│   └── reference/
│       ├── fungi_training_labels.parquet          # Curated labels & MMseqs2 cluster IDs
│       ├── fungi_training_sequences.fasta         # Swiss-Prot fungal training sequences
│       └── fungi_training_sequences_verified.fasta# Verified filtered training sequences
│
├── examples/
│   └── ten_sample_benchmark/                      # 10-sample diverse test suite (tracked on GitHub)
│       ├── ten_diverse_samples.fasta              # 10 curated proteins across all compartments/effectors
│       └── results/
│           ├── FungiProt_Report.html              # Interactive report for all 10 samples
│           ├── FungiProt_Report.md                # Markdown report
│           ├── predictions_summary.csv            # Flat summary table
│           ├── predictions_detailed.json          # Full structured predictions
│           ├── query_blastp.tsv                   # Raw BLASTp hits
│           ├── query_clean.fasta                  # Validated query FASTA
│           └── query_pfam.domtblout               # Raw HMMER Pfam-A hits
│
├── models/                                        # [Local, *.joblib ignored] Model 1 (XGBoost + OvR LR)
├── model2/                                        # Model 2 (PyTorch MLP) metrics tracked; *.joblib ignored
│   ├── comparison_report.json                     # Model 1 vs Model 2 comparison metrics
│   └── training_cv_metrics.json                   # Model 2 5-fold GroupKFold metrics
├── ensemble_model/                                # Ensemble metrics tracked; *.joblib ignored
│   └── ensemble_benchmark.json                    # Final OOF blend weights & CV scores
│
├── results/
│   ├── training_cv_metrics.json                   # Model 1 5-fold GroupKFold metrics
│   └── m_oryzae_uncharacterized_screen/           # Results from 4,068 uncharacterized M. oryzae proteins
│       ├── screen_summary_stats.json              # Counts, localization breakdown & runtime
│       ├── top_effector_and_secretome_candidates.csv # 177 prioritized candidates (140 Effector + 37 Cys-Rich)
│       ├── predictions_summary.csv                # Full 4,068-protein summary table
│       ├── predictions_detailed.json              # Full 4,068-protein detailed JSON
│       ├── FungiProt_Report.md                    # Markdown summary
│       ├── FungiProt_Report.html                  # Full 4,068-protein HTML report
│       └── Top_Candidates_Report.html             # Fast HTML report of the 177 prioritized candidates
│
├── databases/                                     # [Local only, ignored] Swiss-Prot BLAST DB, Pfam-A, GO, pfam2go
├── embeddings/                                    # [Local only, ignored] Cached ESM-2 650M embeddings
├── features/                                      # [Local only, ignored] Cached 437 physicochemical features
└── logs/                                          # [Local only, ignored] Background training/screening logs
