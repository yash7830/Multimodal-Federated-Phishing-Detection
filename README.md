# Multimodal Federated Detection of Malicious Attachments

MTech Cybersecurity research project. Detects malicious **PDF, HTML, Word, and Excel**
attachments using two centralized ML baselines and two multimodal federated models, then
deploys the federated model for direct-file inference with SHAP and LIME explanations.

---

## 1. Project overview

Four final experiments, no others:

| # | Model | Role |
|---|---|---|
| 1 | **Random Forest** | centralized ML baseline |
| 2 | **XGBoost** | centralized ML baseline |
| 3 | **MFL FedAvg** | federated baseline |
| 4 | **MFL FedProx** | proposed model (deployed for inference) |

All four are trained and evaluated on the released CIC-Trap4Phish feature tables and
scored on **byte-identical test sets** of 15,860 samples, so the comparison is
like-for-like.



## 2. Architecture

```
Raw file (PDF / HTML / DOCX / XLSX)
        │
        ▼  modality identification (by structure, not extension alone)
        │
        ▼  modality-specific feature extraction
        │
        ▼  train-fitted StandardScaler (per modality)
        │
        ▼  modality encoder → 32-D shared latent space → shared classifier
        │
        ▼
NORMAL / MALICIOUS
        │
        ▼  malicious probability + normal probability + confidence + risk level
        │
        ▼  SHAP + LIME
```

Federated training uses the CSV feature tables, not raw files:

| Client | Modalities held |
|---|---|
| 0 | PDF + HTML |
| 1 | HTML + Word |
| 2 | PDF + Excel |

Each modality has its own encoder (`10→32` for PDF/Word/Excel, `13→32` for HTML). Only
clients owning a modality update that encoder; the shared classifier is aggregated from
all three. Aggregation is **modality-aware block-wise weighted averaging**
(`cic_trap4phish_mfl/server_app.py`).

- **MFL FedAvg** — proximal term µ = 0
- **MFL FedProx** — proximal term µ = 0.1, applied client-side; identical server aggregation

## 3. Dataset modalities

```
dataset/
├── PDF/     PDF_All_features.csv      PDF_Top10_features.csv
├── HTML/    HTML_All_Features.csv     HTML_Top13_Features.csv
├── Word/    Word_All_features.csv     Word_Top10_Features.csv
├── Excel/   Excel_All_Features.csv    Excel_Top10_Features.csv
└── Readme.txt
```

| Modality | Rows | Train | Test | Benign / Malicious |
|---|---:|---:|---:|---|
| PDF | 19,296 | 15,436 | 3,860 | 9,297 / 9,999 |
| HTML | 19,997 | 15,997 | 4,000 | 9,998 / 9,999 |
| Word | 20,000 | 16,000 | 4,000 | 10,000 / 10,000 |
| Excel | 20,000 | 16,000 | 4,000 | 10,000 / 10,000 |
| **Pooled test** | | | **15,860** | |

Labels: `0` = benign, `1` = malicious. The final experiments use the **Top** feature
files; the **All** files are kept for feature-selection and leakage analysis.

> **Do not rename the dataset files.** Casing is inconsistent — three use a lowercase
> `features` — and all code matches what is on disk. Renaming breaks every path on Linux,
> where lookups are case-sensitive.

### Sample-level pairing — important methodological constraint

The four modality datasets are **not paired at sample level**. There is no document that
appears as a PDF row, an HTML row, a Word row, and an Excel row.

Therefore this system does **not** perform row-level multimodal fusion of one document.
It is **heterogeneous multimodal federated learning**: modality-specific encoders project
into a shared latent space, and a single classifier is federated across clients holding
different modality subsets. "Pooled" metrics mean *every test document scored once,
whatever its type* — not four views of one document combined.

## 4. Feature schemas

Never mix columns between modalities; each encoder has a fixed input width.

| Modality | Count | Features |
|---|---:|---|
| **PDF** | 10 | `text_length`, `total_filters`, `title_chars`, `file_size`, `object_count`, `stream_count`, `endstream_count`, `metadata_size`, `valid_pdf_header`, `entropy_of_streams` |
| **HTML** | 13 | `url_punct_char_count`, `tag_count`, `whitespace_ratio`, `entropy`, `form_count`, `embedded_js_count`, `html_whitespace_ratio`, `script_entropy`, `min_link_length`, `external_link_count`, `total_script_characters`, `internal_link_count`, `url_digit_count` |
| **Word** | 10 | `ole_object_count`, `ole_object_type_count`, `macro_present`, `dde_present`, `vba_keywords_count`, `entropy`, `struct_ContentType`, `struct_PartName`, `file_size`, `struct_pos` |
| **Excel** | 10 | `entropy_of_text`, `macro_chr_count`, `macro_vocab_size`, `macro_arithmetic_operator_count`, `macro_token_count`, `macro_max_line_length`, `remote_template_present`, `numeric_cell_count`, `string_cell_count`, `avg_cell_length` |

Defined once in `fl-multimodal/cic_trap4phish_mfl/data.py` and reused everywhere.

## 5. Random Forest

Centralized `sklearn` Random Forest, `n_estimators=200`, `random_state=42`, one model per
modality (the schemas differ, so a single feature matrix is impossible).

- Code: `src/baselines/train_baselines.py`
- Models: `results/random_forest/model/{PDF,HTML,Word,Excel}.joblib`
- Predictions: `results/random_forest/predictions/`
- Metrics: `results/random_forest/metrics.csv`

## 6. XGBoost

Centralized XGBoost, `n_estimators=200`, `max_depth=6`, `learning_rate=0.1`,
`random_state=42`. Same split, same scaler, same per-modality structure.

- Code: `src/baselines/train_baselines.py`
- Outputs: `results/xgboost/` (same layout as Random Forest)

**Leakage control.** `train_baselines.py` imports `global_split()` and `scaler()` from
`cic_trap4phish_mfl.data` rather than re-splitting. The split is stratified and seeded;
the scaler is fit on the train split only. No test row participates in fitting anything,
and the baselines are scored on exactly the samples the federated models see.

## 7. MFL FedAvg

Flower simulation, three heterogeneous clients, modality-aware aggregation, 5 rounds.

```bash
cd fl-multimodal
flwr run . --run-config "algorithm='fedavg'"
python evaluate_mfl_fedavg.py
```

- Model: `results/mfl_fedavg/mfl_fedavg_global_model.pt`
- Metrics: `results/mfl_fedavg/mfl_fedavg_test_results.csv`

## 8. MFL FedProx (proposed)

Identical architecture and aggregation; adds the FedProx proximal term on the client.

```bash
cd fl-multimodal
flwr run . --run-config "algorithm='fedprox' proximal-mu=0.1"
python evaluate_mfl_fedprox.py
```

- Model: `results/mfl_fedprox/mfl_fedprox_global_model.pt` — **used by final inference**
- Metrics: `results/mfl_fedprox/mfl_fedprox_test_results.csv`

## 9. Training

```bash
# Centralized baselines — both models, all four modalities 
python src/baselines/train_baselines.py

# Federated — from fl-multimodal/
cd fl-multimodal
flwr run . --run-config "algorithm='fedavg'"
flwr run . --run-config "algorithm='fedprox' proximal-mu=0.1"
```

Defaults in `fl-multimodal/pyproject.toml`: 5 rounds, 2 local epochs, batch size 64,
learning rate 0.001, 3 SuperNodes.

> `flwr run` **overwrites** `results/mfl_*/`. The checkpoints there are the documented
> ones. Back them up before retraining, or your documented results are gone.

## 10. Evaluation

```bash
python src/evaluation/compare_models.py
```

Reads the baselines' saved metrics, re-runs both MFL checkpoints in inference mode, and
writes:

- `results/comparison/model_comparison.csv` — the four-model pooled table
- `results/comparison/model_comparison_per_modality.csv`
- all comparison graphs and confusion matrices

### Final results — pooled over 15,860 test samples

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | **0.9835** | **0.9862** | 0.9810 | **0.9836** | **0.9984** |
| XGBoost | 0.9818 | 0.9826 | 0.9813 | 0.9819 | 0.9982 |
| MFL FedAvg | 0.8711 | 0.8718 | 0.8728 | 0.8723 | 0.9308 |
| MFL FedProx | 0.9435 | 0.9378 | **0.9511** | 0.9444 | 0.9874 |

Read this honestly: **the centralized baselines win.** Random Forest beats the proposed
federated model by about 4 accuracy points. That is the expected cost of federation — the
baselines see every training row, the federated clients never share raw data. The
contribution is privacy-preserving training at a measured accuracy cost, not a win over
centralized ML.

## 11. Communication overhead

Measured from real Flower message payloads, not estimated from parameter counts.
Instrumentation is `CommunicationLedger` in `cic_trap4phish_mfl/server_app.py`, hooked
into `configure_train`, `configure_evaluate`, and `aggregate_train`.

Two quantities are recorded per message:

- `Payload_Bytes` — `ArrayRecord.count_bytes()`, the serialized record including
  per-tensor dtype/shape metadata
- `Wire_Bytes` — `len(ArrayRecord.deflate())`, the compressed form actually transmitted

```bash
# after both federated runs
python src/evaluation/communication_report.py
```

| Model | Rounds | Clients | Upload | Download | Total payload | Total wire |
|---|---:|---:|---:|---:|---:|---:|
| MFL FedAvg | 5 | 3 | 456,360 B | 912,720 B | 1,369,080 B | 150,885 B |
| MFL FedProx | 5 | 3 | 456,360 B | 912,720 B | 1,369,080 B | 150,885 B |

Per client per round: 30,424 B up + 60,848 B down = 91,272 B. Download is 2× upload
because the server broadcasts the global model for both the train and evaluate phases,
while only train replies carry arrays back.

**FedAvg and FedProx cost exactly the same.** The proximal term modifies the client's
local loss and adds nothing to any message — so on this evidence FedProx's stability
benefit is free in bandwidth.

Why estimation was not acceptable: the naive `num_params × 4` figure is **27,268 B**,
which is 12% below the measured 30,424 B payload and 8× above the 3,353 B actually sent
after deflation. It is wrong in both directions at once.

Outputs: `results/comparison/communication_overhead.csv`,
`results/comparison/communication_comparison.png`.

## 12. SHAP

`fl-multimodal/final_inference/xai.py`. Background samples are drawn from the **training
split** of the Top feature tables, using the same scaler as training, so explanations are
in the model's own input space. Returns a base value plus per-feature contributions
ranked by absolute impact, each tagged `SUPPORTS_MALICIOUS` or `SUPPORTS_NORMAL`.

## 13. LIME

Same module. Fits a local surrogate around the single sample
(`LimeTabularExplainer`, 1,000 perturbations) and returns weighted decision rules such as
`script_entropy <= 4.43`. LIME rules describe only the neighbourhood of the file being
scored.

Both explainers run automatically inside `final_detector.py`; no extra command is needed.

## 14. Direct inference

```bash
cd fl-multimodal
python -m final_inference.final_detector /path/to/file.pdf
python -m final_inference.final_detector /path/to/file.html
python -m final_inference.final_detector /path/to/file.docx
python -m final_inference.final_detector /path/to/file.xlsx --json-output out.json
```

Pipeline: detect modality → extract that modality's features → load FedProx weights →
scale → predict → malicious probability, normal probability, confidence → risk level →
SHAP → LIME.

Risk thresholds on malicious probability: `<0.20` LOW, `<0.50` MODERATE, `<0.80` HIGH,
`≥0.80` CRITICAL.

## 15. Frontend

```bash
streamlit run app.py
```

Opens on `http://localhost:8501`. Upload one PDF / HTML / DOCX / XLSX file and the page
shows file name, detected modality, prediction, malicious probability, normal
probability, confidence, risk level, a plain-language reading of the verdict, then SHAP
and LIME explanations and the extracted feature table.

## 16. Installation

Python **3.11.x** required (`fl-multimodal/pyproject.toml` pins `>=3.11,<3.12`).

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / WSL / macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Every pin in `requirements.txt` was installed and verified together on Windows 11 /
Python 3.11.9 with CPU-only torch.

If you run Flower from an unusual working directory, set the project root explicitly:

```bash
export CIC_TRAP4PHISH_ROOT=/path/to/Project      # Windows: $env:CIC_TRAP4PHISH_ROOT
```

`flwr run` stages the app into `~/.flwr/apps/`, so without this the code falls back to
searching for the directory containing `dataset/`.

## 17. Running the frontend

```bash
streamlit run app.py
```

To generate test documents first:

```bash
python docs/make_test_files.py
```

Writes structurally valid PDF / HTML / DOCX / XLSX files to `docs/sample_files/`. These
are **synthetic and minimal** — they verify the plumbing, not detection quality, and
several are scored MALICIOUS because they fall outside the training distribution.

## 18. Running experiments

```bash
# 1. baselines
python src/baselines/train_baselines.py

# 2. federated (both algorithms)
cd fl-multimodal
flwr run . --run-config "algorithm='fedavg'"
flwr run . --run-config "algorithm='fedprox' proximal-mu=0.1"
cd ..

# 3. comparison table + graphs + confusion matrices
python src/evaluation/compare_models.py

# 4. communication overhead
python src/evaluation/communication_report.py

# 5. verify everything
python docs/smoke_test.py
```

## 19. Viewing results

```
results/
├── random_forest/     model/*.joblib  predictions/  metrics.csv  confusion_matrix.{png,csv}
├── xgboost/           model/*.joblib  predictions/  metrics.csv  confusion_matrix.{png,csv}
├── mfl_fedavg/        *_global_model.pt  *_test_results.csv  predictions/  confusion_matrix.{png,csv}
├── mfl_fedprox/       *_global_model.pt  *_test_results.csv  predictions/  confusion_matrix.{png,csv}
├── comparison/
│   ├── model_comparison.csv                 the four-model table
│   ├── model_comparison_per_modality.csv
│   ├── communication_overhead.csv
│   ├── accuracy_comparison.png
│   ├── precision_comparison.png
│   ├── recall_comparison.png
│   ├── f1_comparison.png
│   ├── roc_auc_comparison.png
│   ├── overall_comparison.png
│   ├── confusion_matrices.png
│   ├── per_modality_f1.png
│   └── communication_comparison.png
└── reruns/            second training run + variance analysis (see its README)
```

Graphs use matplotlib only — seaborn is deliberately not a dependency — with consistent
model ordering: Random Forest, XGBoost, MFL FedAvg, MFL FedProx.

---

## Repository layout

```
Project/
├── src/
│   ├── baselines/      train_baselines.py  (single RF + XGBoost implementation)│
│   └── evaluation/     compare_models.py, communication_report.py
├── fl-multimodal/      Flower MFL app + final inference  
│   ├── cic_trap4phish_mfl/    model, data, client, server (+ communication ledger)
│   └── final_inference/       detector, extractors, SHAP/LIME
├── results/            see §19
├── docs/               smoke_test.py, make_test_files.py
├── app.py              Streamlit frontend
├── requirements.txt
└── README.md
```


