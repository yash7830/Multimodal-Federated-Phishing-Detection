# Multimodal Federated Detection of Malicious Attachments

MTech Cybersecurity research project. Detects malicious **PDF, HTML, Word, and Excel**
attachments using centralized ML baselines and two multimodal federated models, then
deploys the federated model for direct-file inference with SHAP and LIME explanations.

---

## 1. Project overview

Six models are compared. The first four are the headline experiments; the last two exist
to decompose *why* the gaps between them appear.

| # | Model | Role |
|---|---|---|
| 1 | **Random Forest** | centralized ML baseline |
| 2 | **XGBoost** | centralized ML baseline |
| 3 | **MFL FedAvg** | federated baseline |
| 4 | **MFL FedProx** | proposed model (deployed for inference) |
| 5 | Centralized MLP | same network, no federation — isolates the cost of federating |
| 6 | Local-only (×3) | one client alone, no collaboration — isolates the gain from joining |

All are scored on **byte-identical test sets** of 15,860 files, so the comparison is
like-for-like.

> **Read "Repeated runs over ten seeds" before citing the FedAvg vs FedProx comparison.** Over ten seeds, FedAvg is
> significantly *more* accurate than FedProx, and there is no evidence FedProx is more
> stable. A single run favours either method by chance.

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
        │
        ▼  plain-language briefing (glossary / optional LLM)
```

Federated training uses the CSV feature tables, not raw files:

| Client | Modalities held | Local training files |
|---|---|---:|
| 0 | PDF + HTML | 12,574 |
| 1 | HTML + Word | 19,198 |
| 2 | PDF + Excel | 18,973 |

Each modality has its own encoder (`10→32` for PDF/Word/Excel, `13→32` for HTML). Only
clients owning a modality update that encoder; the shared classifier is aggregated from
all three. Aggregation is **modality-aware block-wise weighted averaging**
(`cic_trap4phish_mfl/server_app.py`).

- **MFL FedAvg** — proximal term µ = 0
- **MFL FedProx** — proximal term µ = 0.1, applied client-side; identical server aggregation

The union of the three clients' local training sets is **50,745 files**, fewer than the
63,433-file training portion, because each client holds back 20% for validation. Any
baseline meant to isolate the cost of federation must use the same 50,745.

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

## 9. Reproducible runs and per-round logging

Two run-config keys control reproducibility. Both default to the original behaviour.

| Key | Default | Effect |
|---|---|---|
| `seed` | `-1` | Seeds PyTorch, NumPy and `random` in server and clients. `-1` leaves them unseeded. |
| `log-per-round` | `false` | Scores the full test set after every round, writing `results/figures/convergence_<algorithm>.json`. |

```bash
flwr run . --run-config "algorithm='fedprox' proximal-mu=0.1 seed=3 log-per-round=true"
```

Seeding matters. `SEED = 42` in `data.py` fixes only the **data split and client
partition** — it never controlled weight initialization, dropout masks or mini-batch
order. Those were unseeded, which is why two otherwise identical runs produced pooled
accuracies of 0.8711 and 0.9560. With `seed` set, a run is bit-reproducible.

The seed is applied **once per client process**, not once per round, so the RNG stream
advances across rounds exactly as it does unseeded.

## 10. Training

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
> `make_figures.py` does this automatically and restores them after every run.

## 11. Evaluation

```bash
python src/evaluation/compare_models.py
```

Reads the baselines' saved metrics, re-runs both MFL checkpoints in inference mode, and
writes `results/comparison/model_comparison.csv`, the per-modality table, and all
comparison graphs and confusion matrices.

### Single-run pooled results

F1 carries a 95% bootstrap confidence interval over test files, 1,000 resamples.

| Model | Accuracy | Precision | Recall | F1 [95% CI] | ROC-AUC | FPR | FP | FN |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Random Forest | **0.9835** | **0.9862** | 0.9810 | **0.9836** [0.9816, 0.9855] | **0.9984** | **1.40%** | **110** | 152 |
| XGBoost | 0.9818 | 0.9826 | 0.9812 | 0.9819 [0.9798, 0.9838] | 0.9982 | 1.77% | 139 | **150** |
| Centralized MLP | 0.9596 | 0.9638 | 0.9559 | 0.9598 [0.9567, 0.9631] | 0.9940 | 3.65% | 287 | 353 |
| MFL FedAvg | 0.8711 | 0.8718 | 0.8728 | 0.8723 [0.8667, 0.8777] | 0.9308 | 13.07% | 1,027 | 1,018 |
| MFL FedProx | 0.9435 | 0.9378 | **0.9511** | 0.9444 [0.9409, 0.9482] | 0.9874 | 6.42% | 505 | 391 |

Read this honestly: **the centralized baselines win.** Random Forest beats the proposed
federated model by about 4 accuracy points. That is the expected cost of federation — the
baselines see every training row, the federated clients never share raw data. The
contribution is privacy-preserving training at a measured accuracy cost, not a win over
centralized ML.

### Paired comparisons

McNemar's exact test on the 15,860 test files. `n_A` is files only model A gets right.

| Model A | Model B | n_A | n_B | p |
|---|---|---:|---:|---|
| Random Forest | XGBoost | 79 | 52 | 0.023 |
| Random Forest | Centralized MLP | 440 | 62 | 3.1×10⁻⁷¹ |
| Random Forest | MFL FedProx | 691 | 57 | < 10⁻¹⁰⁰ |
| XGBoost | MFL FedProx | 676 | 69 | < 10⁻¹⁰⁰ |
| Centralized MLP | MFL FedProx | 396 | 140 | 2.6×10⁻²⁹ |
| Centralized MLP | MFL FedAvg | 1,528 | 123 | < 10⁻¹⁰⁰ |
| MFL FedProx | MFL FedAvg | 1,394 | 245 | < 10⁻¹⁰⁰ |

Every step is significant, and the ordering is strict:
Random Forest > Centralized MLP > MFL FedProx > MFL FedAvg.

## 12. Repeated runs over ten seeds

Each neural model trained with seeds 0–9. The data split stays at seed 42 throughout, so
the test sets are identical in every run.

| Model | Accuracy | F1 | FPR |
|---|---|---|---|
| MFL FedAvg | **0.9546 ± 0.0010** | **0.9549 ± 0.0011** | 0.0450 ± 0.0039 |
| MFL FedProx | 0.9447 ± 0.0047 | 0.9454 ± 0.0047 | 0.0585 ± 0.0048 |
| Centralized MLP | 0.9599 ± 0.0010 | 0.9601 ± 0.0011 | **0.0378 ± 0.0038** |

| Test | Result |
|---|---|
| Paired *t* (F1, FedProx vs FedAvg) | p = 0.00018 |
| Wilcoxon signed-rank (F1) | p = 0.00195 |
| Brown–Forsythe (variance of F1) | p = 0.120 |

**FedAvg is significantly more accurate than FedProx.** It wins on all ten seeds; its
worst run (0.9527) beats FedProx's best (0.9495).

**There is no evidence FedProx is more stable.** Its standard deviation is 4.3× larger,
though Brown–Forsythe does not reach significance with n = 10.

**The catastrophic Word failure did not recur.** Word F1 = 1.0000 on all ten FedAvg
seeds. The released run's 0.8236 was a rare event — roughly one observation in twelve.
Ten seeds cannot estimate the frequency of something that rare, so the data supports
"it was observed", not "FedProx prevents it".

## 13. Decomposing the cost of federation

| Model | PDF | HTML | Word | Excel | Pooled |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9975 | 0.9369 | 1.0000 | 0.9995 | 0.9836 |
| Centralized MLP | 0.9791 | 0.8628 | 1.0000 | 0.9989 | 0.9601 |
| Local-only, Client 1 | 0.9724 | 0.8505 | n/a | n/a | 0.9108 |
| Local-only, Client 2 | n/a | 0.8520 | 1.0000 | n/a | 0.9256 |
| Local-only, Client 3 | 0.9746 | n/a | n/a | 0.9984 | 0.9866 |
| MFL FedProx | 0.9657 | 0.8257 | 0.9998 | 0.9928 | 0.9444 |

Local-only rows are means over ten seeds; "Pooled" there covers only the formats that
client holds, since its other encoders are untrained.

**Where the gap comes from.** On pooled F1, Random Forest → Centralized MLP is 0.0235
(model family) and Centralized MLP → MFL FedProx is 0.0157 (federation). So roughly 60%
of the gap is the network and 40% is federating.

At file level the split is sharper. Of the 691 files Random Forest gets right and
FedProx gets wrong, **440 are already lost by the centralized MLP** — before any
federation — and 83% of those (363) are HTML.

**HTML is mostly an architecture problem, not a federation problem.** A better encoder
would buy more than tuning µ.

**No client gains accuracy by joining.** Against ten-seed federated means, every client
scores at least as well alone on its own formats:

| | Local-only | MFL FedAvg | MFL FedProx |
|---|---:|---:|---:|
| Client 1 PDF | 0.9724 | 0.9731 (+0.0007) | 0.9606 (−0.0118) |
| Client 1 HTML | 0.8505 | 0.8494 (−0.0011) | 0.8326 (−0.0179) |
| Client 2 HTML | 0.8520 | 0.8494 (−0.0026) | 0.8326 (−0.0194) |
| Client 2 Word | 1.0000 | 1.0000 (0.0000) | 0.9998 (−0.0002) |
| Client 3 PDF | 0.9746 | 0.9731 (−0.0015) | 0.9606 (−0.0140) |
| Client 3 Excel | 0.9984 | 0.9986 (+0.0002) | 0.9931 (−0.0053) |

The federation's value here is **coverage, not accuracy**: Client 2 gains the ability to
score PDF and Excel at all, which it otherwise cannot do.

## 14. Sensitivity to µ and training length

16 runs: µ ∈ {0.001, 0.01, 0.1, 1.0} × {5, 10, 20, 30} rounds.

| Configuration | Pooled | HTML | Word | Excel |
|---|---:|---:|---:|---:|
| Released (µ=0.1, 5 rounds) | 0.9480 | 0.8400 | 0.9998 | 0.9925 |
| **Best (µ=0.001, 30 rounds)** | **0.9667** | **0.8787** | **1.0000** | **1.0000** |

- Smaller µ with more rounds improves HTML by 3.9 points **without** bringing back the
  Word or Excel failures — so that trade-off is a tuning matter, not a limit of the method.
- F1 rises with rounds at every µ: five rounds stops training before convergence.
- µ = 1.0 is clearly harmful (pooled 0.9016 at five rounds).
- µ = 0.001 and µ = 0.01 are within run-to-run noise of each other. Single run per cell,
  so small differences between adjacent µ values are not meaningful.

## 15. Extended analysis

```bash
python make_figures.py seeds        # F1 over ten seeds per federated model
python make_figures.py convergence  # test F1 after each communication round
python make_figures.py sensitivity  # sensitivity to µ and number of rounds
python make_figures.py shap         # global SHAP importance per format
python make_figures.py lime         # local explanations for two test files
python make_figures.py centralized  # centralized MLP baseline, ten seeds
python make_figures.py local        # local-only models, one per client
python make_figures.py tables       # pooled metrics and McNemar comparisons
```

| Command | Cost | Produces |
|---|---|---|
| `shap`, `lime` | ~1 min each | Read the released checkpoint; train nothing |
| `tables` | ~2 min | One MLP training plus bootstrap resampling |
| `centralized`, `local` | ~10–30 min | 10 and 30 local trainings |
| `convergence` | ~40 min | 2 × 30-round federated runs |
| `seeds` | ~1.5 h | 20 federated runs |
| `sensitivity` | ~2.5 h | 16 federated runs |

Every training command checkpoints after each run and **resumes where it left off**, so
an interrupted sweep costs only the run in flight. All of them back up the released
checkpoints before training and restore them afterwards.

| Command | Plot it produces |
|---|---|
| `seeds` | Pooled F1 distribution over ten seeds, and per-format mean ± sd |
| `convergence` | Test F1 after each of 30 rounds, pooled and per format |
| `sensitivity` | Pooled and HTML F1 across the µ × rounds grid |
| `shap` | Mean \|SHAP\| per feature per format, coloured by direction |
| `lime` | SHAP and LIME for the most confident malicious PDF and the worst benign-HTML false positive |
| `centralized`, `local`, `tables` | No plot — numeric output and JSON only |

**What the convergence analysis shows:** both models converge by round ~5 and gain little to round 30.
FedAvg sits above FedProx on PDF and HTML throughout — the gap appears in round 1 and
persists. Word reaches 1.0000 at round 1 for both models and never moves, which is the
clearest evidence that Word is trivially separable under its Top-10 features and
contributes almost no discriminative signal to the comparison.

## 16. Communication overhead

Measured from real Flower message payloads, not estimated from parameter counts.
Instrumentation is `CommunicationLedger` in `cic_trap4phish_mfl/server_app.py`, hooked
into `configure_train`, `configure_evaluate` and `aggregate_train`.

The one measured quantity is `ArrayRecord.count_bytes()` — the serialized record,
including per-tensor dtype and shape metadata.

```bash
python src/evaluation/communication_report.py
```

| Model | Rounds | Clients | Upload | Download | Total |
|---|---:|---:|---:|---:|---:|
| MFL FedAvg | 5 | 3 | 456,360 B | 912,720 B | 1,369,080 B |
| MFL FedProx | 5 | 3 | 456,360 B | 912,720 B | 1,369,080 B |

Per client per round: 30,424 B up + 60,848 B down = 91,272 B. Download is 2× upload
because the server broadcasts the global model for both the train and evaluate phases,
while only train replies carry arrays back.

**FedAvg and FedProx cost exactly the same.** The proximal term modifies the client's
local loss and adds nothing to any message.

The naive `num_params × 4` estimate is **27,268 B**, 12% below the measured 30,424 B,
because it omits serialization metadata. That is why the measurement exists.

> **Do not use `len(ArrayRecord.deflate())` as a transmitted size.** Despite the name,
> `deflate()` returns the record's index of array identifiers — a list of content hashes —
> not the compressed arrays:
> ```
> >>> ArrayRecord(model.state_dict()).deflate()[:40]
> b'ArrayRecord 8bd56599df0aa04bfc76262929e25df5...'
> ```
> An earlier version of this project reported its length as a "compressed wire size".
> That figure was meaningless and has been removed from the code and the stored CSVs.

## 17. SHAP

`fl-multimodal/final_inference/xai.py`. Background samples are drawn from the **training
split** of the Top feature tables, using the same scaler as training, so explanations are
in the model's own input space. Returns a base value plus per-feature contributions
ranked by absolute impact, each tagged `SUPPORTS_MALICIOUS` or `SUPPORTS_NORMAL`.

Globally, the model relies on the features one would expect: Word is driven by
`ole_object_type_count`, `macro_present`, `vba_keywords_count` and `dde_present`; Excel by
`entropy_of_text` and the macro family; PDF by `metadata_size` and `entropy_of_streams`.

## 18. LIME

Same module. Fits a local surrogate around the single sample
(`LimeTabularExplainer`, 1,000 perturbations) and returns weighted decision rules such as
`script_entropy <= 4.43`. LIME rules describe only the neighbourhood of the file being
scored.

Both explainers run automatically inside `final_detector.py`; no extra command is needed.

SHAP and LIME do not always agree. On the most confident malicious PDF in the test set: SHAP attributes almost all of the decision to `object_count`
while LIME's strongest signal is `metadata_size > 0.66` pushing toward benign.

## 19. Direct inference

```bash
cd fl-multimodal
python -m final_inference.final_detector /path/to/file.pdf
python -m final_inference.final_detector /path/to/file.html
python -m final_inference.final_detector /path/to/file.docx
python -m final_inference.final_detector /path/to/file.xlsx --json-output out.json
```

Pipeline: detect modality → extract that modality's features → load FedProx weights →
scale → predict → malicious probability, normal probability, confidence → risk level →
SHAP → LIME → plain-language briefing (local glossary, optional LLM).

Risk thresholds on malicious probability: `<0.20` LOW, `<0.50` MODERATE, `<0.80` HIGH,
`≥0.80` CRITICAL.

### Plain-language XAI layer

`fl-multimodal/final_inference/llm_explain.py` never changes the verdict. It only
narrates the SHAP/LIME already computed.

A **local glossary** always runs (no extra packages, no network). Pass `--llm` to
also send that structured briefing to Google Gemini:

```bash
export GEMINI_API_KEY=...                 # or GOOGLE_API_KEY
export XAI_LLM_MODEL=gemini-3.5-flash     # optional, this is the default
python -m final_inference.final_detector /path/to/file.pdf --llm
```

Requires `google-genai`. Without it, or without a key, the detector prints the
local glossary and says so in a `[NOTE]` line.

The prompt is constrained to the features it is given, must report SHAP/LIME
disagreement instead of picking a winner, and must not invent file contents.

## 20. Frontend

```bash
streamlit run app.py
```

Opens on `http://localhost:8501`. Upload one PDF / HTML / DOCX / XLSX file and the page
shows file name, detected modality, prediction, malicious probability, normal
probability, confidence, risk level, a SHAP/LIME briefing in ordinary language,
then SHAP and LIME charts and the extracted feature table. The sidebar can
enable a live LLM for that briefing when an API key is present; otherwise the
local feature glossary is used.

To generate test documents first:

```bash
python docs/make_test_files.py
```

Writes structurally valid PDF / HTML / DOCX / XLSX files to `docs/sample_files/`. These
are **synthetic and minimal** — they verify the plumbing, not detection quality, and
several are scored MALICIOUS because they fall outside the training distribution.

## 21. Installation

Python **3.11.x** required (`fl-multimodal/pyproject.toml` pins `>=3.11,<3.12`).

**Check your interpreter first.** If `python --version` is not 3.11.x, do not use
`python -m venv` — the install fails at `ray==2.55.1` with a message that looks like a
missing dependency but only means the interpreter is wrong.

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

Then verify:

```bash
python docs/smoke_test.py
```

All 14 checks must pass. If the dataset checks fail, your clone is missing `dataset/`.

If you run Flower from an unusual working directory, set the project root explicitly:

```bash
export CIC_TRAP4PHISH_ROOT=/path/to/Project      # Windows: $env:CIC_TRAP4PHISH_ROOT
```

`flwr run` stages the app into `~/.flwr/apps/`, so without this the code falls back to
searching for the directory containing `dataset/`.

## 22. Running everything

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

# 5. extended analysis (hours — see Section 15 for costs)
python make_figures.py all

# 6. verify everything
python docs/smoke_test.py
```

## 23. Viewing results

```
results/
├── random_forest/     model/*.joblib  predictions/  metrics.csv  confusion_matrix.{png,csv}
├── xgboost/           model/*.joblib  predictions/  metrics.csv  confusion_matrix.{png,csv}
├── mfl_fedavg/        *_global_model.pt  *_test_results.csv  predictions/  confusion_matrix.{png,csv}
├── mfl_fedprox/       *_global_model.pt  *_test_results.csv  predictions/  confusion_matrix.{png,csv}
├── centralized_mlp_predictions.csv      single-run centralized MLP predictions
├── comparison/
│   ├── model_comparison.csv             the four-model table
│   ├── model_comparison_per_modality.csv
│   ├── communication_overhead.csv
│   ├── {accuracy,precision,recall,f1,roc_auc}_comparison.png
│   ├── overall_comparison.png
│   ├── confusion_matrices.png
│   ├── per_modality_f1.png
│   └── communication_comparison.png
├── figures/                             extended analysis outputs
│   ├── figure7_seeds.{png,pdf,json}
│   ├── figure7_seeds_statistics.json    paired t, Wilcoxon, Brown–Forsythe
│   ├── figure8_convergence.{png,pdf}
│   ├── convergence_{fedavg,fedprox}.json
│   ├── figure9_sensitivity.{png,pdf,json}
│   ├── figure11_global_shap.{png,pdf,json}
│   ├── figure12_local_explanations.{png,pdf}
│   ├── table13_14.json                  pooled metrics + McNemar
│   ├── table17_centralized_mlp.json     ten seeds
│   └── table18_local_only.json          ten seeds per client
└── reruns/            second training run + variance analysis (see its README)
```

Graphs use matplotlib only — seaborn is deliberately not a dependency — with consistent
model ordering: Random Forest, XGBoost, MFL FedAvg, MFL FedProx.

## 24. Limitations

1. **FedProx is not more accurate than FedAvg** (Section 12), and there is no evidence it is more
   stable. Any claim to the contrary rests on a single run.
2. **Centralized baselines outperform both federated models** — Random Forest 0.9835 vs
   FedProx 0.9435.
3. **No client gains accuracy by joining the federation** (Section 13). The benefit is coverage
   of formats a client does not hold.
4. **Five rounds stops training early.** The sensitivity analysis shows F1 still rising at 30 rounds.
5. **Word is trivially separable** under its Top-10 features — `macro_present`,
   `dde_present`, `vba_keywords_count` are near-deterministic. All models reach ~1.0000,
   so Word contributes little to the comparison.
6. **The datasets are not paired at sample level**, so this is heterogeneous multimodal
   federated learning, not fusion of one document's four views.
7. **Deployment extractors are not the dataset authors' original pipeline.** They
   implement the same feature schema, but raw-file accuracy is not comparable to the
   CSV-based test metrics.
8. **Simulated federation.** Three Flower SuperNodes on one machine — no real network.
   Byte counts are real; wall-clock timings are not representative.
9. **The centralized MLP uses one Adam over all formats, interleaved per epoch.** The
   per-format optimizer convention refers to the client's per-round behaviour;
   centrally there are no rounds, so this is an interpretation, documented in
   `make_figures.py`.

---

## Repository layout

```
Project/
├── dataset/            CIC-Trap4Phish feature CSVs (runtime dependency, not just training)
├── src/
│   ├── baselines/      train_baselines.py  (single RF + XGBoost implementation)
│   ├── analysis/       optional exploratory scripts
│   └── evaluation/     compare_models.py, communication_report.py
├── fl-multimodal/      Flower MFL app + final inference (must stay one level below root)
│   ├── cic_trap4phish_mfl/    model, data, client, server (+ communication ledger)
│   └── final_inference/       detector, extractors, SHAP/LIME
├── results/            see Section 23
├── docs/               smoke_test.py, make_test_files.py
├── make_figures.py     extended analysis scripts (Section 15)
├── app.py              Streamlit frontend
├── requirements.txt
└── README.md
```

## Dataset licence and citation

CIC-Trap4Phish is distributed under CC BY-NC 4.0 — non-commercial academic use with
attribution. See `dataset/Readme.txt` for the full citation.
