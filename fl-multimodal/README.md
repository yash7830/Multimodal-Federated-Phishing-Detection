# Multimodal Federated Learning (Flower)

This folder is the Flower application for **MFL FedAvg** and **MFL FedProx**.

## Package

- `cic_trap4phish_mfl/` — training: modality encoders, heterogeneous clients, modality-aware aggregation
- `final_inference/` — direct PDF / HTML / DOCX / XLSX detection with SHAP and LIME
- `evaluate_mfl_fedavg.py` / `evaluate_mfl_fedprox.py` — global test evaluation

## Run training

From this directory, with the project virtual environment activated:

```bash
flwr run . --run-config "algorithm='fedavg'"
flwr run . --run-config "algorithm='fedprox' proximal-mu=0.1"
```

Global models are written to:

- `../results/mfl_fedavg/mfl_fedavg_global_model.pt`
- `../results/mfl_fedprox/mfl_fedprox_global_model.pt`

## Evaluate

```bash
python evaluate_mfl_fedavg.py
python evaluate_mfl_fedprox.py
```

## Direct-file inference

```bash
python -m final_inference.final_detector path/to/file.pdf
python -m final_inference.final_detector path/to/file.html --json-output out.json
```

See the repository root `README.md` for the full research workflow.
