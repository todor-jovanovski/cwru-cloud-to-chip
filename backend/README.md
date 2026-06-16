# Tier 1: FastAPI endpoint

Wraps the float32 baseline model behind HTTP: POST a raw 2048-sample vibration window, get back the
predicted class + confidence. The server applies the **exact training normalization**, so clients
send raw samples and can't diverge from the training preprocessing.

## Run

```bash
# from the repo root, venv active, after training the baseline (python -m ml.train)
uvicorn backend.app:app --reload
```

## Endpoints

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET  | `/healthz` | n/a | model path, window length, class list |
| POST | `/predict` | `{"samples": [<2048 floats>]}` | `{label, confidence, probabilities}` |

## Smoke test

```bash
curl -s localhost:8000/healthz
python backend/sample_request.py   # POSTs a real held-out test window, prints predicted vs true
```

`MODEL_PATH` env var overrides which `.keras` model is served (default the float32 baseline).
