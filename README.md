# StrokeAware Backend — FastAPI CT/MRI analysis + AI assistant API

The API that powers **StrokeAware**: it loads the trained EfficientNet-B0
ensembles from `notebooks/original_stroke.ipynb` once at startup and serves
health, model metadata, image analysis and the Groq-backed chat endpoint.

| Endpoint | Method | What it does |
|----------|--------|--------------|
| `/api/health` | GET | readiness, device, loaded weights, `chat_enabled` |
| `/api/models` | GET | per-modality arch, input size, threshold, seeds, test metrics |
| `/api/predict` | POST | CT/MRI image analysis (optional Grad-CAM overlay) |
| `/api/chat` | POST | Groq-powered stroke assistant (server-held API key) |
| `/docs` | GET | interactive Swagger UI |

> ⚠️ Research prototype — **not a medical device**, not a diagnosis.

This service is one half of the platform; see
[`../frontend/README.md`](../frontend/README.md) for the web UI and
[`../README.md`](../README.md) for the project-wide overview.

---

## Requirements

| Component | Version |
|-----------|---------|
| Python | 3.10 – 3.12 (3.12 recommended) |
| Disk | ~1 GB (CPU PyTorch wheels) + ~100 MB weights |
| OS | Linux, macOS or Windows — no Docker/Conda required |

GPU is optional: the default install uses CPU wheels from the PyTorch CPU
index (small, works everywhere) and `DEVICE=auto` switches to CUDA only when a
compatible build is installed.

---

## Quick start

### Linux / macOS

```bash
cd backend
./setup_linux.sh    # creates ./venv, installs requirements.txt, copies .env.example -> .env
./run_linux.sh      # starts uvicorn on http://localhost:8000
```

### Windows

```bat
cd backend
setup_windows.bat   :: creates .\venv, installs requirements, copies .env.example -> .env
run_windows.bat     :: starts uvicorn on http://localhost:8000
```

### Manual (any OS)

```bash
cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`setup_*` creates `.env` from `.env.example` automatically, so on a fresh
checkout you can just run the setup script and start.

---

## Verify it works

```bash
curl http://localhost:8000/api/health
```

Healthy response:

```json
{
  "status": "ok",
  "app": "stroke-prediction",
  "device": "cpu",
  "cuda_available": false,
  "ready": true,
  "modalities": ["CT", "MRI"],
  "gradcam_enabled": true,
  "weights": {
    "present": { "CT": "efficientnet_b0_CT.h5", "MRI": "efficientnet_b0_MRI.h5" },
    "missing": {},
    "complete": true
  },
  "chat_enabled": true
}
```

Check these three flags:

| Field | Good value | Meaning |
|-------|-----------|---------|
| `ready` | `true` | models loaded, predictions accepted |
| `weights.complete` | `true` | both `.h5` ensembles found |
| `chat_enabled` | `true` | `GROQ_API_KEY` set, `/api/chat` live |

Also useful:

- **http://localhost:8000/docs** — Swagger UI; try `/api/predict` with an image
  (a sample lives at `../frontend/public/sample/ct-sample.png`).
- `curl http://localhost:8000/api/models` — thresholds and test metrics per
  modality.

---

## Configuration

All settings come from environment variables; the app reads
`backend/.env` on startup (`load_dotenv`, existing shell environment wins).
Copy the template once, then edit:

```bash
cp .env.example .env
```

| Variable | Default | Purpose / when to change |
|----------|---------|--------------------------|
| `HOST` | `0.0.0.0` | bind address (keep `0.0.0.0` for containers/servers) |
| `PORT` | `8000` | change if the port is already in use |
| `LOG_LEVEL` | `info` | `debug` when investigating issues |
| `WEIGHTS_DIR` | `backend/weights` | cache where `.h5` files live |
| `WEIGHTS_SOURCE_DIR` | — | folder that already holds the `.h5` files (copied into the cache once) |
| `WEIGHTS_BASE_URL` | — | base URL to download missing `.h5` files once |
| `MODEL_ARCH` | `efficientnet_b0` | must match the weight file names |
| `FAIL_ON_MISSING_WEIGHTS` | `false` | `true` = refuse to start if weights are missing |
| `DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` |
| `GRADCAM_ENABLED` | `true` | **set `false` on ~512 MB hosts** (see Render below) |
| `MAX_UPLOAD_MB` | `20` | upload size limit |
| `MAX_PIXELS` | `40000000` | max width × height of an uploaded image |
| `CORS_ORIGINS` | `http://localhost:3000,...` | allowed frontend origins (comma separated) |
| `GROQ_API_KEY` | — | enables `/api/chat` — get one at <https://console.groq.com/keys> |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | see <https://console.groq.com/docs/models> |
| `GROQ_BASE_URL` | `https://api.groq.com` | only for proxies/testing; an `/openai/v1` suffix is accepted |
| `GROQ_TIMEOUT` | `45` | request timeout (seconds) |
| `GROQ_MAX_RETRIES` | `2` | SDK retry count |

`run_linux.sh` / `run_windows.bat` honour `HOST`, `PORT` and `LOG_LEVEL` from
the shell environment first and fall back to `.env`.

### Enabling the AI assistant (Groq)

1. Create an API key in the [Groq Console](https://console.groq.com/keys).
2. Add it to `backend/.env` and restart:

   ```env
   GROQ_API_KEY=gsk_your_key_here
   GROQ_MODEL=openai/gpt-oss-120b
   ```

3. Confirm `"chat_enabled": true` in `GET /api/health`.

Without a key everything else still works: `/api/chat` returns `503` and the
frontend shows a clear "assistant not configured" notice.
**The key is only ever read server-side — it is never sent to the browser.**

---

## Model weights

The notebook stores two files, each containing three seeds:

```
backend/weights/efficientnet_b0_CT.h5
backend/weights/efficientnet_b0_MRI.h5
```

Resolution order on startup:

1. already in `WEIGHTS_DIR` → reused (no network access);
2. found in `WEIGHTS_SOURCE_DIR` or the bundled `Stroke_Web_Weights*/` folder →
   copied into the cache once;
3. `WEIGHTS_BASE_URL` set → downloaded once, validated as HDF5, then cached;
4. otherwise reported as missing — the server **still starts** (degraded mode)
   and `/api/predict` returns a clear `503` per missing modality.

To ship the weights bundled with the notebook (run from `backend/`):

```bash
cp ../Stroke_Web_Weights-*/Stroke_Web_Weights/*.h5 weights/
```

---

## API reference

### `POST /api/predict`

`multipart/form-data` fields: `file` (image), `modality` (`CT` | `MRI`),
`include_gradcam` (default `true`; ignored when `GRADCAM_ENABLED=false`).

```bash
curl -X POST http://localhost:8000/api/predict \
  -F "file=@../frontend/public/sample/ct-sample.png" \
  -F "modality=CT" \
  -F "include_gradcam=true"
```

Response (abridged — the browser only shows the plain-language fields):

```json
{
  "modality": "CT",
  "label": "Stroke",
  "label_id": 1,
  "p_stroke": 0.971,
  "threshold": 0.76,
  "confidence": 0.971,
  "per_seed_p_stroke": [0.958, 0.961, 0.994],
  "device": "cpu",
  "inference_ms": 269.0,
  "images": { "preprocessed": "<base64 PNG>", "gradcam": "<base64 PNG>", "cam_class": "Stroke" }
}
```

### `POST /api/chat`

JSON body: `messages` (`[{role, content}, …]`, last must be `user`), optional
`context` (`{modality, headline, confidence}`) to inject an image-analysis
result.

```bash
curl -X POST http://localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What are the warning signs of a stroke?"}]}'
```

Response: `{"reply": "…", "model": "openai/gpt-oss-120b"}`.

### Errors

All errors are JSON: `{"detail": "..."}`.

| Code | Cause |
|------|-------|
| `400` | empty/unreadable/corrupt image, or messages not ending with `user` |
| `413` | file > `MAX_UPLOAD_MB` or image > `MAX_PIXELS` |
| `415` | unsupported content type / image mode |
| `422` | invalid modality or malformed request body |
| `429` | Groq rate limited |
| `500` | unexpected prediction failure |
| `502` | Groq upstream error |
| `503` | weights not loaded, or `GROQ_API_KEY` not configured |
| `504` | assistant timeout (`GROQ_TIMEOUT`) |

---

## Deploying on Render (free tier)

Render's free web services have ~512 MB of RAM. Grad-CAM runs a backward pass
through the network on top of the 3-seed inference, which is enough to
exhaust that budget and crash-loop the service.

Set these on the backend service:

| Variable | Value |
|----------|-------|
| `GRADCAM_ENABLED` | `false` |
| `CORS_ORIGINS` | your deployed frontend URL |
| `GROQ_API_KEY` | key for `/api/chat` (optional) |

With Grad-CAM off, `/api/predict` still returns the result and confidence —
only the overlay images are `null`, and the frontend hides its
**Highlight overlay** tab automatically (it reads `gradcam_enabled` from
`/api/health`).

Start command example: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
(`$PORT` is provided by Render).

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ERROR: venv not found` | run `./setup_linux.sh` / `setup_windows.bat` first |
| Port already in use | `PORT=8001 ./run_linux.sh`, or `run_windows.bat` after `set PORT=8001` |
| `503` on `/api/predict`, `weights.missing` | put both `.h5` files in `backend/weights/` (see Model weights), restart |
| `503` on `/api/chat` / "assistant not configured" | set `GROQ_API_KEY` in `.env`, restart, recheck `/api/health` |
| Chat `502` "model was not found" | fix `GROQ_MODEL` — list: <https://console.groq.com/docs/models> |
| Frontend says "Cannot reach the server" | start this backend, then check `CORS_ORIGINS` includes `http://localhost:3000` |
| Slow predictions | expected on CPU; install CUDA torch (<https://pytorch.org/get-started/locally/>) and set `DEVICE=cuda` |
| Windows uses the wrong Python | run `set PYTHON=python` before `setup_windows.bat` (default is `py -3`) |

---

## Project structure

```
backend/
├── app/
│   ├── main.py                 # app factory, CORS, lifespan (loads models once)
│   ├── api/
│   │   ├── routes/             # health, models, predict, chat
│   │   └── schemas.py          # request/response models
│   ├── core/config.py          # env settings + .env loading
│   ├── models/
│   │   ├── stroke_inference.py # verbatim from the notebook
│   │   └── registry.py         # loads both 3-seed ensembles at startup
│   ├── services/
│   │   ├── prediction_service.py  # predict + Grad-CAM encoding
│   │   └── chat_service.py        # Groq client + safety system prompt
│   └── utils/                   # weight resolution/caching, image validation
├── weights/                     # cached .h5 files (created automatically)
├── requirements.txt             # fastapi, uvicorn, torch (CPU index), groq, ...
├── .env                         # your secrets — never commit this file
├── .env.example                 # documented template
├── setup_linux.sh / setup_windows.bat
└── run_linux.sh / run_windows.bat
```
