# SolarSaaf AI – Intelligent Solar Panel Inspection & Maintenance Agent

A web app for Pakistan's dusty solar market. Upload a photo of a solar panel → computer vision finds visible problems
(dust, bird droppings, stains, cracks, broken areas, unclassified abnormalities) → an AI agent explains them in **English and Roman Urdu**,
prioritises urgent damage, recommends next steps, and you download a **PDF report**. Everything is saved in a history dashboard.

> **Honest status (read this before demoing).**
> * The app has been tested (26 automated tests + a real-browser run, see [Testing](#testing)), but **only on synthetic demo images and a handful of manual checks** – not on a labelled set of real field photos. Do **not** claim real-world accuracy or "production-ready".
> * Out of the box the detector is an **OpenCV baseline** (classical computer vision with explicit formulas), *not* a trained neural network. No suitable pretrained solar-defect model was available, so the repo ships a complete **YOLO training pipeline** instead; when you train weights, the app switches to YOLO automatically.
> * The YOLO code path was written but **could not be run end-to-end in the build environment** (no PyTorch there). Its class-mapping logic is unit-tested; training/inference need a first run on your laptop.
> * The Anthropic-API agent path was not exercised against the live API (no key in the build environment). The tool-calling loop was tested against a fake OpenAI-compatible server, and the offline agent is fully tested.
> * A photo cannot measure power output or electrical faults; the app says so everywhere and never reports watts/efficiency. No local prices are invented; the PKR planner only multiplies numbers *you* type. Not a certified inspection.

## Features
| | |
|---|---|
| Upload & preview | JPG/JPEG/PNG, drag & drop, size/type/corruption validation, EXIF-rotation aware |
| Quality gate | Rejects too small / blurry / dark / over-exposed images with bilingual "retake" messages; warns on glare; says "no panel found" instead of inventing defects |
| Computer vision | Panel localisation, preprocessing, bounding boxes, confidence scores; OpenCV baseline **or** YOLO (Ultralytics) |
| Certainty bands | `confirmed` (≥0.65), `uncertain` (0.35–0.65 → "verify manually"), discarded below 0.35 – configurable |
| Severity | Transparent rule table (below) shown per finding and in the PDF |
| AI agent | LLM with **tool calling** (Anthropic API *or* any OpenAI-compatible server e.g. free local Ollama) + deterministic **offline fallback** (no key needed) |
| Languages | UI and agent in English / Roman Urdu / both |
| Dashboard | Totals, detected issues, high-priority, needs-verification, severity & issue-type charts, recent inspections, recommendations |
| Extras | Before/after slider comparison, history (search/filter/rename/delete), PDF reports, AI chat (per inspection or general), 8 demo images, PKR cleaning-cost planner |

### Severity rules
| Level | Rule |
|---|---|
| **High** | Crack or broken area *confirmed* (conf ≥ 0.65) → visible damage, professional inspection advised |
| **Medium** | Dust ≥ 40 % of panel · ≥ 3 droppings or ≥ 1.5 % area · stain ≥ 5 % · *possible* (uncertain) crack/break · unclassified abnormality |
| **Low** | Minor dust, a few droppings, small stains, any uncertain soiling |
Overall severity = worst finding. See `backend/app/vision/severity.py`.

## Project structure
```
solarsaaf/
├── run.py                     # start the app
├── backend/app/
│   ├── main.py                # FastAPI routes
│   ├── config.py db.py reports.py
│   ├── vision/                # quality.py heuristic.py yolo_engine.py severity.py pipeline.py
│   └── agent/                 # llm.py (tool-calling) offline.py tools.py knowledge.py
├── frontend/                  # index.html + static/app.css, app.js (no build step)
├── samples/                   # 8 SYNTHETIC demo images (+ generator & ground-truth boxes)
├── training/                  # prepare_dataset.py train.py make_synthetic_dataset.py synthetic.py
├── models/                    # put solar_defects.pt here (created by training)
├── tests/                     # pytest suite
├── requirements.txt  requirements-yolo.txt  .env.example
```

## Setup & run (Windows / macOS / Linux)
Requires **Python 3.10+**.

```bash
cd solarsaaf
python -m venv .venv
```
Activate it – Windows: `.venv\Scripts\activate` · macOS/Linux: `source .venv/bin/activate`
```bash
pip install -r requirements.txt
python run.py
```
Open **http://localhost:8000**. That's it: the demo works fully offline (baseline detector + offline agent).
Click a demo image under *New inspection*, or upload your own photo.

### Optional: configure the AI agent
Copy `.env.example` to `.env` and set **one** of:
* **Anthropic API:** `ANTHROPIC_API_KEY=...` (model via `SOLARSAAF_ANTHROPIC_MODEL`).
* **Free local LLM (no key):** install [Ollama](https://ollama.com), `ollama pull llama3.1`, then set
  `SOLARSAAF_OPENAI_BASE_URL=http://localhost:11434/v1` and `SOLARSAAF_OPENAI_MODEL=llama3.1`.

The sidebar shows whether the agent is "Live LLM" or "Offline rule-based". If the LLM call fails, the app falls back to the offline agent and tells the user. The agent can only call four tools (`get_inspection_results`, `get_maintenance_guidance`, `estimate_cleaning_budget`, `get_history_summary`), its system prompt forbids inventing defects/prices/performance numbers, and uncertain findings are reported as "possible".

## Dataset preparation (to train a real YOLO model)
1. Obtain labelled solar-panel images with bounding boxes. Search **Roboflow Universe** and **Kaggle** for terms such as *solar panel dust*, *solar panel bird drop*, *solar panel crack / defect*, and export in **YOLOv8 format**. **Check each dataset's licence** and note its name/size for your report. Aim for ≥ 100 labelled instances per class; ideally include Pakistani/South-Asian rooftop photos (dust, droppings) – photograph and label some yourself with a free tool such as [Label Studio](https://labelstud.io) or CVAT.
2. Put each downloaded dataset in its own folder (each has `data.yaml`, `images/`, `labels/`) and run:
```bash
python training/prepare_dataset.py --src raw/dataset_a raw/dataset_b --out datasets/solar --val 0.15 --test 0.05
```
It remaps whatever class names the datasets use onto SolarSaaf's classes (`dust, bird_droppings, stain, crack, broken_area, other_anomaly`), drops "clean/normal" labels, splits train/val/test, writes `data.yaml`, and prints instances per class.

*Pipeline smoke test (no real data):* `python training/make_synthetic_dataset.py --out datasets/synthetic --n 160` creates a synthetic YOLO dataset. A model trained on it only proves the pipeline runs; never present it as a real model.

## Model training
```bash
pip install -r requirements-yolo.txt        # installs PyTorch + Ultralytics (large download)
python training/train.py --data datasets/solar/data.yaml --epochs 60 --model yolov8n.pt          # add --device 0 for a GPU
```
`train.py` fine-tunes YOLO, prints validation mAP, and copies the best weights to `models/solar_defects.pt`. Restart `python run.py`: the sidebar now shows **Trained YOLO model** and reports/boxes come from it (force a choice with `SOLARSAAF_ENGINE=yolo|heuristic`). Quote the validation mAP *with the dataset used* when presenting.

## How the baseline detector works (and its limits)
Panel localisation (colour/darkness mask → convex hull) → inside the panel: **dust** = pixels that lost colour saturation relative to the cleanest glass; **bird droppings** = compact bright blobs with strong edge contrast; **stains** = brown/yellow discolouration; **cracks / broken areas** = thin high-contrast ridge lines after removing the regular cell-grid lines (Hough-orientation filtering), with branch-point counting for shattered glass; **abnormality** = unexplained large brightness deviation (always "uncertain"). Confidence is computed from measured contrast/coverage/length (formulas in `vision/heuristic.py`) and capped at 0.88.
Known weaknesses: sky reflections/glare can mimic dust or droppings; hairline cracks on busy backgrounds are often only "uncertain"; unusual panel colours (white back-sheet, heavy shade) may break panel localisation; it has not been validated on real field data.

## Testing
```bash
python -m pytest -q tests
```
26 tests cover: each defect type on the demo images (and zero findings on the clean panel), box/ground-truth agreement, rejection of blurry/tiny/dark/corrupt/non-panel images, PNG+JPG upload, the agent never mentioning defects that were not detected, "no invented prices / cannot measure output" guarantees, Roman Urdu routing, the full API workflow (analyse → chat → PDF → history → compare → delete), and the YOLO class mapping. A Playwright browser run additionally exercised upload, demo images, language switch, PDF download, history, dashboard, compare slider, chat, planner and a mobile viewport with no console errors.

## Configuration reference
See `.env.example` (engine, thresholds, LLM provider/model, upload limit, host/port). Data (SQLite DB, uploads, annotated images, PDFs) lives in `data/`.

## Demo script for a university presentation
1. Dashboard (empty) → *New inspection* → click **mixed issues** demo → show original vs annotated, confidence bars, "confirmed" vs "uncertain", the *Why this severity* rules.
2. Toggle **Roman Urdu**, read the agent summary, click **Download PDF**.
3. Upload a blurry photo → show the "retake" message. Show the **What this photo cannot tell us** panel.
4. Analyse *dusty* then *clean* → **Before / After** slider.
5. Ask the assistant "Kya mujhe technician bulana chahiye?" and "Can you measure my power output?".
6. Be upfront: baseline detector, synthetic demo images, and the YOLO training pipeline as the path to real accuracy.

## Deploy as a public website
The repo includes a `Dockerfile` and `render.yaml`. Free option (Render):
1. Push this folder to a GitHub repository.
2. On [render.com](https://render.com): **New → Blueprint** → select the repo → **Apply**. (Or **New → Web Service** → Runtime *Docker*.)
3. After the build (~5 min) you get a public `https://…onrender.com` URL.

Notes: free hosts sleep when idle (first load can take ~1 minute) and have **temporary disk**: the history/uploads reset on restart. For permanent history use a paid plan with a persistent disk mounted at `data/` (or set `SOLARSAAF_DATA_DIR`). There is no login, so anyone with the URL can upload and view inspections; add authentication before sharing it beyond a demo. Add `ANTHROPIC_API_KEY` in the host's environment settings only if you want the live LLM (it incurs API costs for every visitor). Hugging Face Spaces (Docker) also works; set `PORT=7860`.
