# How to Reproduce a MarketingOS Campaign — Local-Model Edition

A short guide to running the pipeline yourself and finding every output it
produces. In this edition, **all text is generated locally** (Ollama + Llama 3)
and only the **post images** use a hosted API. Written for someone running the
project for the first time.

---

## What you need

- **Python 3.12+** with the project's virtual environment (`.venv` at the repo
  root).
- **Node.js 18+** (only if you want the web UI; the API works without it).
- **[Ollama](https://ollama.com)** installed and running — this is the local
  text model. No API key.
- **A [Together AI](https://api.together.xyz) API key** — *only* for hosted image
  generation (`ideogram` / `flux_schnell`). Not needed if you use the local
  `sd_cpp` or `placeholder` image provider.

---

## Step 1 — Install the local model

Install Ollama, then pull the default text model once:

```powershell
ollama pull llama3
```

Ollama serves on `http://localhost:11434` by default. It must be running while
you generate a campaign (the installer usually keeps it running in the
background). Override the URL with `OLLAMA_BASE_URL` in `.env` if it listens
elsewhere.

> **Why Llama 3?** It reliably produces the strict JSON the planner and
> strategist require. A smaller model (e.g. `phi3:mini`) is faster but less
> reliable — set it as `default_llm` only if you accept more retries.

---

## Step 2 — Configure providers

Open **`marketingos/config/models.yaml`**. Text is already local:

```yaml
llm_provider: ollama
default_llm: llama3:latest
```

Then pick an **image provider**:

| Set `image_provider:` | Needs | Cost/image |
|---|---|---|
| `ideogram` *(default)* | `TOGETHER_API_KEY` | ~₹5.22 ($0.06) |
| `flux_schnell` | `TOGETHER_API_KEY` | ~₹0.26 ($0.003) |
| `sd_cpp` | local stable-diffusion.cpp (see client docs) | ₹0 |
| `placeholder` | nothing | ₹0 |

For a hosted provider, put the key in **`marketingos/.env`** (copy from
`.env.example`):

```
TOGETHER_API_KEY=your-key-here
```

The backend loads `.env` automatically on startup — you do **not** need to
export anything. For a completely free, key-less run, set `image_provider:
placeholder`.

> **Note:** `--reload` (below) watches `.py` files only. If you edit a `.yaml`
> config or `.env`, **restart** uvicorn (Ctrl+C, then relaunch) to pick it up.

---

## Step 3 — Start the backend

From the `marketingos/` folder (start it here so runs land in
`marketingos/data/runs/`):

```powershell
cd C:\Users\Admin\MarketingOS\marketingos
..\.venv\Scripts\python.exe -m uvicorn marketingos.api.main:app --reload --port 8000
```

You should see `Application startup complete`. The API is now at
<http://localhost:8000> (health check: <http://localhost:8000/health>).

---

## Step 4 — Start a campaign

**Option A — Web UI (recommended):**

```powershell
cd C:\Users\Admin\MarketingOS\frontend
npm install   # first time only
npm run dev
```

Open <http://localhost:5173>, enter a website URL (e.g. `https://www.nike.in/`),
set the **budget in ₹** (default 100 — enough for five Ideogram images ≈ ₹26),
and submit. The progress screen animates the ten stages; when it finishes it
shows the results dashboard with the plan and generated images.

**Option B — API directly:**

```powershell
curl -X POST http://localhost:8000/runs `
  -H "Content-Type: application/json" `
  -d '{"website_url": "https://www.nike.in/", "budget_usd": "100"}'
```

The response includes a `run_id`. Poll status with:

```powershell
curl http://localhost:8000/runs/<run_id>
```

> A full run takes roughly **15–20 minutes** — most of it is local CPU inference
> for the text stages. Keep the machine awake.

---

## Step 5 — Where each output is stored

Everything for a run lives under **`marketingos/data/runs/<run-id>/`**:

| Output | Location |
|--------|----------|
| Run status, budget, timeline | `run.json` |
| **Per-stage results + quality scores** (the main content) | `eval/<AgentName>_eval.json` |
| Content strategy | `eval/StrategistAgent_eval.json` |
| Seven-day plan (5 posts + 2 videos) | `eval/PlannerAgent_eval.json` |
| Captions | `eval/CopywriterAgent_eval.json` |
| Image prompts / video shot plans | `eval/DesignerAgent_eval.json`, `eval/VideoDirectorAgent_eval.json` |
| Quality report | `05_qa/qa_report.json` |
| **Spend log** | `06_cost/cost_ledger.json` |
| Final images & videos | `package/…/assets/images/`, `package/…/assets/videos/` |
| Final packaged zip | `package/…/package/campaign.zip` |

Each `eval/*.json` file has three useful parts: **`score`** (0–100), a
**`validation`** block (did it pass structural checks), and **`artifacts`** (the
actual generated content).

---

## Troubleshooting

| Symptom | Cause & fix |
|---------|-------------|
| **`Could not reach Ollama`** | Ollama isn't running. Start it (the app, or `ollama serve`), and confirm `ollama list` shows your model. |
| **`model 'llama3' not found`** | Pull it: `ollama pull llama3`. |
| **Run fails with `InsufficientBudgetError`** | The run budget is below the image cost. Raise the budget (Ideogram needs ≈ ₹26 for five images; the default is ₹100), or switch to a free image provider. |
| **`429` / rate limit from the image API** | The image client retries with backoff automatically; a very tight tier may still be slow. Consider `flux_schnell` (cheaper) or a dedicated endpoint. |
| **`model_not_available` (Together)** | The model id isn't serverless on your account. Set `default_image_model` to a serverless one (e.g. `black-forest-labs/FLUX.1-schnell`). |
| **`.env` changes ignored** | Restart uvicorn — `--reload` doesn't watch `.env` or `.yaml`. |
| **Empty `package` / no images** | The run didn't reach packaging (check `run.json` `status`/`error`), or image generation failed — see the backend logs. |

---

## A note on cost

Text is **always ₹0** — it runs on the local model, which has no billing model.
The only spend is hosted image generation: **Ideogram 4.0 ≈ ₹26 for a five-image
run**, or **FLUX schnell ≈ ₹1.30**. Use `image_provider: sd_cpp` or `placeholder`
for a **₹0** run. Every charge is tracked in `cost_ledger.json`, and the cost
guard stops a run before it exceeds the budget set per-run (default ₹100).
