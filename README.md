# RetailNova Demo — AI Recommendation Engine

BARBM221 Final Exam prototype. Live demo at **nova.eliakarl.com**.

## What this is

A product recommendation engine built on the H&M Kaggle dataset, deployed on Cloudflare. Used for a 5-minute in-class live demo where classmates swipe through products on their phones and receive personalised picks in real time.

## Architecture

```
M1 Mac (factory)                    Cloudflare (distribution)
────────────────                    ──────────────────────────
train/embed.py                      Pages  → nova.eliakarl.com
  └─ sentence-transformers          Worker → /api/recommend
  └─ cosine similarity              D1     → items + similarities + submissions
  └─ top-20 neighbours/item
  └─ writes → retailnova.db
  └─ export → D1 via wrangler
```

No ML runs at runtime. The Worker does key-value lookups only.

## Directories

| Path | Purpose |
|------|---------|
| `train/` | Local training scripts (Python) |
| `data/` | Kaggle dataset — **gitignored**, large |
| `worker/` | Cloudflare Worker source |
| `pages/` | Cloudflare Pages frontend |

## Setup

```bash
# Python deps (training only)
cd train && pip install -r requirements.txt

# Cloudflare (deployment)
npm install -g wrangler
```

## Demo flow

1. Customer opens `nova.eliakarl.com` on their phone
2. Tinder-swipe through ~5 products (right = like, left = skip)
3. App returns 3 personalised picks based on averaged embeddings
4. Dashboard (projected up front) shows live submissions + trending picks
