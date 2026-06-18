# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

UI Section Matcher (MVP): given a UI **screenshot** + a **website URL**, find the section on that live site that visually matches the screenshot and return its screenshot + XPath. It is a 5-phase async pipeline wrapped by a FastAPI server and a static dashboard.

## Running

This is a Python package named `ui_matcher`, and the repo root *is* the package directory. **All commands must be run from the parent directory** (`cd ..` from here) so that `ui_matcher.*` imports resolve.

```bash
pip install -r requirements.txt
playwright install chromium          # required — Phase 2 & 4 launch Chromium

# API + dashboard (run from the directory ABOVE this one)
python -m uvicorn ui_matcher.api.server:app --host 0.0.0.0 --port 8000
# → http://localhost:8000

# CLI single run
python -m ui_matcher.pipeline screenshot.png https://example.com
```

There is no test suite, linter, or build step configured. Don't assume `pytest`/`ruff`/etc. exist.

## Architecture

The pipeline is a strict linear handoff of dataclasses, one per phase. `pipeline.py:run()` is the orchestrator; each phase lives in `core/phaseN_*.py` and owns the dataclass it produces:

| Phase | File | Produces | Role |
|-------|------|----------|------|
| 1 | `phase1_analyze.py` | `SearchSignature` | PaddleOCR on the query image → keywords + `LayoutFeatures`. Forces CPU (`device="cpu"`). |
| 2 | `phase2_crawl.py` | `list[SectionMeta]` | Playwright crawls the URL. Extracts candidates at **4 DOM depths** (landmarks → sections → named blocks → deep divs) in one `_EXTRACT_JS` round-trip. |
| 3 | `phase3_rank.py` | `list[RankedSection]` | Cheap text/layout filter: blend of IDF keyword overlap + area + density. Narrows ~50–200 sections to `top_n` (default 10). Auto-shifts weight from text→area when the query has few keywords (sparse/hero UIs). |
| 4 | `phase4_screenshot.py` | mutates `RankedSection.screenshot_path` | Playwright screenshots **only the top-N candidates** (the cost-saving step). Resolves each XPath, walks UP to a taller ancestor if the element is shorter than `min_height`. |
| 5 | `phase5_match.py` | `MatchResult` | OpenCLIP ViT-B/32 cosine similarity. `final = 0.3*text + 0.7*visual`. Uses CUDA if available, else CPU; falls back to the text-score winner if CLIP is unavailable. |

Key design point: text ranking (Phase 3) is a coarse, cheap filter so that the expensive operations (browser screenshots in 4, CLIP embeddings in 5) run on ~10 candidates instead of all sections.

### Data flow contracts
`RankedSection` is the object that travels through Phases 3→5: Phase 3 fills the text/area/density scores, Phase 4 sets `screenshot_path`, Phase 5 reads both and fills `visual_score`/`final_score`. When changing fields, update all three phases.

### API server (`api/server.py`)
- In-memory `JOBS` dict (no DB) — jobs do not survive a restart.
- `POST /match` saves the upload and kicks off `_run_pipeline` via `asyncio.create_task` (fire-and-forget), returning an 8-char `job_id` immediately. Poll `GET /status/{id}`, fetch `GET /result/{id}`, images via `GET /screenshot/{id}/best` and `/screenshot/{id}/candidate/{n}`.
- Output dirs differ by entry point: CLI writes to `./output/`, the API writes per-job to `./jobs/{job_id}/` (with a `candidates/` subdir).
- `static/index.html` is served at `/`; the path is resolved relative to `api/`, with a fallback one level up.

## Gotchas

- **`page.evaluate(expr, arg)` takes only ONE arg.** To pass multiple values, send a single dict and destructure in JS (`({xpath, minHeight}) => ...`), as done in `phase4_screenshot.py`. Passing extra positional args raises `Page.evaluate() takes from 2 to 3 positional arguments but 4 were given`.
- A stray directory literally named `{core,api,static}` exists at the repo root (a brace-expansion that didn't fire). It is not used — ignore or delete it; the real code is in `core/`, `api/`, `static/`.
- Heavy ML deps (paddleocr, torch, open-clip) are imported lazily inside the phase functions, not at module top — keep it that way so the package imports fast and degrades gracefully.

## Explicitly out of scope (v1)
Component cloning, DOM reconstruction, UI generation, a vector DB (plain Python scoring is intentional), and authentication.
