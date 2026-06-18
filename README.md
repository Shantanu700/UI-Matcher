# UI Section Matcher — MVP

Input a screenshot + URL → get back the matching website section screenshot + XPath.

## Quick Start

```bash
pip install -r requirements.txt
playwright install chromium

# Start API + UI
python -m uvicorn ui_matcher.api.server:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000
```

Or run from CLI:
```bash
python -m ui_matcher.pipeline screenshot.png https://example.com
```

## Architecture

```
screenshot.png + URL
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Phase 1 — OCR + Analysis          [phase1_analyze] │
│  PaddleOCR → tokens → keywords → layout features    │
│  Output: SearchSignature{keywords, layout, tokens}  │
└────────────────────────┬────────────────────────────┘
                         │
       ┌─────────────────┤
       │                 │
       ▼                 ▼
┌──────────────┐  ┌───────────────────────────────────┐
│  Website URL │  │  Phase 2 — Crawl     [phase2_crawl]│
│              │→ │  Playwright → section querySelectorAll
│              │  │  → text + xpath + bbox per section │
└──────────────┘  └────────────────┬──────────────────┘
                                   │
                         ▼
┌─────────────────────────────────────────────────────┐
│  Phase 3 — Text Ranking             [phase3_rank]   │
│  IDF-weighted keyword overlap                       │
│  50–200 sections → top 10 candidates               │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│  Phase 4 — Candidate Screenshots [phase4_screenshot]│
│  Playwright locator.screenshot() × top 10 only      │
│  (90–99% screenshot reduction vs brute force)       │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│  Phase 5 — CLIP Matching            [phase5_match]  │
│  OpenCLIP ViT-B/32 cosine similarity                │
│  final = 0.3*text + 0.7*visual                      │
└────────────────────────┬────────────────────────────┘
                         │
                         ▼
          MatchResult {
            section_id, xpath,
            text_score, visual_score, final_score,
            screenshot_path
          }
```

## Output JSON

```json
{
  "match": {
    "section_id": 3,
    "xpath": "/html/body/main/section[3]",
    "text_score": 0.87,
    "visual_score": 0.91,
    "final_score": 0.897,
    "screenshot_path": "./jobs/abc123/candidates/candidate_03.png"
  },
  "total_sections": 42,
  "candidates_ranked": 8,
  "screenshots_taken": 8,
  "elapsed_seconds": 14.3,
  "signature_keywords": ["australian", "brunch", "coffee", "annecy"]
}
```

## Files

```
ui_matcher/
  core/
    phase1_analyze.py     # OCR + keyword extraction
    phase2_crawl.py       # Playwright section crawler
    phase3_rank.py        # IDF text ranking
    phase4_screenshot.py  # Playwright section screenshots
    phase5_match.py       # CLIP visual matching
  api/
    server.py             # FastAPI REST + job polling
  static/
    index.html            # Dashboard UI
  pipeline.py             # Orchestrator
  requirements.txt
```

## What's NOT in v1 (by design)

- Component cloning
- DOM reconstruction  
- UI generation
- Vector database (plain Python scoring for MVP)
- Authentication
