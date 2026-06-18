"""
FastAPI Backend
================
POST /match      — upload screenshot + URL → start pipeline → return job_id
GET  /status/{job_id}  — poll job progress
GET  /result/{job_id}  — full result JSON
GET  /screenshot/{job_id}/best  — serve best-match screenshot
GET  /screenshot/{job_id}/{candidate_n}  — serve candidate screenshot
"""

from __future__ import annotations
import asyncio, uuid, time, shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="UI Section Matcher", version="1.0.0-mvp")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ── job store (in-memory for MVP — replace with Redis/DB for prod) ────────────

JOBS: dict[str, dict] = {}
JOBS_DIR = Path("./jobs")
JOBS_DIR.mkdir(exist_ok=True)


def _job_dir(job_id: str) -> Path:
    d = JOBS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── background pipeline runner ────────────────────────────────────────────────

async def _run_pipeline(job_id: str, image_path: str, url: str):
    job = JOBS[job_id]
    job["status"] = "running"
    job["progress"] = []

    def log(msg: str):
        job["progress"].append({"t": round(time.time()-job["started_at"],1), "msg": msg})

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from ui_matcher.pipeline import run

        log("Phase 1: OCR + signature extraction")
        result = await run(
            query_image_path = image_path,
            url              = url,
            output_dir       = str(_job_dir(job_id)),
            top_n            = 10,
        )
        job["result"]  = result.__dict__ if hasattr(result, "__dict__") else vars(result)
        job["status"]  = "done"
        log("Complete")

    except Exception as e:
        job["status"] = "error"
        job["error"]  = str(e)
        log(f"Error: {e}")


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.post("/match")
async def start_match(
    screenshot: UploadFile = File(...),
    url: str = Form(...),
):
    job_id = str(uuid.uuid4())[:8]
    jdir   = _job_dir(job_id)

    # Save uploaded file
    img_path = str(jdir / "query.png")
    with open(img_path, "wb") as f:
        shutil.copyfileobj(screenshot.file, f)

    JOBS[job_id] = {
        "job_id":     job_id,
        "url":        url,
        "image":      img_path,
        "status":     "queued",
        "started_at": time.time(),
        "progress":   [],
        "result":     None,
        "error":      None,
    }

    asyncio.create_task(_run_pipeline(job_id, img_path, url))
    return {"job_id": job_id, "status": "queued"}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {
        "job_id":   job_id,
        "status":   job["status"],
        "progress": job["progress"],
        "error":    job.get("error"),
    }


@app.get("/result/{job_id}")
async def get_result(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] != "done":
        return JSONResponse({"status": job["status"]}, status_code=202)
    return job["result"]


@app.get("/screenshot/{job_id}/best")
async def get_best_screenshot(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(404, "Not ready")
    result = job.get("result", {})
    match  = (result.get("match") or {})
    path   = match.get("screenshot_path")
    if not path or not Path(path).exists():
        raise HTTPException(404, "Screenshot not found")
    return FileResponse(path, media_type="image/png")


@app.get("/screenshot/{job_id}/candidate/{n}")
async def get_candidate_screenshot(job_id: str, n: int):
    path = _job_dir(job_id) / "candidates" / f"candidate_{n:02d}.png"
    if not path.exists():
        raise HTTPException(404, f"candidate_{n:02d}.png not found")
    return FileResponse(str(path), media_type="image/png")


# ── clone target: expand the matched element to its enclosing component ───────

@app.post("/expand")
async def expand_component(job_id: str = Form(...)):
    """
    Take the matched element from a finished job and expand UP to the smallest
    enclosing self-contained component (the thing you'd actually clone). The
    matcher shrinks toward the most specific element; cloning wants the most
    complete one — this inverts that.
    """
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] != "done":
        raise HTTPException(409, "Job not finished")

    match = (job.get("result") or {}).get("match") or {}
    xpath = match.get("xpath")
    url   = job.get("url")
    if not xpath or not url:
        raise HTTPException(400, "No matched element to expand")

    import sys
    from dataclasses import asdict
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from ui_matcher.replicator.target import expand_to_component

    shot = str(_job_dir(job_id) / "expanded.png")
    try:
        target = await expand_to_component(url, xpath, screenshot_path=shot)
    except Exception as e:
        raise HTTPException(500, f"expand failed: {e}")

    data = asdict(target)
    data["screenshot_url"] = f"/expanded/{job_id}"
    return data


@app.get("/expanded/{job_id}")
async def get_expanded_screenshot(job_id: str):
    path = _job_dir(job_id) / "expanded.png"
    if not path.exists():
        raise HTTPException(404, "expanded.png not found — run /expand first")
    return FileResponse(str(path), media_type="image/png")


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── serve static frontend ─────────────────────────────────────────────────────
# static/ lives at the project root (one level above api/)
_HERE       = Path(__file__).parent          # ui_matcher/api/
_STATIC_DIR = _HERE.parent / "static"        # ui_matcher/static/

# Fallback: also check two levels up (when running from repo root)
if not _STATIC_DIR.exists():
    _STATIC_DIR = _HERE.parent.parent / "static"

if _STATIC_DIR.exists():
    # Mount assets (css/js/images) at /static — does NOT conflict with API routes
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static-assets")

    # Explicit GET / → serve index.html
    @app.get("/", include_in_schema=False)
    async def root():
        index = _STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPException(404, "index.html not found")
        return FileResponse(str(index))
else:
    @app.get("/", include_in_schema=False)
    async def root():
        return {"status": "ok", "note": "No static/ directory found. API is running."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ui_matcher.api.server:app", host="0.0.0.0", port=8000, reload=True)
