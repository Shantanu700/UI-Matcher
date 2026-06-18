"""
Pipeline Orchestrator
======================
Ties Phase 1–5 together into a single async run() call.

Usage:
    import asyncio
    from ui_matcher.pipeline import run

    result = asyncio.run(run("screenshot.png", "https://example.com"))
    print(result)
"""

from __future__ import annotations
import asyncio, json, time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from .core.phase1_analyze   import analyze,  SearchSignature
from .core.phase2_crawl     import crawl,    SectionMeta
from .core.phase3_rank      import rank,     RankedSection
from .core.phase4_screenshot import screenshot_candidates
from .core.phase5_match     import match,    MatchResult


@dataclass
class PipelineResult:
    # inputs
    query_image:   str
    url:           str
    # output
    match:         Optional[dict]    # MatchResult as dict
    # diagnostics
    total_sections:   int
    candidates_ranked: int
    screenshots_taken: int
    elapsed_seconds:   float
    signature_keywords: list[str]


async def run(
    query_image_path: str,
    url: str,
    output_dir: str = "./output",
    top_n: int = 10,
) -> PipelineResult:
    t0 = time.time()
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    sig: SearchSignature = analyze(query_image_path)

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    sections: list[SectionMeta] = await crawl(url)

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    candidates: list[RankedSection] = rank(sig, sections, top_n=top_n)

    if not candidates:
        return PipelineResult(
            query_image=query_image_path, url=url, match=None,
            total_sections=len(sections), candidates_ranked=0,
            screenshots_taken=0, elapsed_seconds=round(time.time()-t0,2),
            signature_keywords=sig.keywords,
        )

    # ── Phase 4 ───────────────────────────────────────────────────────────────
    candidates = await screenshot_candidates(
        url, candidates,
        output_dir=str(Path(output_dir) / "candidates"),
    )

    # ── Phase 5 ───────────────────────────────────────────────────────────────
    result: MatchResult = match(query_image_path, candidates)

    screenshots_taken = sum(
        1 for c in candidates if getattr(c, "screenshot_path", None)
    )

    # Save full result JSON
    out = PipelineResult(
        query_image        = query_image_path,
        url                = url,
        match              = asdict(result),
        total_sections     = len(sections),
        candidates_ranked  = len(candidates),
        screenshots_taken  = screenshots_taken,
        elapsed_seconds    = round(time.time() - t0, 2),
        signature_keywords = sig.keywords,
    )

    json_path = Path(output_dir) / "pipeline_result.json"
    json_path.write_text(json.dumps(asdict(out), indent=2))
    print(f"\n{'='*60}")
    print(f"  DONE in {out.elapsed_seconds}s")
    print(f"  Sections crawled  : {out.total_sections}")
    print(f"  Screenshots taken : {out.screenshots_taken} / {out.candidates_ranked}")
    print(f"  Best match        : section {result.section_id}")
    print(f"  Final score       : {result.final_score:.3f}")
    print(f"  Screenshot        : {result.screenshot_path}")
    print(f"  XPath             : {result.xpath}")
    print(f"{'='*60}\n")

    return out


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python -m ui_matcher.pipeline <screenshot.png> <https://url.com>")
        sys.exit(1)
    asyncio.run(run(sys.argv[1], sys.argv[2]))
