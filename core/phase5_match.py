"""
Phase 5 — Visual Matching
==========================
Input : query image path + list[RankedSection] with screenshot_path set
Output: MatchResult (best section, similarity score, screenshot path)

Uses OpenCLIP (open_clip) for embedding generation and cosine similarity.
Falls back gracefully if CLIP unavailable (returns text-score winner).

Final score = 0.3 * text_score + 0.7 * visual_score
(Text score already did the heavy lifting of filtering; vision is the decider)
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .phase3_rank import RankedSection


# ── result ────────────────────────────────────────────────────────────────────

@dataclass
class MatchResult:
    section_id:      int
    xpath:           str
    text_score:      float
    visual_score:    float
    final_score:     float
    screenshot_path: Optional[str]
    section_text:    str         # first 200 chars of matched section


# ── CLIP helpers ──────────────────────────────────────────────────────────────

def _load_clip():
    """Lazy-load OpenCLIP. Returns (model, preprocess, tokenizer, device) or None."""
    try:
        import open_clip
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model.eval().to(device)
        return model, preprocess, device
    except ImportError:
        return None


def _image_embedding(path: str, model, preprocess, device) -> Optional[np.ndarray]:
    try:
        import torch
        from PIL import Image
        img   = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.encode_image(img)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().flatten()
    except Exception as e:
        print(f"  [Phase 5] embedding error for {path}: {e}")
        return None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _aspect_sim(query_ar: float, w: int, h: int) -> float:
    """
    Shape similarity in (0, 1]: ratio of the smaller aspect ratio to the larger.
    1.0 == identical proportions. CLIP squashes every crop to 224×224, so a wide
    hero band and a tall card can embed similarly; this restores the proportion
    signal CLIP throws away (a wide query should prefer wide sections).
    """
    if query_ar <= 0 or w <= 0 or h <= 0:
        return 0.0
    cand_ar = w / h
    return min(query_ar, cand_ar) / max(query_ar, cand_ar)


def _geo_contains(outer: RankedSection, inner: RankedSection, tol: int = 6) -> bool:
    """True if `inner` sits inside `outer` and is meaningfully smaller."""
    ob, ib = outer.section.bbox, inner.section.bbox
    inside = (
        ib["x"] >= ob["x"] - tol and
        ib["y"] >= ob["y"] - tol and
        ib["x"] + ib["width"]  <= ob["x"] + ob["width"]  + tol and
        ib["y"] + ib["height"] <= ob["y"] + ob["height"] + tol
    )
    return inside and inner.section.area < outer.section.area * 0.9


def _most_specific(best: RankedSection, valid: list[RankedSection],
                   margin: float = 0.08) -> RankedSection:
    """
    Containment-aware tie-break. A large section that merely CONTAINS the target
    scores high visually (its screenshot includes the target's pixels) and ties
    on text, so CLIP alone keeps picking the broad wrapper instead of the actual
    component. Walk DOWN the containment chain: whenever a smaller, geometrically
    contained candidate matches VISUALLY within `margin` of the current best,
    prefer it.

    The gate is on visual_score, NOT final_score: final is dominated by the
    (near-equal) text_score of nested elements, which would let it shrink onto a
    child that drops important visual content (e.g. the image half of an
    image+text section). visual_score correctly drops when a child is missing
    the image, so a visually-worse child won't pass the margin.
    """
    while True:
        inner = [c for c in valid
                 if c is not best
                 and _geo_contains(best, c)
                 and c.visual_score >= best.visual_score - margin]
        if not inner:
            return best
        best = max(inner, key=lambda c: c.visual_score)


# ── public API ────────────────────────────────────────────────────────────────

def match(
    query_image_path: str,
    candidates: list[RankedSection],
    text_weight: float = 0.3,
    visual_weight: float = 0.6,
    aspect_weight: float = 0.1,
) -> MatchResult:
    """
    Phase 5 entry point.
    Returns the single best-matching section.

    final = text_weight*text + visual_weight*visual + aspect_weight*aspect.
    Aspect (W/H proportion match) is a small nudge: it can't override a strong
    visual match, but it breaks ties toward sections shaped like the query —
    helping wide hero/intro bands and image+text rows that CLIP alone confuses
    with tall, dense blocks.
    """
    # Query aspect ratio (W/H) for the aspect-similarity signal.
    query_ar = 0.0
    try:
        from PIL import Image
        qw, qh = Image.open(query_image_path).size
        query_ar = qw / qh if qh else 0.0
    except Exception:
        query_ar = 0.0
    # Filter to candidates that have screenshots
    valid = [c for c in candidates if getattr(c, "screenshot_path", None)
             and Path(c.screenshot_path).exists()]

    if not valid:
        print("[Phase 5] No valid screenshots — falling back to text-score winner")
        best = max(candidates, key=lambda c: c.text_score)
        return MatchResult(
            section_id      = best.section.section_id,
            xpath           = best.section.xpath,
            text_score      = best.text_score,
            visual_score    = 0.0,
            final_score     = best.text_score,
            screenshot_path = getattr(best, "screenshot_path", None),
            section_text    = best.section.text[:200],
        )

    print(f"[Phase 5] Running CLIP on {len(valid)} candidates …")
    clip = _load_clip()

    if clip is None:
        print("[Phase 5] OpenCLIP not available — using text score only")
        for c in valid:
            c.visual_score = 0.0
            c.aspect_score = 0.0
            c.final_score  = c.text_score
    else:
        model, preprocess, device = clip
        query_emb = _image_embedding(query_image_path, model, preprocess, device)

        for c in valid:
            if query_emb is None:
                c.visual_score = 0.0
            else:
                cand_emb = _image_embedding(c.screenshot_path, model, preprocess, device)
                c.visual_score = _cosine(query_emb, cand_emb) if cand_emb is not None else 0.0

            c.aspect_score = _aspect_sim(query_ar,
                                         c.section.bbox["width"], c.section.bbox["height"])
            c.final_score = (text_weight   * c.text_score
                             + visual_weight * c.visual_score
                             + aspect_weight * c.aspect_score)
            print(f"  section {c.section.section_id:>3}: "
                  f"text={c.text_score:.3f}  visual={c.visual_score:.3f}  "
                  f"aspect={c.aspect_score:.3f}  final={c.final_score:.3f}")

    best = max(valid, key=lambda c: c.final_score)

    # Prefer the most specific (smallest contained) section that still scores
    # within margin — otherwise a broad wrapper that merely contains the target
    # wins on visual similarity.
    refined = _most_specific(best, valid)
    if refined is not best:
        print(f"[Phase 5] containment tie-break: section {best.section.section_id} "
              f"({best.final_score:.3f}) → more specific section "
              f"{refined.section.section_id} ({refined.final_score:.3f})")
        best = refined

    print(f"\n[Phase 5] ✓ Best match → section {best.section.section_id}  "
          f"final={best.final_score:.3f}")

    return MatchResult(
        section_id      = best.section.section_id,
        xpath           = best.section.xpath,
        text_score      = best.text_score,
        visual_score    = best.visual_score,
        final_score     = best.final_score,
        screenshot_path = best.screenshot_path,
        section_text    = best.section.text[:200],
    )
