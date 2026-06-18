"""
Phase 3 — Text Retrieval + Layout Scoring
==========================================
Input : SearchSignature (from Phase 1) + list[SectionMeta] (from Phase 2)
Output: Top-N ranked SectionMeta candidates

Scoring is a weighted blend of THREE signals:

  1. text_score  — IDF-weighted keyword overlap (good for text-rich UIs)
  2. area_score  — normalised section area (rescues hero/slider sections
                   that have little text but dominate the visual viewport)
  3. density_score — text length / area (penalises large empty sections)

Final = text_weight * text_score
      + area_weight * area_score
      + density_weight * density_score

When query screenshot has FEW keywords (sparse UI like a hero image),
text_weight is automatically reduced and area_weight increased so that
large visual sections still rank highly.
"""

from __future__ import annotations
import re, math
from dataclasses import dataclass

from .phase1_analyze import SearchSignature
from .phase2_crawl   import SectionMeta


@dataclass
class RankedSection:
    section:        SectionMeta
    text_score:     float
    area_score:     float
    density_score:  float
    combined_score: float        # weighted blend used for ranking
    matched_kw:     list[str]
    visual_score:   float = 0.0  # filled by Phase 5
    aspect_score:   float = 0.0  # filled by Phase 5 (W/H similarity to query)
    final_score:    float = 0.0  # text+visual+aspect blend
    screenshot_path: str  = ""


# ── helpers ───────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in re.split(r"\W+", text) if len(w) > 2]


def _idf_weights(keywords: list[str], sections: list[SectionMeta]) -> dict[str, float]:
    N  = max(len(sections), 1)
    df = {kw: 0 for kw in keywords}
    for sec in sections:
        low = sec.text.lower()
        for kw in keywords:
            if kw in low:
                df[kw] += 1
    return {kw: math.log(N / (1 + df[kw])) for kw in keywords}


def _text_score(section_text: str, keywords: list[str],
                idf: dict[str, float]) -> tuple[float, list[str]]:
    words     = set(_tokenize(section_text))
    sec_lower = section_text.lower()
    matched   = []
    raw       = 0.0
    max_score = sum(idf.get(kw, 1.0) for kw in keywords) or 1.0

    for kw in keywords:
        w = idf.get(kw, 1.0)
        if kw in words:
            raw += w * 1.0;  matched.append(kw)
        elif kw in sec_lower:
            raw += w * 0.6;  matched.append(f"{kw}~")
        else:
            stem = kw[:4]
            if any(word.startswith(stem) for word in words):
                raw += w * 0.3

    return round(min(raw / max_score, 1.0), 4), matched


def _area_score(sections: list[SectionMeta]) -> dict[int, float]:
    """
    Normalise each section's pixel area to [0, 1].
    Sections that occupy more of the page score higher.
    This is the key fix for hero / slider sections.
    """
    areas = [s.area for s in sections]
    max_a = max(areas) if areas else 1
    return {s.section_id: round(s.area / max_a, 4) for s in sections}


def _density_score(section: SectionMeta) -> float:
    """
    text length / sqrt(area): rewards information-dense sections,
    penalises large empty sections (pure image backgrounds).
    Clamped to [0, 1].
    """
    if section.area <= 0:
        return 0.0
    d = len(section.text) / math.sqrt(section.area)
    return round(min(d / 10.0, 1.0), 4)   # 10.0 normaliser from empirical range


def _bbox_contains(outer: SectionMeta, inner: SectionMeta, tol: int = 6) -> bool:
    """
    True if `inner` sits geometrically inside `outer` AND is meaningfully
    smaller — a cheap proxy for "inner is a more specific descendant of outer".
    The tolerance absorbs sub-pixel rounding and small margins/padding.
    """
    ob, ib = outer.bbox, inner.bbox
    inside = (
        ib["x"] >= ob["x"] - tol and
        ib["y"] >= ob["y"] - tol and
        ib["x"] + ib["width"]  <= ob["x"] + ob["width"]  + tol and
        ib["y"] + ib["height"] <= ob["y"] + ob["height"] + tol
    )
    return inside and inner.area < outer.area * 0.9


def _adaptive_weights(keywords: list[str]) -> tuple[float, float, float]:
    """
    When the query has few keywords (sparse/visual UI like hero sections),
    reduce text weight and increase area weight so visual-heavy sections
    still get into the candidate set for CLIP to decide.

      ≥ 8 keywords → text-dominant  (0.70, 0.10, 0.20)
      4–7 keywords → balanced       (0.50, 0.25, 0.25)
      < 4 keywords → area-dominant  (0.30, 0.45, 0.25)
    """
    n = len(keywords)
    if n >= 8:
        return 0.70, 0.10, 0.20   # text, area, density
    elif n >= 4:
        return 0.50, 0.25, 0.25
    else:
        return 0.30, 0.45, 0.25


# ── public API ────────────────────────────────────────────────────────────────

def rank(
    sig: SearchSignature,
    sections: list[SectionMeta],
    top_n: int = 10,
    min_score: float = 0.03,       # lower floor so visual sections aren't excluded
) -> list[RankedSection]:

    if not sections:
        return []

    tw, aw, dw = _adaptive_weights(sig.keywords)
    print(f"[Phase 3] {len(sections)} sections  |  {len(sig.keywords)} keywords  "
          f"|  weights text={tw} area={aw} density={dw}")

    idf         = _idf_weights(sig.keywords, sections)
    area_scores = _area_score(sections)

    # ── Pass 1: per-section signals ──────────────────────────────────────────
    info: dict[int, dict] = {}
    for sec in sections:
        ts, matched = _text_score(sec.text, sig.keywords, idf)
        info[sec.section_id] = {
            "ts": ts, "matched": matched,
            "as_": area_scores[sec.section_id], "ds": _density_score(sec),
        }

    # ── Pass 2: containment-aware demotion ───────────────────────────────────
    # A broad ancestor whose matching text lives entirely inside a smaller,
    # geometrically-contained candidate is NOT the target — the specific
    # descendant is. Because innerText bubbles up, a wrapping section's text is
    # a superset of its child's, so its text_score is always >= the child's and
    # its area_score is larger. Left alone, the wrapper always outranks (and
    # crowds out of the top-N) the real, specific element. Demote any section
    # that fully contains a smaller candidate matching the query at least as
    # well — Phase 5 (CLIP) still gets both and makes the final visual call.
    demoted: set[int] = set()
    for outer in sections:
        o_ts  = info[outer.section_id]["ts"]
        o_img = getattr(outer, "img_count", 0)
        for inner in sections:
            if outer.section_id == inner.section_id:
                continue
            # Don't demote a container that holds MORE images than the inner
            # element — it carries extra visual content (e.g. an image+text
            # block vs its text-only column) and must stay to compete in Phase 5.
            if o_img > getattr(inner, "img_count", 0):
                continue
            if (_bbox_contains(outer, inner)
                    and info[inner.section_id]["ts"] >= max(o_ts * 0.9, 0.2)):
                demoted.add(outer.section_id)
                break

    # ── Pass 3: combine ──────────────────────────────────────────────────────
    ranked: list[RankedSection] = []
    for sec in sections:
        d = info[sec.section_id]
        ts, as_, ds, matched = d["ts"], d["as_"], d["ds"], d["matched"]
        # Specificity bonus: deeper elements with strong text match
        # are more likely to be the exact component the user is looking for.
        # depth 0=landmark, 1=section, 2=named div, 3=deep block
        depth = getattr(sec, "depth", 1)
        specificity_bonus = 0.05 * min(depth, 3) if (ts > 0.4 and depth >= 2) else 0.0

        combined = tw*ts + aw*as_ + dw*ds + specificity_bonus
        if sec.section_id in demoted:
            # The real match is a smaller element nested inside this one.
            combined *= 0.35
        combined = round(combined, 4)

        if combined >= min_score:
            ranked.append(RankedSection(
                section        = sec,
                text_score     = ts,
                area_score     = as_,
                density_score  = ds,
                combined_score = combined,
                matched_kw     = matched,
            ))

    ranked.sort(key=lambda r: r.combined_score, reverse=True)
    top = ranked[:top_n]

    print(f"[Phase 3] {len(ranked)} above threshold → keeping top {len(top)}")
    for i, r in enumerate(top):
        print(f"  [{i+1:>2}] combined={r.combined_score:.3f}  "
              f"text={r.text_score:.3f}  area={r.area_score:.3f}  "
              f"density={r.density_score:.3f}  "
              f"kw={r.matched_kw[:3]}  xpath=...{r.section.xpath[-45:]}")

    return top
