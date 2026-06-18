"""
Phase 1 — Screenshot Analysis
==============================
Input : uploaded_screenshot.png
Output: SearchSignature (keywords, layout features, text regions)
"""

from __future__ import annotations
import os, re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import cv2

os.environ["FLAGS_enable_pir_api"] = "0"
from paddleocr import PaddleOCR


# ── data classes ──────────────────────────────────────────────────────────────

@dataclass
class LayoutFeatures:
    text_regions:    int
    large_text_count: int   # tokens whose height > median*1.8
    aspect_ratio:    float
    image_width:     int
    image_height:    int


@dataclass
class SearchSignature:
    raw_texts:       list[str]
    keywords:        list[str]   # lowercase, deduped, stop-words removed
    layout:          LayoutFeatures
    ocr_tokens:      list[dict]  # full token list with bboxes & confs


# ── stop words ────────────────────────────────────────────────────────────────

_STOP = {
    "the","a","an","and","or","but","in","on","at","to","for",
    "of","with","by","from","is","are","was","were","be","been",
    "it","its","this","that","these","those","we","our","you","your",
    "i","my","he","she","they","their","more","all","also","not",
    "can","will","as","up","do","did","has","have","had","no","so",
    "if","than","then","when","which","who","what","how","–","—",
}


# ── OCR helper ────────────────────────────────────────────────────────────────

def _run_ocr(image_path: str) -> list[dict]:
    """Run PaddleOCR and return normalised token list."""
    ocr = PaddleOCR(use_textline_orientation=True, device="cpu", enable_mkldnn=False)
    results = ocr.predict(image_path)
    tokens = []
    if not results:
        return tokens
    res = results[0]
    for text, score, box in zip(
        res.get("rec_texts",  []),
        res.get("rec_scores", []),
        res.get("rec_boxes",  []),
    ):
        text = text.strip()
        if not text:
            continue
        arr = np.asarray(box, dtype=float)
        if arr.ndim == 2:
            x1,y1,x2,y2 = arr[:,0].min(),arr[:,1].min(),arr[:,0].max(),arr[:,1].max()
        elif arr.size == 8:
            pts = arr.reshape(4,2)
            x1,y1,x2,y2 = pts[:,0].min(),pts[:,1].min(),pts[:,0].max(),pts[:,1].max()
        else:
            x1,y1,x2,y2 = arr[0],arr[1],arr[2],arr[3]
        tokens.append({
            "text": text,
            "conf": round(float(score), 4),
            "bbox": {"x1":float(x1),"y1":float(y1),"x2":float(x2),"y2":float(y2)},
        })
    return tokens


# ── layout features ───────────────────────────────────────────────────────────

def _layout_features(tokens: list[dict], img_w: int, img_h: int) -> LayoutFeatures:
    if not tokens:
        return LayoutFeatures(0, 0, round(img_w/img_h, 2), img_w, img_h)
    heights = [t["bbox"]["y2"] - t["bbox"]["y1"] for t in tokens]
    med_h   = float(np.median(heights))
    large   = sum(1 for h in heights if h > med_h * 1.8)
    return LayoutFeatures(
        text_regions     = len(tokens),
        large_text_count = large,
        aspect_ratio     = round(img_w / max(img_h, 1), 2),
        image_width      = img_w,
        image_height     = img_h,
    )


# ── keyword extraction ────────────────────────────────────────────────────────

def _extract_keywords(tokens: list[dict], max_kw: int = 20) -> tuple[list[str], list[str]]:
    raw_texts = []
    keywords  = []
    seen      = set()

    for t in tokens:
        raw_texts.append(t["text"])
        # split on whitespace, strip punctuation
        for word in re.split(r"\s+", t["text"]):
            w = re.sub(r"[^\w]", "", word).lower()
            if len(w) > 2 and w not in _STOP and w not in seen:
                seen.add(w)
                keywords.append(w)

    # sort by length desc (longer = more specific = more useful for matching)
    keywords.sort(key=len, reverse=True)
    return raw_texts, keywords[:max_kw]


# ── public API ────────────────────────────────────────────────────────────────

def analyze(image_path: str) -> SearchSignature:
    """
    Phase 1 entry point.
    Returns a SearchSignature ready to feed into Phase 3 text matching.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_h, img_w = img.shape[:2]

    print(f"[Phase 1] OCR on {Path(image_path).name}  ({img_w}×{img_h})")
    tokens    = _run_ocr(image_path)
    print(f"[Phase 1] {len(tokens)} tokens extracted")

    raw_texts, keywords = _extract_keywords(tokens)
    layout              = _layout_features(tokens, img_w, img_h)

    sig = SearchSignature(
        raw_texts   = raw_texts,
        keywords    = keywords,
        layout      = layout,
        ocr_tokens  = tokens,
    )
    print(f"[Phase 1] Keywords: {keywords[:8]}{'...' if len(keywords)>8 else ''}")
    return sig
