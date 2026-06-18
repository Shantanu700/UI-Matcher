"""
Phase 2 — Website Parsing
==========================
Input : URL string
Output: list[SectionMeta]  (text, xpath, bbox, section_id)

Extracts candidates at MULTIPLE DOM depths:
  Level 0 — semantic landmarks  (header, footer, nav, main)
  Level 1 — direct section/article children
  Level 2 — named sub-containers (divs with id/class that suggest a
             distinct UI block: hero, banner, card, panel, section, etc.)
  Level 3 — deep content blocks (significant leaf-ish divs that have
             enough area and text to be a real UI component)

This multi-depth strategy is the fix for the "captures top-level only"
bug — when the matching element is a nested card or a specific div
three levels deep, it now enters the candidate set.
"""

from __future__ import annotations
import re, hashlib
from dataclasses import dataclass
from typing import Optional


@dataclass
class SectionMeta:
    section_id:  int
    xpath:       str
    tag:         str
    text:        str
    bbox:        dict        # {x, y, width, height}
    area:        int
    depth:       int         # DOM depth level (0=landmark, 1=section, 2=named, 3=deep)
    text_hash:   str
    img_count:   int = 0     # # of images/media this element contains


# ── JS that extracts candidates at all depths in one round-trip ───────────────

_EXTRACT_JS = """
() => {
    const MIN_AREA_L0  = 5000;    // landmarks — can be narrow (nav bar)
    const MIN_AREA_L1  = 8000;    // sections / articles
    const MIN_AREA_L2  = 4000;    // named sub-containers
    const MIN_AREA_L3  = 3000;    // deep content blocks
    const MIN_CHARS    = 8;

    // Semantic class/id patterns that signal a distinct UI block
    const BLOCK_RE = /hero|banner|jumbotron|carousel|slider|feature|highlight|card|panel|widget|cta|offer|promo|about|intro|showcase|gallery|grid|section|content|main|primary|secondary|block|module|component|wrapper|container|row|col/i;

    // Tags that are inherently block-level UI components
    const BLOCK_TAGS = new Set([
        'section','article','aside','main','header','footer','nav',
        'figure','dialog','details','summary'
    ]);

    function getXPath(el) {
        if (el.id) return `//*[@id="${el.id}"]`;
        const parts = [];
        let node = el;
        while (node && node.nodeType === Node.ELEMENT_NODE) {
            let idx = 1;
            let sib = node.previousSibling;
            while (sib) {
                if (sib.nodeType === Node.ELEMENT_NODE &&
                    sib.nodeName === node.nodeName) idx++;
                sib = sib.previousSibling;
            }
            parts.unshift(`${node.nodeName.toLowerCase()}[${idx}]`);
            node = node.parentNode;
        }
        return "/" + parts.join("/");
    }

    function getRect(el) {
        const r  = el.getBoundingClientRect();
        const sy = window.scrollY;
        const sx = window.scrollX;
        return {
            x:      Math.max(0, Math.round(r.left + sx)),
            y:      Math.max(0, Math.round(r.top  + sy)),
            width:  Math.round(r.width),
            height: Math.round(r.height),
            area:   Math.round(r.width * r.height),
        };
    }

    function getText(el) {
        return (el.innerText || '').trim().replace(/\\s+/g, ' ').slice(0, 2000);
    }

    function mediaCount(el) {
        // Real visual media this element contains. Used so that an image+text
        // block is NOT deduped away in favour of its text-only child (the image
        // carries no text, so their innerText — and text_hash — are identical).
        let n = el.querySelectorAll('img, picture, video').length;
        const bg = getComputedStyle(el).backgroundImage;
        if (bg && bg !== 'none' && bg.indexOf('url(') !== -1) n += 1;
        return n;
    }

    function isBlockCandidate(el) {
        const tag = el.tagName.toLowerCase();
        if (BLOCK_TAGS.has(tag)) return true;
        const name = ((el.id || '') + ' ' + (el.className || '')).toLowerCase();
        return BLOCK_RE.test(name);
    }

    const seen    = new Set();
    const results = [];

    function addIfValid(el, depth, minArea) {
        if (seen.has(el)) return;
        const rect = getRect(el);
        if (rect.area < minArea) return;
        const text = getText(el);
        if (text.length < MIN_CHARS) return;
        seen.add(el);
        results.push({
            tag:   el.tagName.toLowerCase(),
            xpath: getXPath(el),
            text:  text,
            bbox:  { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
            area:  rect.area,
            depth: depth,
            imgs:  mediaCount(el),
        });
    }

    // ── Level 0: semantic landmarks ──────────────────────────────────────────
    const L0_SEL = 'header, footer, nav, main, [role="banner"], [role="navigation"], [role="main"], [role="contentinfo"], [role="region"]';
    document.querySelectorAll(L0_SEL).forEach(el => addIfValid(el, 0, MIN_AREA_L0));

    // ── Level 1: direct section/article children ─────────────────────────────
    const L1_SEL = 'section, article, main > *, header > *, body > section, body > article';
    document.querySelectorAll(L1_SEL).forEach(el => addIfValid(el, 1, MIN_AREA_L1));

    // ── Level 2: named sub-containers ────────────────────────────────────────
    // Any div/figure/etc. with a class or id that looks like a UI block
    document.querySelectorAll('div, figure, ul, aside').forEach(el => {
        if (isBlockCandidate(el)) addIfValid(el, 2, MIN_AREA_L2);
    });

    // ── Level 3: deep content blocks ─────────────────────────────────────────
    // Elements that are significant in area but weren't caught above.
    // Walk every element — expensive but run once; JS engine handles it fast.
    document.querySelectorAll('div, li, article, section').forEach(el => {
        if (seen.has(el)) return;
        const rect = getRect(el);
        if (rect.area < MIN_AREA_L3) return;
        const text = getText(el);
        if (text.length < 20) return;   // deeper elements need more text to qualify
        // Only add if its children are NOT already all captured
        const children = Array.from(el.children);
        const childCaptured = children.filter(c => seen.has(c)).length;
        if (childCaptured < children.length * 0.6) {
            // Less than 60% of children already captured → this is a new block
            addIfValid(el, 3, MIN_AREA_L3);
        }
    });

    return results;
}
"""


async def crawl(
    url: str,
    viewport_width:  int = 1440,
    viewport_height: int = 900,
) -> list[SectionMeta]:
    """Phase 2 entry point."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError("Install playwright: pip install playwright && playwright install chromium")

    print(f"[Phase 2] Crawling: {url}")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": viewport_width, "height": viewport_height},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        page = await context.new_page()

        try:
            await page.goto(url, wait_until="networkidle", timeout=30_000)
        except Exception:
            await page.goto(url, wait_until="domcontentloaded", timeout=30_000)

        await page.wait_for_timeout(1500)

        raw = await page.evaluate(_EXTRACT_JS)
        await browser.close()

    print(f"[Phase 2] {len(raw)} raw candidates (pre-dedup)")

    # Dedup by (text_hash, has_media). Two elements with identical text but
    # different media content are kept as SEPARATE candidates: e.g. an
    # image+text section and its inner text-only column share the same
    # innerText (the image carries no text) but are visually very different.
    # Collapsing them — as a plain text_hash dedup does — discards the
    # image-bearing section and loses the image entirely. Within a bucket we
    # still keep the deepest/smallest (most specific) element.
    seen_hashes: dict[tuple, SectionMeta] = {}

    for idx, r in enumerate(raw):
        text_hash = hashlib.sha256(r["text"].encode()).hexdigest()[:8]
        has_media = r.get("imgs", 0) > 0
        key       = (text_hash, has_media)
        existing  = seen_hashes.get(key)

        if existing is not None:
            # Keep the DEEPER one if it has a smaller area (more specific element)
            if r["area"] < existing.area and r["depth"] >= existing.depth:
                seen_hashes[key] = SectionMeta(
                    section_id = existing.section_id,
                    xpath      = r["xpath"],
                    tag        = r["tag"],
                    text       = r["text"],
                    bbox       = r["bbox"],
                    area       = r["area"],
                    depth      = r["depth"],
                    text_hash  = text_hash,
                    img_count  = r.get("imgs", 0),
                )
            continue

        seen_hashes[key] = SectionMeta(
            section_id = idx,
            xpath      = r["xpath"],
            tag        = r["tag"],
            text       = r["text"],
            bbox       = r["bbox"],
            area       = r["area"],
            depth      = r["depth"],
            text_hash  = text_hash,
            img_count  = r.get("imgs", 0),
        )

    sections = list(seen_hashes.values())
    sections.sort(key=lambda s: (s.bbox["y"], s.bbox["x"]))

    depth_counts = {}
    for s in sections:
        depth_counts[s.depth] = depth_counts.get(s.depth, 0) + 1
    print(f"[Phase 2] {len(sections)} unique sections  |  depth breakdown: {depth_counts}")

    return sections
