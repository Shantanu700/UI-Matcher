"""
Target acquisition — expand to the enclosing component
=======================================================
The matcher (Phase 5) is tuned to find the MOST SPECIFIC element — its
containment tie-break deliberately shrinks toward the smallest contained
candidate. That is the right objective for "point at the element" but the WRONG
one for "clone the component": a heading-dominated crop makes CLIP shrink onto
the heading block and drop the testimonial + carousel below it (≈0% of the
interactivity). See the "Experiences That Speak Elegance" case.

Cloning wants the opposite: given a located element, expand UP to the smallest
ENCLOSING self-contained component — the nearest semantic <section>/landmark (or
a strongly block-named container), capped so we never grab a page-level wrapper.
Over-including a little is cheap; under-including and losing the carousel is
fatal.

Input : a URL + an XPath (from the matcher, or a hand-written selector).
Output: a ComponentTarget pointing at the enclosing component.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


@dataclass
class ComponentTarget:
    xpath:         str
    tag:           str
    element_id:    str
    classes:       str
    bbox:          dict          # {x, y, width, height} in page coordinates
    area:          int
    expanded_from: str           # the input XPath we started from
    levels_up:     int           # how many ancestors we climbed (0 = unchanged)
    reason:        str           # why this ancestor was chosen
    screenshot_path: Optional[str] = None


# ── JS: walk the ancestor chain of the located element and describe each node ──
#
# We gather the chain in the browser (rects need a live layout) and apply the
# selection heuristic in Python so it stays readable and tunable.

_CHAIN_JS = r"""
({ xpath }) => {
    const LANDMARK_TAGS = new Set([
        'SECTION','ARTICLE','ASIDE','MAIN','HEADER','FOOTER','NAV','FIGURE','DIALOG'
    ]);
    const LANDMARK_ROLES = /^(region|banner|contentinfo|complementary|navigation|main|article)$/i;
    // class/id tokens that signal a distinct, self-contained UI block
    const BLOCK_RE = /hero|banner|jumbotron|carousel|slider|testimonial|feature|highlight|card|panel|widget|cta|offer|promo|about|intro|showcase|gallery|section|content|block|module|component|wrapper|container/i;
    // ids that almost always denote the whole page / app root, never a component
    const PAGE_IDS = /^(root|app|__next|__nuxt|page|site|wrapper|main|body)$/i;

    function rectOf(el) {
        const r = el.getBoundingClientRect();
        return {
            x:      Math.max(0, Math.round(r.left + window.scrollX)),
            y:      Math.max(0, Math.round(r.top  + window.scrollY)),
            width:  Math.round(r.width),
            height: Math.round(r.height),
        };
    }

    function xpathOf(node) {
        if (node.id) return `//*[@id="${node.id}"]`;
        const parts = [];
        while (node && node.nodeType === Node.ELEMENT_NODE) {
            let idx = 1, sib = node.previousSibling;
            while (sib) {
                if (sib.nodeType === Node.ELEMENT_NODE && sib.nodeName === node.nodeName) idx++;
                sib = sib.previousSibling;
            }
            parts.unshift(`${node.nodeName.toLowerCase()}[${idx}]`);
            node = node.parentNode;
        }
        return "/" + parts.join("/");
    }

    const res = document.evaluate(
        xpath, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null
    );
    let el = res.singleNodeValue;
    if (!el) return null;

    const chain = [];
    let depth = 0;
    while (el && el.nodeType === Node.ELEMENT_NODE && el.tagName !== 'HTML') {
        const r    = rectOf(el);
        const tag  = el.tagName;
        const id   = el.id || '';
        const cls  = (el.className && el.className.toString) ? el.className.toString() : '';
        const name = (id + ' ' + cls).toLowerCase();
        const role = el.getAttribute('role') || '';
        chain.push({
            depth,
            tag:     tag.toLowerCase(),
            id,
            classes: cls.slice(0, 160),
            xpath:   xpathOf(el),
            bbox:    { x: r.x, y: r.y, width: r.width, height: r.height },
            area:    r.width * r.height,
            childCount: el.childElementCount,
            textLen: (el.innerText || '').trim().length,
            imgCount: el.querySelectorAll('img,picture,video').length,
            isLandmark:  LANDMARK_TAGS.has(tag) || LANDMARK_ROLES.test(role),
            isBlockNamed: BLOCK_RE.test(name),
            isPageLevel:  tag === 'BODY' || tag === 'MAIN' || PAGE_IDS.test(id),
        });
        el = el.parentElement;
        depth++;
    }
    return {
        pageWidth:  document.body.scrollWidth,
        pageHeight: document.body.scrollHeight,
        chain,
    };
}
"""

# Scroll the page once so lazy/reveal content is laid out before we measure rects
# (same reason Phase 4 does it — otherwise heights/positions can be wrong).
_SCROLL_THROUGH_JS = """
async () => {
    await new Promise(resolve => {
        let y = 0;
        const step = window.innerHeight;
        const t = setInterval(() => {
            window.scrollTo(0, y);
            y += step;
            if (y >= document.body.scrollHeight) {
                clearInterval(t);
                window.scrollTo(0, 0);
                resolve();
            }
        }, 100);
    });
}
"""


def _select_component(chain: list[dict], page_w: int, page_h: int,
                      max_page_fraction: float) -> tuple[dict, str]:
    """
    Choose the enclosing component from the ancestor chain (chain[0] is the
    located element itself, then its ancestors outward).

    Preference order:
      1. nearest (innermost) semantic landmark that isn't page-level
      2. nearest block-named container that isn't page-level
      3. largest non-page-level ancestor (fallback)
      4. the original element (nothing better found)
    """
    if not chain:
        raise ValueError("empty ancestor chain")

    page_area  = max(page_w * page_h, 1)
    start_area = chain[0]["area"]

    def usable(a: dict) -> bool:
        # contains the located element, and is not a page-level wrapper
        return (a["area"] >= start_area
                and not a["isPageLevel"]
                and a["area"] < max_page_fraction * page_area)

    landmarks = [a for a in chain if a["isLandmark"] and usable(a)]
    if landmarks:
        best = min(landmarks, key=lambda a: a["depth"])   # innermost enclosing landmark
        return best, f'nearest enclosing landmark <{best["tag"]}>'

    blocks = [a for a in chain if a["isBlockNamed"] and usable(a)]
    if blocks:
        best = min(blocks, key=lambda a: a["depth"])
        label = best["id"] or (best["classes"].split() or ["?"])[0]
        return best, f'nearest block-named container ({best["tag"]}.{label})'

    under = [a for a in chain if usable(a)]
    if under:
        best = max(under, key=lambda a: a["area"])
        return best, "largest non-page-level ancestor (fallback)"

    return chain[0], "no enclosing component found — kept original element"


async def expand_to_component(
    url: str,
    xpath: str,
    *,
    viewport_width:  int = 1440,
    viewport_height: int = 900,
    max_page_fraction: float = 0.75,
    screenshot_path: Optional[str] = None,
) -> ComponentTarget:
    """
    Given a located element, return the enclosing self-contained component.

    max_page_fraction: ancestors covering more than this fraction of the full
    page are treated as page-level wrappers and skipped (default 0.75).
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError("Playwright not installed. pip install playwright && playwright install chromium")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": viewport_width, "height": viewport_height},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            device_scale_factor=1,
        )
        page = await context.new_page()
        try:
            await page.goto(url, wait_until="networkidle", timeout=30_000)
        except Exception:
            await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        await page.wait_for_timeout(1500)
        await page.evaluate(_SCROLL_THROUGH_JS)
        await page.wait_for_timeout(400)

        data = await page.evaluate(_CHAIN_JS, {"xpath": xpath})
        if data is None:
            await browser.close()
            raise ValueError(f"XPath did not resolve to an element: {xpath}")

        chain = data["chain"]
        best, reason = _select_component(
            chain, data["pageWidth"], data["pageHeight"], max_page_fraction
        )

        out_path = None
        if screenshot_path:
            b = best["bbox"]
            x = max(0, b["x"]); y = max(0, b["y"])
            w = max(1, min(b["width"],  data["pageWidth"]  - x))
            h = max(1, min(b["height"], data["pageHeight"] - y))
            Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=screenshot_path, clip={"x": x, "y": y, "width": w, "height": h},
                                  full_page=True)
            out_path = screenshot_path

        await browser.close()

    target = ComponentTarget(
        xpath         = best["xpath"],
        tag           = best["tag"],
        element_id    = best["id"],
        classes       = best["classes"],
        bbox          = best["bbox"],
        area          = best["area"],
        expanded_from = xpath,
        levels_up     = best["depth"],
        reason        = reason,
        screenshot_path = out_path,
    )

    print(f"[target] expanded {best['depth']} level(s) up → <{target.tag}"
          f"{('#'+target.element_id) if target.element_id else ''}>  "
          f"{target.bbox['width']}×{target.bbox['height']}px  ({reason})")
    return target


# ── CLI: python -m ui_matcher.replicator.target <url> <xpath> [out.png] ────────
if __name__ == "__main__":
    import sys, asyncio, json
    if len(sys.argv) < 3:
        print("Usage: python -m ui_matcher.replicator.target <url> <xpath> [out.png]")
        sys.exit(1)
    url, xpath = sys.argv[1], sys.argv[2]
    shot = sys.argv[3] if len(sys.argv) > 3 else None
    result = asyncio.run(expand_to_component(url, xpath, screenshot_path=shot))
    print(json.dumps(asdict(result), indent=2))
