"""
Phase 4 — Section Screenshots
==============================
Fix for "captures top-level ancestor instead of specific matched div":

Root cause: even with viewport-clip, if the XPath points to a div that
has overflow:hidden or gets its visual height from a CSS trick, the clip
rect is wrong. Also, Playwright's getBoundingClientRect can return 0
height for elements whose children are absolutely positioned.

Two-layer fix:
  1. Visual-height resolver: if element reports < min_height, walk UP
     the DOM to find the nearest ancestor that IS visually tall enough
     to represent what the user sees — but stop before body/html.
  2. Viewport-clip screenshot: page.screenshot(clip=...) captures the
     composited page at that rect — background images, CSS content, all.
"""

from __future__ import annotations
from pathlib import Path
from .phase3_rank import RankedSection


# ── JS: get element rect, with ancestor walk-up fallback ─────────────────────

_RESOLVE_RECT_JS = """
({ xpath, minHeight, maxAreaRatio }) => {
    // Resolve element from xpath
    const result = document.evaluate(
        xpath, document, null,
        XPathResult.FIRST_ORDERED_NODE_TYPE, null
    );
    const el = result.singleNodeValue;
    if (!el) return null;

    const sy = window.scrollY;
    const sx = window.scrollX;

    function rectOf(node) {
        const r = node.getBoundingClientRect();
        return {
            x:       Math.max(0, Math.round(r.left + sx)),
            y:       Math.max(0, Math.round(r.top  + sy)),
            width:   Math.round(r.width),
            height:  Math.round(r.height),
            tagName: node.tagName.toLowerCase(),
            id:      node.id || '',
            xpath:   xpath,  // return original xpath always
        };
    }

    const own = rectOf(el);

    // If the element has adequate visual height, screenshot it AS-IS. The
    // element Phase 3 chose IS the specific match — we must not enlarge it.
    if (own.height >= minHeight) return own;

    // Element is shorter than minHeight. Expand to the nearest tall-enough
    // ancestor, but NEVER to a page-level landmark and NEVER more than
    // maxAreaRatio× the element's own area. Without these caps a deep, short
    // match balloons all the way up into the whole top-level section — which is
    // exactly the bug where the wrong (top) section gets screenshotted.
    const STOP_TAGS = new Set(['BODY', 'HTML', 'MAIN']);
    const ownArea = Math.max(own.width * own.height, 1);
    let node = el.parentElement;
    while (node && !STOP_TAGS.has(node.tagName)) {
        const r    = node.getBoundingClientRect();
        const area = r.width * r.height;
        if (r.height >= minHeight && r.width > 100 && area <= ownArea * maxAreaRatio) {
            // Nearest substantial ancestor within the area cap — use its rect
            // but keep the original xpath so Phase 5 gets the right element.
            const nr = rectOf(node);
            nr.xpath        = xpath;   // preserve original match xpath
            nr.expandedFrom = node.tagName.toLowerCase() + (node.id ? '#'+node.id : '');
            return nr;
        }
        node = node.parentElement;
    }

    // No suitable ancestor within the area cap — keep the element's own (short)
    // bounds rather than grabbing an oversized parent.
    return own;
}
"""


async def screenshot_candidates(
    url: str,
    candidates: list[RankedSection],
    output_dir: str = "./output/candidates",
    viewport_width:  int = 1440,
    viewport_height: int = 900,
    min_height: int = 80,
    max_area_ratio: float = 6.0,
) -> list[RankedSection]:
    """Phase 4 entry point."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError("Playwright not installed.")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"[Phase 4] Screenshotting {len(candidates)} candidates")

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

        # Scroll the whole page top→bottom→top once. Many sites reveal content
        # with scroll-triggered animations (IntersectionObserver / AOS / framer
        # "whileInView"); with full_page=True we never scroll elements into view,
        # so without this pass those sections screenshot as blank/opacity-0
        # (e.g. the matched section came out near-black). This fires the reveals
        # and triggers any lazy-loaded images before we capture.
        await page.evaluate(
            """async () => {
                await new Promise(resolve => {
                    let y = 0;
                    const step = window.innerHeight;
                    const timer = setInterval(() => {
                        window.scrollTo(0, y);
                        y += step;
                        if (y >= document.body.scrollHeight) {
                            clearInterval(timer);
                            window.scrollTo(0, 0);
                            resolve();
                        }
                    }, 120);
                });
            }"""
        )
        await page.wait_for_timeout(600)

        # Measure AFTER the scroll pass — lazy content may have grown the page.
        page_dims = await page.evaluate(
            "() => ({ w: document.body.scrollWidth, h: document.body.scrollHeight })"
        )
        page_width, page_height = page_dims["w"], page_dims["h"]

        for i, ranked in enumerate(candidates):
            xpath    = ranked.section.xpath
            out_path = str(Path(output_dir) / f"candidate_{i+1:02d}.png")

            try:
                # ── resolve rect with ancestor walk-up ───────────────────────
                rect = await page.evaluate(_RESOLVE_RECT_JS, {"xpath": xpath, "minHeight": min_height, "maxAreaRatio": max_area_ratio})

                if rect is None:
                    print(f"  [{i+1}] xpath not found")
                    ranked.screenshot_path = None
                    continue

                expanded = rect.get("expandedFrom")
                if expanded:
                    print(f"  [{i+1}] element too small — expanded to ancestor <{expanded}>")

                # ── build clip (absolute page coordinates) ────────────────────
                x = max(0, rect["x"])
                y = max(0, rect["y"])
                w = rect["width"]
                h = rect["height"]

                # Last-resort floor: if STILL shorter than min_height, give it a
                # modest minimum height — NOT the full viewport. Expanding to
                # viewport_height grabbed ~900px of unrelated content below the
                # element, which is what made deep matches look like the top
                # section.
                if h < min_height:
                    h = min_height

                # Clamp to the page so the clip never falls outside the rendered
                # image (Playwright errors with "Clipped area … outside the
                # resulting image" otherwise).
                w = max(1, min(w, page_width  - x))
                h = max(1, min(h, page_height - y))

                clip = {"x": x, "y": y, "width": w, "height": h}

                # ── full-page clip screenshot ─────────────────────────────────
                # full_page=True renders the whole document, so the absolute
                # clip coordinates above are valid for elements at ANY scroll
                # depth. (full_page=False captures only the viewport, which made
                # every deep element's clip fall "outside the resulting image".)
                await page.screenshot(path=out_path, clip=clip, full_page=True)

                ranked.screenshot_path = out_path
                info = f"expanded←{expanded}" if expanded else "direct"
                print(f"  [{i+1}] ✓  {info}  ({x},{y})  {w}×{h}px")

            except Exception as e:
                print(f"  [{i+1}] error: {e}")
                ranked.screenshot_path = None

        await browser.close()

    taken = sum(1 for r in candidates if getattr(r, "screenshot_path", None))
    print(f"[Phase 4] {taken}/{len(candidates)} screenshots taken")
    return candidates
