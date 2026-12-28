#!/usr/bin/env python3
"""
Autonomous demo-video capture for the Patram Streamlit app.
Drives the live app with headless Chromium (Playwright), recording each
scene as a short webm clip with a STABLE filename. Assembled into the
final mp4 by make_video.sh.

Scenes are deterministic (seeded corpus) so the video is reproducible.
"""
import sys, json, shutil, logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
CLIPS = ROOT / "artifacts" / "clips"
CLIPS.mkdir(parents=True, exist_ok=True)
APP = "http://localhost:8501"

from playwright.sync_api import sync_playwright


def wait_ready(page):
    page.wait_for_timeout(4000)  # let the app bootstrap + load
    page.wait_for_timeout(1500)


def gen_corpus(page, wait=3500):
    try:
        page.get_by_role("button", name="Generate Corpus").click(timeout=6000)
        page.wait_for_timeout(wait)
    except Exception as e:
        log.warning(f"generate corpus: {e}")


def close_and_save(page, name):
    """Save the recorded webm to a stable filename."""
    video = page.video
    ctx = page.context
    ctx.close()
    src = video.path()
    dst = CLIPS / f"{name}.webm"
    if src and Path(src).exists():
        shutil.copy(src, dst)
    return dst


def scene_extract(browser):
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 800},
        record_video_dir=str(CLIPS),
        record_video_size={"width": 1280, "height": 800},
        device_scale_factor=1,
    )
    page = ctx.new_page()
    page.goto(APP)
    wait_ready(page)
    gen_corpus(page, 4000)
    try:
        page.get_by_role("button", name="Load sample").click(timeout=5000)
        page.wait_for_timeout(1500)
    except Exception as e:
        log.warning(f"load sample: {e}")
    try:
        page.get_by_role("button", name="Extract").click(timeout=5000)
        page.wait_for_timeout(6000)
    except Exception as e:
        log.warning(f"extract: {e}")
    page.screenshot(path=str(CLIPS / "s1_extract.png"))
    dst = close_and_save(page, "s1_extract")
    log.info(f"recorded {dst.name}")
    return dst


def scene_trust(browser):
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 800},
        record_video_dir=str(CLIPS),
        record_video_size={"width": 1280, "height": 800},
        device_scale_factor=1,
    )
    page = ctx.new_page()
    page.goto(APP)
    wait_ready(page)
    gen_corpus(page, 3000)
    try:
        page.get_by_role("button", name="Extract").click(timeout=5000)
        page.wait_for_timeout(4000)
        page.get_by_role("tab", name="Trust").click(timeout=5000)
        page.wait_for_timeout(3000)
    except Exception as e:
        log.warning(f"trust scene: {e}")
    page.screenshot(path=str(CLIPS / "s2_trust.png"))
    dst = close_and_save(page, "s2_trust")
    log.info(f"recorded {dst.name}")
    return dst


def scene_search(browser):
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 800},
        record_video_dir=str(CLIPS),
        record_video_size={"width": 1280, "height": 800},
        device_scale_factor=1,
    )
    page = ctx.new_page()
    page.goto(APP)
    wait_ready(page)
    gen_corpus(page, 3000)
    try:
        page.get_by_role("tab", name="Search").click(timeout=5000)
        page.wait_for_timeout(1500)
        page.get_by_placeholder("e.g., What's the total GST").fill(
            "Which invoice is from the seller with the largest grand total?"
        )
        page.get_by_role("button", name="Search").click(timeout=5000)
        page.wait_for_timeout(4000)
    except Exception as e:
        log.warning(f"search scene: {e}")
    page.screenshot(path=str(CLIPS / "s3_search.png"))
    dst = close_and_save(page, "s3_search")
    log.info(f"recorded {dst.name}")
    return dst


def scene_impact(browser):
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 800},
        record_video_dir=str(CLIPS),
        record_video_size={"width": 1280, "height": 800},
        device_scale_factor=1,
    )
    page = ctx.new_page()
    page.goto(APP)
    wait_ready(page)
    try:
        page.get_by_role("tab", name="Impact").click(timeout=5000)
        page.wait_for_timeout(2500)
    except Exception as e:
        log.warning(f"impact scene: {e}")
    page.screenshot(path=str(CLIPS / "s4_impact.png"))
    dst = close_and_save(page, "s4_impact")
    log.info(f"recorded {dst.name}")
    return dst


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for fn in (scene_extract, scene_trust, scene_search, scene_impact):
                try:
                    fn(browser)
                except Exception as e:
                    log.error(f"{fn.__name__} failed: {e}")
        finally:
            browser.close()
    print(json.dumps({"clips": [p.name for p in sorted(CLIPS.glob("s*.webm"))]}))


if __name__ == "__main__":
    main()
