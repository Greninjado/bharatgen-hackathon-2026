#!/usr/bin/env python3
"""
Build the final demo video from recorded clips + narration.

Pipeline:
  1. PIL renders static title/outro cards and per-scene lower-thirds (PNG).
  2. ffmpeg overlays each lower-third onto its clip, mixes in the narration,
     normalizes to 1280x720 @ 30fps.
  3. Static cards become short mp4s with narration.
  4. All segments concatenated, with a global fade-in/out.

Output: artifacts/patram_demo.mp4
Re-run any time; it's deterministic.
"""
import subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent.parent
ART = ROOT / "artifacts"
CLIPS = ART / "clips"
AUD = ART / "audio"
OUT = ART / "patram_demo.mp4"

W, H, FPS = 1280, 720, 30
NAVY = (15, 23, 42)
BLUE = (102, 126, 234)
WHITE = (255, 255, 255)
GREY = (199, 210, 232)

FONT = "/System/Library/Fonts/Helvetica.ttc"


def load_font(size, bold=False):
    for f in ([FONT, "/System/Library/Fonts/Helvetica.ttc"] +
              (["/System/Library/Fonts/Helvetica.ttc"] if bold else [])):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    return ImageFont.load_default()


def text_size(draw, text, font):
    return draw.textbbox((0, 0), text, font=font)


def make_title_card():
    img = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(img)
    # accent bar
    d.rectangle([0, 0, W, 8], fill=BLUE)
    d.text((80, 240), "Patram", font=load_font(72), fill=WHITE)
    d.text((82, 330), "Automated GST Invoice Processing", font=load_font(30), fill=BLUE)
    d.text((82, 400), "Document AI  ·  Confidence Scoring  ·  RAG  ·  Cost Analysis",
           font=load_font(22), fill=GREY)
    d.text((82, 560), "BharatGen Patram Innovision Hackathon 2026 — Track 1",
           font=load_font(20), fill=GREY)
    return img


def make_outro_card():
    img = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 8, W, H], fill=BLUE)
    d.text((80, 250), "Paperwork on Autopilot.", font=load_font(56), fill=WHITE)
    d.text((82, 340), "Built for Bharat — from a ₹15K smartphone to an enterprise GPU.",
           font=load_font(28), fill=BLUE)
    d.text((82, 420), "Patram 1.5-7B · open weights · self-hosted · ₹0/doc",
           font=load_font(22), fill=GREY)
    return img


def make_lower(label, detail):
    """Semi-transparent bottom third with a scene label + one-line detail."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bar_h = 130
    d.rectangle([0, H - bar_h, W, H], fill=(15, 23, 42, 210))
    d.rectangle([0, H - bar_h, 6, H], fill=BLUE + (255,))
    d.text((40, H - bar_h + 34), label, font=load_font(34), fill=WHITE)
    d.text((40, H - bar_h + 82), detail, font=load_font(20), fill=GREY)
    return img


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def clip_to_segment(clip, lower_png, narr, out, dur=None):
    """Overlay lower-third onto the FULL clip + mix narration (video runs its
    natural length; narration fits inside, then holds). → 720p30 mp4."""
    cd = _dur(clip)
    filt = (
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x0F172A,fps={FPS},setsar=1[base];"
        f"[1:v]format=rgba[ov];"
        f"[base][ov]overlay=0:0[v];"
        f"[2:a]apad=whole_dur={cd:.1f}[a]"
    )
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(clip), "-i", str(lower_png), "-i", str(narr),
            "-filter_complex", filt,
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-crf", "20", "-c:a", "aac", "-b:a", "160k", str(out)]
    run(args)


def card_to_segment(card_png, narr, out, dur=None):
    if dur is None:
        dur = _dur(narr) + 0.8
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-loop", "1", "-t", str(dur), "-i", str(card_png),
         "-i", str(narr),
         "-vf", f"scale={W}:{H},fps={FPS},format=yuv420p",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)])


def _dur(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def main():
    print("Rendering overlays...")
    title = ART / "title_card.png"; make_title_card().save(title)
    outro = ART / "outro_card.png"; make_outro_card().save(outro)
    lowers = {
        "s1": (make_lower("Extract", "Invoice in → structured JSON out, every field scored").save(ART / "l1.png"), ART / "l1.png")[1],
        "s2": (make_lower("Trust", "Deterministic checks: GSTIN checksum + GST math").save(ART / "l2.png"), ART / "l2.png")[1],
        "s3": (make_lower("Search", "Ask across the whole corpus (ChromaDB RAG)").save(ART / "l3.png"), ART / "l3.png")[1],
        "s4": (make_lower("Impact", "Self-hosted cost & throughput model").save(ART / "l4.png"), ART / "l4.png")[1],
    }

    segs = ART / "segs"; segs.mkdir(exist_ok=True)
    print("Building segments...")
    card_to_segment(title, AUD / "title.aiff", segs / "0_title.mp4")
    clip_to_segment(CLIPS / "s1_extract.webm", lowers["s1"], AUD / "extract.aiff", segs / "1_extract.mp4")
    clip_to_segment(CLIPS / "s2_trust.webm", lowers["s2"], AUD / "trust.aiff", segs / "2_trust.mp4")
    clip_to_segment(CLIPS / "s3_search.webm", lowers["s3"], AUD / "search.aiff", segs / "3_search.mp4")
    clip_to_segment(CLIPS / "s4_impact.webm", lowers["s4"], AUD / "impact.aiff", segs / "4_impact.mp4")
    card_to_segment(outro, AUD / "outro.aiff", segs / "5_outro.mp4")

    # concat
    order = ["0_title", "1_extract", "2_trust", "3_search", "4_impact", "5_outro"]
    concfile = ART / "concat.txt"
    concfile.write_text("".join(f"file '{(segs / f'{s}.mp4').resolve()}'\n" for s in order))
    print("Concatenating...")
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "concat", "-safe", "0", "-i", str(concfile),
         "-c", "copy", str(OUT)])
    # global fade in/out
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(OUT),
         "-vf", f"fade=t=in:st=0:d=0.5,fade=t=out:st={_dur(OUT)-0.6:.1f}:d=0.6",
         "-af", f"afade=t=in:st=0:d=0.3,afade=t=out:st={_dur(OUT)-0.8:.1f}:d=0.8",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "19",
         "-c:a", "aac", "-b:a", "160k", str(OUT.with_suffix('.tmp.mp4'))])
    OUT.unlink()
    OUT.with_suffix('.tmp.mp4').rename(OUT)

    d = _dur(OUT)
    print(f"\n✅ Wrote {OUT}  ({d:.1f}s, {OUT.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
