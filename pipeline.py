# ============================
# Webtoons → Download images → Intelligent stitch panels → Export PDF
# → (PASS A) Fast context from PDF pages (downscaled + cached + type-normalized)
# → (PASS B) Caption stitched panels → Build final script using (context + panel image + caption)
# ============================
#
# Requirements:
#   pip install playwright requests pillow numpy pymupdf
#   playwright install chromium
#
# Ollama:
#   ollama serve
#   ollama pull llava
#   ollama pull llama3.2 (or any text model; script auto-resolves tags like :latest)
#
# Run:
#   $env:VLM_MODEL="llava"
#   $env:LLM_MODEL="llama3.2"
#   python pipeline.py --url "https://www.webtoons.com/en/...&episode_no=1"
#
# Speed knobs:
#   --context_zoom 1.5
#   --context_max_w 1400
#

import argparse
import base64
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import requests
from playwright.sync_api import sync_playwright
from PIL import Image, ImageChops, ImageStat

import fitz  # PyMuPDF


# -----------------------------
# Config
# -----------------------------
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
VLM_MODEL = os.environ.get("VLM_MODEL", "llava")        # vision model
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2")     # optional text-only smoothing model

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
)


# -----------------------------
# Utility
# -----------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def slugify(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    s = re.sub(r"[-\s]+", "-", s, flags=re.UNICODE)
    return s.strip("-") or "webtoon"

def extract_series_and_episode(url: str, fallback_title: str) -> Tuple[str, str]:
    m = re.search(r"webtoons\.com/en/[^/]+/([^/]+)/", url)
    series = m.group(1) if m else fallback_title
    series = slugify(series.replace("_", " "))

    ep = "0000"
    m2 = re.search(r"[?&]episode_no=(\d+)", url)
    if m2:
        ep = m2.group(1).zfill(4)

    return series, ep


# -----------------------------
# Ollama (OpenAI-compatible) client
# -----------------------------
def assert_ollama_up() -> None:
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    if r.status_code != 200:
        raise RuntimeError(
            f"Ollama not reachable at {OLLAMA_URL}. GET /api/tags returned {r.status_code}. "
            "Ensure Ollama is running: `ollama serve`"
        )

def resolve_model_name(requested: str) -> str:
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    r.raise_for_status()
    tags = r.json().get("models", [])
    installed = [m.get("name", "") for m in tags if m.get("name")]

    if requested in installed:
        return requested

    candidates = [f"{requested}:latest", f"{requested}:8b", f"{requested}:3b"]
    for c in candidates:
        if c in installed:
            print(f"[debug] resolved model '{requested}' -> '{c}'")
            return c

    pref = [m for m in installed if m.startswith(requested + ":")]
    if pref:
        print(f"[debug] resolved model '{requested}' -> '{pref[0]}'")
        return pref[0]

    raise RuntimeError(
        f"Model '{requested}' not found in Ollama.\n"
        f"Installed models: {installed}\n"
        f"Fix: run `ollama pull {requested}` or set env var to an installed name exactly."
    )

def ollama_chat(model: str, prompt: str, images: Optional[List[Path]] = None) -> str:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if images:
        for p in images:
            ext = p.suffix.lower()
            mime = "image/jpeg"
            if ext == ".png":
                mime = "image/png"
            elif ext in [".jpg", ".jpeg"]:
                mime = "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    payload = {"model": model, "messages": [{"role": "user", "content": content}], "stream": False}
    r = requests.post(f"{OLLAMA_URL}/v1/chat/completions", json=payload, timeout=300)
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama chat error {r.status_code}: {r.text[:2000]}")
    return r.json()["choices"][0]["message"]["content"]


# -----------------------------
# Model-output normalization (Fix #1)
# -----------------------------
def _as_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, list):
        parts = []
        for item in x:
            s = _as_str(item)
            if s:
                parts.append(s)
        return " ".join(parts).strip()
    return str(x).strip()

def _as_str_list(x) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        out = []
        for item in x:
            s = _as_str(item)
            if s:
                out.append(s)
        return out
    s = _as_str(x)
    return [s] if s else []

def _extract_json_from_model(raw: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# -----------------------------
# Webtoons download
# -----------------------------
@dataclass
class EpisodeDownloadResult:
    series_name: str
    chapter_number: str
    chapter_dir: Path
    panels_dir: Path
    panel_paths: List[Path]
    source_url: str

def fetch_episode_image_urls_with_playwright(url: str) -> Tuple[str, List[str], Dict[str, str]]:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()

        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_timeout(1500)

        title = page.title()

        page_height = page.evaluate("() => document.body.scrollHeight")
        steps = 30
        for i in range(steps):
            y = int((i + 1) * page_height / steps)
            page.evaluate("(y) => window.scrollTo(0, y)", y)
            page.wait_for_timeout(500)
            page_height = page.evaluate("() => document.body.scrollHeight")

        for _ in range(3):
            page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(700)

        candidates = page.eval_on_selector_all(
            "#_imageList img",
            """
            els => els.map(e =>
              e.getAttribute('data-url') ||
              e.getAttribute('data-src') ||
              e.getAttribute('data-original') ||
              e.src
            ).filter(Boolean)
            """
        )
        if not candidates:
            candidates = page.eval_on_selector_all(
                "img",
                """
                els => els.map(e =>
                  e.getAttribute('data-url') ||
                  e.getAttribute('data-src') ||
                  e.getAttribute('data-original') ||
                  e.src
                ).filter(Boolean)
                """
            )

        img_urls = dedupe_preserve_order([c for c in candidates if isinstance(c, str)])

        def looks_like_episode_image(u: str) -> bool:
            u2 = u.lower()
            if "webtoons" not in u2 and "pstatic" not in u2 and "phinf" not in u2:
                return False
            if any(bad in u2 for bad in ["sprite", "icon", "logo", "badge"]):
                return False
            if not (".jpg" in u2 or ".jpeg" in u2 or ".png" in u2 or "type=q" in u2 or "image" in u2):
                return False
            return True

        img_urls = [u for u in img_urls if looks_like_episode_image(u)]

        cookies = context.cookies()
        cookie_header = "; ".join([f"{c['name']}={c['value']}" for c in cookies])
        headers = {"Cookie": cookie_header} if cookie_header else {}

        browser.close()

    if not img_urls:
        raise RuntimeError("No episode image URLs found. Webtoons layout may have changed for this page.")

    print(f"[debug] extracted {len(img_urls)} image URLs")
    print("[debug] first 5 urls:", img_urls[:5])
    return title, img_urls, headers

def download_images(img_urls: List[str], out_dir: Path, extra_headers: Optional[Dict[str, str]] = None) -> List[Path]:
    ensure_dir(out_dir)
    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Referer": "https://www.webtoons.com/",
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    })
    if extra_headers:
        session.headers.update(extra_headers)

    paths: List[Path] = []
    for i, u in enumerate(img_urls, start=1):
        ext = ".jpg"
        if ".png" in u.lower():
            ext = ".png"
        fp = out_dir / f"{i:03d}{ext}"

        if fp.exists() and fp.stat().st_size > 10_000:
            paths.append(fp)
            continue

        r = session.get(u, timeout=40)
        r.raise_for_status()
        fp.write_bytes(r.content)
        paths.append(fp)
        time.sleep(0.05)

    return paths

def download_webtoon_episode(url: str, output_root: Path) -> EpisodeDownloadResult:
    title, img_urls, cookie_headers = fetch_episode_image_urls_with_playwright(url)
    series, chapter = extract_series_and_episode(url, fallback_title=title)

    chapter_dir = output_root / series / chapter
    panels_dir = chapter_dir / "panels"
    ensure_dir(panels_dir)

    panel_paths = download_images(img_urls, panels_dir, extra_headers=cookie_headers)

    return EpisodeDownloadResult(
        series_name=series,
        chapter_number=chapter,
        chapter_dir=chapter_dir,
        panels_dir=panels_dir,
        panel_paths=panel_paths,
        source_url=url,
    )


# -----------------------------
# Intelligent stitching
# -----------------------------
def trim_whitespace(img: Image.Image, bg_thresh: int = 245, margin: int = 6) -> Image.Image:
    rgb = img.convert("RGB")
    r, g, b = rgb.split()

    mask = ImageChops.lighter(
        ImageChops.lighter(
            r.point(lambda p: 255 if p < bg_thresh else 0),
            g.point(lambda p: 255 if p < bg_thresh else 0),
        ),
        b.point(lambda p: 255 if p < bg_thresh else 0),
    )

    bbox = mask.getbbox()
    if not bbox:
        return rgb

    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(rgb.size[0], x1 + margin)
    y1 = min(rgb.size[1], y1 + margin)
    return rgb.crop((x0, y0, x1, y1))

def blank_score_edge(img: Image.Image, where: str, band_px: int = 24) -> float:
    img = img.convert("RGB")
    w, h = img.size
    band_px = max(8, min(band_px, h))
    crop = img.crop((0, 0, w, band_px)) if where == "top" else img.crop((0, h - band_px, w, h))
    stat = ImageStat.Stat(crop)
    mean = sum(stat.mean) / 3.0
    var = sum(stat.var) / 3.0
    bright = min(1.0, max(0.0, (mean - 200) / 55))
    flat = 1.0 - min(1.0, var / 1200.0)
    return 0.65 * bright + 0.35 * flat

def edge_similarity(a: Image.Image, b: Image.Image, strip_px: int = 64) -> float:
    a = a.convert("L")
    b = b.convert("L")
    wa, ha = a.size
    wb, hb = b.size
    w = min(wa, wb)
    strip_px = max(16, strip_px)

    a_strip = a.crop((0, ha - strip_px, w, ha))
    b_strip = b.crop((0, 0, w, strip_px))

    a_small = a_strip.resize((256, 64))
    b_small = b_strip.resize((256, 64))

    aa = np.asarray(a_small, dtype=np.float32)
    bb = np.asarray(b_small, dtype=np.float32)

    mad = float(np.mean(np.abs(aa - bb)))
    sim = 1.0 - (mad / 255.0)
    return float(max(0.0, min(1.0, sim)))

def stitch_vertical(images: List[Image.Image]) -> Image.Image:
    imgs = [im.convert("RGB") for im in images]
    w = max(im.size[0] for im in imgs)
    h = sum(im.size[1] for im in imgs)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    y = 0
    for im in imgs:
        canvas.paste(im, (0, y))
        y += im.size[1]
    return canvas

def intelligent_group_raw_images(
    raw_paths: List[Path],
    bg_thresh: int = 245,
    gutter_thresh: float = 0.74,
    continuation_sim_thresh: float = 0.80,
) -> List[List[Path]]:
    if not raw_paths:
        return []
    groups: List[List[Path]] = []
    current = [raw_paths[0]]

    prev = trim_whitespace(Image.open(raw_paths[0]), bg_thresh=bg_thresh)
    prev_bottom_blank = blank_score_edge(prev, "bottom")
    prev_w = prev.size[0]

    for p in raw_paths[1:]:
        im = trim_whitespace(Image.open(p), bg_thresh=bg_thresh)
        top_blank = blank_score_edge(im, "top")
        widths_match = (im.size[0] == prev_w)

        gutter = widths_match and (prev_bottom_blank >= gutter_thresh) and (top_blank >= gutter_thresh)
        sim = edge_similarity(prev, im) if widths_match else 0.0

        if gutter:
            groups.append(current)
            current = [p]
        else:
            if sim >= continuation_sim_thresh:
                current.append(p)
            else:
                groups.append(current)
                current = [p]

        prev = im
        prev_bottom_blank = blank_score_edge(prev, "bottom")
        prev_w = prev.size[0]

    groups.append(current)
    return groups

def build_stitched_panels(raw_paths: List[Path], chapter_dir: Path) -> List[Path]:
    out_dir = chapter_dir / "stitched_panels"
    ensure_dir(out_dir)

    groups = intelligent_group_raw_images(raw_paths)
    print(f"[debug] stitched grouping: {len(raw_paths)} raw images -> {len(groups)} stitched panels")

    stitched_paths: List[Path] = []
    for i, group in enumerate(groups, start=1):
        out_path = out_dir / f"{i:04d}.jpg"
        if out_path.exists() and out_path.stat().st_size > 20_000:
            stitched_paths.append(out_path)
            continue

        imgs: List[Image.Image] = []
        try:
            for p in group:
                imgs.append(trim_whitespace(Image.open(p)))
            stitched = stitch_vertical(imgs)
            stitched = trim_whitespace(stitched)
            stitched.save(out_path, quality=95)
        finally:
            for im in imgs:
                try:
                    im.close()
                except Exception:
                    pass

        stitched_paths.append(out_path)

    return stitched_paths


# -----------------------------
# Export to PDF
# -----------------------------
def export_panels_to_pdf(panel_paths: List[Path], pdf_path: Path, page_w_px: int = 1800, margin_px: int = 40) -> None:
    images: List[Image.Image] = []
    try:
        for p in panel_paths:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            if w > page_w_px:
                scale = page_w_px / w
                im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

            w2, h2 = im.size
            canvas = Image.new("RGB", (w2 + margin_px * 2, h2 + margin_px * 2), (255, 255, 255))
            canvas.paste(im, (margin_px, margin_px))
            images.append(canvas)
            try:
                im.close()
            except Exception:
                pass

        if not images:
            raise RuntimeError("No panels to export to PDF.")

        ensure_dir(pdf_path.parent)
        first, rest = images[0], images[1:]
        first.save(pdf_path, save_all=True, append_images=rest)
    finally:
        for im in images:
            try:
                im.close()
            except Exception:
                pass


# -----------------------------
# Speed Update (Fix #2): Downscaled context pages + caching
# -----------------------------
def render_pdf_to_images(pdf_path: Path, out_dir: Path, zoom: float = 1.5) -> List[Path]:
    ensure_dir(out_dir)
    doc = fitz.open(str(pdf_path))
    out_paths: List[Path] = []
    mat = fitz.Matrix(zoom, zoom)
    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = out_dir / f"pdf_page_{i+1:03d}.png"
        pix.save(str(out_path))
        out_paths.append(out_path)
    doc.close()
    return out_paths

def downscale_for_context(img_path: Path, out_path: Path, max_w: int = 1400, quality: int = 85) -> Path:
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if w > max_w:
        scale = max_w / w
        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    ensure_dir(out_path.parent)
    im.save(out_path, quality=quality)
    im.close()
    return out_path


# -----------------------------
# PASS A: Extract context from PDF pages (fast + cached + normalized)
# -----------------------------
def extract_context_from_pdf_pages(pdf_page_images: List[Path], chapter_dir: Path) -> Dict[str, Any]:
    """
    Analyzes the entire PDF (page-by-page) FIRST and builds a context memory JSON.
    Speed features:
      - Per-page cache in context_pages/page_###.json
      - Uses downscaled context images (callsite provides them)
    Robustness:
      - Normalizes model output types (strings vs lists)
    """
    context_path = chapter_dir / "context_memory.json"
    pages_cache_dir = chapter_dir / "context_pages"
    ensure_dir(pages_cache_dir)

    if context_path.exists():
        return json.loads(context_path.read_text(encoding="utf-8"))

    memory: Dict[str, Any] = {
        "characters": {},
        "groups": {},
        "places": {},
        "terms": {},
        "quotes": [],
        "chapter_outline": []
    }

    total = len(pdf_page_images)
    for idx, img_path in enumerate(pdf_page_images, start=1):
        page_cache = pages_cache_dir / f"page_{idx:03d}.json"

        if page_cache.exists():
            try:
                page_data = json.loads(page_cache.read_text(encoding="utf-8"))
            except Exception:
                page_data = None
        else:
            page_data = None

        if not page_data:
            prompt = f"""
You are analyzing a COMIC CHAPTER PAGE image (page {idx}).
This is NOT a dataset. Do NOT talk about datasets, metadata, art styles, themes, or analysis.

TASK:
1) Read and copy any visible text EXACTLY (speech bubbles, captions, signs, UI).
2) Extract any NAMES (character names, party names, place names) ONLY if written in the image text.
3) Give a short literal summary of what is visible on this page (1–2 sentences) AS A SINGLE STRING.

RULES:
- Only literal observations. No interpretation. No "could/might/seems".
- Do NOT invent names.
- Output JSON only.

Return JSON:
{{
  "page_index": {idx},
  "quotes": ["exact text line 1", "exact text line 2"],
  "names": ["Name1", "Name2"],
  "groups": ["Group1"],
  "places": ["Place1"],
  "terms": ["Any special term written"],
  "page_summary": "A single string with 1–2 literal sentences."
}}
"""
            raw = ollama_chat(VLM_MODEL, prompt, images=[img_path]).strip()
            page_data = _extract_json_from_model(raw) or {"page_index": idx}

            # Normalize types (prevents .strip crash)
            page_data["quotes"] = _as_str_list(page_data.get("quotes"))
            page_data["names"] = _as_str_list(page_data.get("names"))
            page_data["groups"] = _as_str_list(page_data.get("groups"))
            page_data["places"] = _as_str_list(page_data.get("places"))
            page_data["terms"] = _as_str_list(page_data.get("terms"))
            page_data["page_summary"] = _as_str(page_data.get("page_summary"))

            page_cache.write_text(json.dumps(page_data, indent=2, ensure_ascii=False), encoding="utf-8")

        # Merge into memory
        for q in _as_str_list(page_data.get("quotes")):
            if q and q not in memory["quotes"]:
                memory["quotes"].append(q)

        for name in _as_str_list(page_data.get("names")):
            memory["characters"].setdefault(name, {"count": 0, "evidence": []})
            memory["characters"][name]["count"] += 1
            if len(memory["characters"][name]["evidence"]) < 5 and memory["quotes"]:
                memory["characters"][name]["evidence"].append(memory["quotes"][-1])

        for key, bucket in [("groups", "groups"), ("places", "places"), ("terms", "terms")]:
            for item in _as_str_list(page_data.get(key)):
                memory[bucket].setdefault(item, {"count": 0, "evidence": []})
                memory[bucket][item]["count"] += 1
                if len(memory[bucket][item]["evidence"]) < 3 and memory["quotes"]:
                    memory[bucket][item]["evidence"].append(memory["quotes"][-1])

        summ = _as_str(page_data.get("page_summary"))
        if summ:
            memory["chapter_outline"].append({"page": idx, "summary": summ})

        print(f"[context] page {idx}/{total}")

    context_path.write_text(json.dumps(memory, indent=2, ensure_ascii=False), encoding="utf-8")
    return memory


# -----------------------------
# PASS B1: Caption stitched panels (literal JSON)
# -----------------------------
def describe_panel(panel_path: Path, panel_index: int) -> Dict[str, Any]:
    prompt = f"""
You are describing ONE continuous comic panel image (it may be vertically stitched from multiple slices).

IMPORTANT RULES:
- Describe ONLY what is directly visible.
- Do NOT interpret, do NOT guess meaning, do NOT add symbolism.
- Do NOT say: dataset, metadata, collage, themes, storyline, artistic style, represents, could, might, seems, possibly.
- Use simple literal observations (colors, objects, actions).
- Copy any readable text EXACTLY.

TEXT RULE:
- If there is readable text anywhere (speech bubbles, captions, signs, UI), copy it EXACTLY into text_in_panel.
- If parts are unclear, write your best transcription and wrap unclear text in [ ? ].

Return JSON ONLY with this schema:

{{
  "panel_index": {panel_index},
  "scene_description": "2–4 short literal sentences (example: 'Blue sky with clouds. A man faces left.')",
  "characters": [
    {{
      "label": "Name if written in image, otherwise a simple label like Man/Woman/Boy/Girl",
      "count": 1,
      "visible_details": "short literal details (hair/clothes/item) if visible",
      "confidence": 0.0-1.0
    }}
  ],
  "setting": "short literal setting if visible (street, room, forest) else empty",
  "visible_objects": ["3-10 literal nouns like 'sword', 'helmet', 'house', 'clouds'"],
  "text_in_panel": "exact readable text or empty"
}}

Output valid JSON only.
"""
    raw = ollama_chat(VLM_MODEL, prompt, images=[panel_path]).strip()
    data = _extract_json_from_model(raw)
    if not data:
        return {
            "panel_index": panel_index,
            "scene_description": raw[:500],
            "characters": [],
            "setting": "",
            "visible_objects": [],
            "text_in_panel": "",
        }

    # Normalize some fields defensively
    data["scene_description"] = _as_str(data.get("scene_description"))
    data["setting"] = _as_str(data.get("setting"))
    data["text_in_panel"] = _as_str(data.get("text_in_panel"))
    if not isinstance(data.get("visible_objects"), list):
        data["visible_objects"] = _as_str_list(data.get("visible_objects"))
    return data

def describe_all_panels(panel_paths: List[Path], chapter_dir: Path) -> List[Dict[str, Any]]:
    captions_dir = chapter_dir / "captions"
    ensure_dir(captions_dir)

    results: List[Dict[str, Any]] = []
    total = len(panel_paths)

    for idx, p in enumerate(panel_paths, start=1):
        out_file = captions_dir / f"{idx:05d}.json"
        if out_file.exists():
            try:
                results.append(json.loads(out_file.read_text(encoding="utf-8")))
                print(f"[caption] {idx}/{total} (cached)")
                continue
            except Exception:
                pass

        meta = describe_panel(p, idx)
        out_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(meta)
        print(f"[caption] {idx}/{total} -> {out_file}")

    return results


# -----------------------------
# PASS B2: Script generation (context + image + caption)
# -----------------------------
def script_from_context_and_panels(
    stitched_panel_paths: List[Path],
    captions: List[Dict[str, Any]],
    context: Dict[str, Any],
    chapter_dir: Path,
) -> Path:
    script_lines: List[str] = []

    context_compact = {
        "characters": sorted(context.get("characters", {}).keys()),
        "groups": sorted(context.get("groups", {}).keys()),
        "places": sorted(context.get("places", {}).keys()),
        "terms": sorted(context.get("terms", {}).keys()),
        "quotes_sample": (context.get("quotes", [])[:30]),
        "outline": (context.get("chapter_outline", [])[:80]),
    }

    for i, panel_path in enumerate(stitched_panel_paths, start=1):
        cap = captions[i - 1] if i - 1 < len(captions) else {}

        prompt = f"""
You are writing voiceover narration for a comic chapter.

ABSOLUTE RULES:
- PASS A (full PDF) context is provided below. Use it for consistent names/terms.
- This is NOT a dataset. Do NOT mention dataset/metadata/art style/themes/analysis.
- Use ONLY what is visible + what is written + the provided context memory.
- If a character name appears in text, use it. Otherwise use a generic label.
- If there is text in the panel, you may include it verbatim (or lightly censor with asterisks), but do not invent new text.
- Do NOT add interpretation or meaning.

OUTPUT:
Write 1–3 short sentences for THIS panel only. Plain text only.

GLOBAL CONTEXT (from full PDF analysis):
{json.dumps(context_compact, ensure_ascii=False)}

PANEL CAPTION JSON:
{json.dumps(cap, ensure_ascii=False)}
"""
        out = ollama_chat(VLM_MODEL, prompt, images=[panel_path]).strip()
        out = re.sub(r"(?i).*?\b(dataset|metadata|art style|themes?|analysis)\b.*", "", out).strip()
        if out:
            script_lines.append(out)
        print(f"[script] {i}/{len(stitched_panel_paths)}")

    script_path = chapter_dir / "script.txt"
    script_path.write_text("\n\n".join(script_lines) + "\n", encoding="utf-8")
    return script_path


# -----------------------------
# Optional: Smooth script (text-only)
# -----------------------------
def smooth_script_with_llm(script_path: Path, chapter_dir: Path) -> Path:
    txt = script_path.read_text(encoding="utf-8")
    prompt = f"""
Rewrite this voiceover script to improve flow and clarity.

RULES:
- Do NOT add any new facts, names, or events.
- Do NOT mention dataset/metadata/art style/themes/analysis.
- Keep it short and punchy.

SCRIPT:
{txt}
"""
    out = ollama_chat(LLM_MODEL, prompt).strip()
    out_path = chapter_dir / "script_smoothed.txt"
    out_path.write_text(out + "\n", encoding="utf-8")
    return out_path


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Webtoons episode URL")
    ap.add_argument("--out", default="output", help="Output root folder")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of RAW images for testing (0 = no limit)")
    ap.add_argument("--no_smooth", action="store_true", help="Skip optional script smoothing step")

    # Speed options for context gathering
    ap.add_argument("--context_zoom", type=float, default=1.5, help="PDF render zoom for context pages (lower=faster)")
    ap.add_argument("--context_max_w", type=int, default=1400, help="Downscale PDF page images to this width for context")
    args = ap.parse_args()

    # Ollama checks + model resolution
    assert_ollama_up()
    global VLM_MODEL, LLM_MODEL
    VLM_MODEL = resolve_model_name(VLM_MODEL)
    LLM_MODEL = resolve_model_name(LLM_MODEL)

    output_root = Path(args.out)

    # 1) Download
    episode = download_webtoon_episode(args.url, output_root)
    print(f"[downloaded] {len(episode.panel_paths)} images")
    print(f"Series: {episode.series_name} | Chapter: {episode.chapter_number}")
    print(f"Panels: {episode.panels_dir}")

    raw_paths = episode.panel_paths
    if args.limit and args.limit > 0:
        raw_paths = raw_paths[:args.limit]
        print(f"[debug] limiting to first {len(raw_paths)} RAW images")

    # 2) Intelligent stitch
    stitched_panel_paths = build_stitched_panels(raw_paths, episode.chapter_dir)

    # 3) Export PDF
    pdf_path = episode.chapter_dir / "chapter.pdf"
    export_panels_to_pdf(stitched_panel_paths, pdf_path)
    print(f"[debug] exported pdf: {pdf_path}")

    # 4) PASS A: Render PDF pages + downscale for faster context extraction
    pdf_pages_dir = episode.chapter_dir / "pdf_pages"
    pdf_page_images = render_pdf_to_images(pdf_path, pdf_pages_dir, zoom=args.context_zoom)

    pdf_pages_ctx_dir = episode.chapter_dir / "pdf_pages_ctx"
    ensure_dir(pdf_pages_ctx_dir)
    pdf_page_images_ctx: List[Path] = []
    for p in pdf_page_images:
        pdf_page_images_ctx.append(
            downscale_for_context(p, pdf_pages_ctx_dir / p.name, max_w=args.context_max_w)
        )

    context = extract_context_from_pdf_pages(pdf_page_images_ctx, episode.chapter_dir)
    print(f"[debug] context: {len(context.get('characters', {}))} names, {len(context.get('quotes', []))} quotes")

    # Quick vision test
    try:
        test_out = ollama_chat(
            VLM_MODEL,
            "Describe ONLY what is visible. Copy any readable text exactly.",
            images=[stitched_panel_paths[0]]
        )
        print("[debug] vision test ok:", test_out[:220])
    except Exception as e:
        raise RuntimeError(
            "Vision call failed. Ensure VLM_MODEL is a vision model (e.g. llava) and supports images.\n"
            f"Error: {e}"
        )

    # 5) PASS B1: Caption stitched panels
    captions = describe_all_panels(stitched_panel_paths, episode.chapter_dir)

    # 6) PASS B2: Build script using context + images + captions
    script_path = script_from_context_and_panels(stitched_panel_paths, captions, context, episode.chapter_dir)
    print("Script:", script_path)

    # 7) Optional smoothing
    if not args.no_smooth:
        smoothed = smooth_script_with_llm(script_path, episode.chapter_dir)
        print("Smoothed Script:", smoothed)

    print("\nDONE")
    print("Stitched panels:", episode.chapter_dir / "stitched_panels")
    print("Captions:", episode.chapter_dir / "captions")
    print("PDF:", pdf_path)
    print("Context:", episode.chapter_dir / "context_memory.json")
    print("Context pages cache:", episode.chapter_dir / "context_pages")


if __name__ == "__main__":
    main()
