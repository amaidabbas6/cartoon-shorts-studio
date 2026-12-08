"""Video generation back-ends.

* ReplicateProvider - real AI video (Kling, Veo, Hailuo, Seedance, Wan...) via
  one Replicate API token. No GPU needed on this PC.
* DemoProvider      - offline placeholder clip, to test the whole pipeline free.
"""
import base64
import json
import math
import mimetypes
import subprocess
import time

import requests
from PIL import Image, ImageDraw, ImageFont

from composer import FFMPEG, _font, TEXT_FONTS

# label, image-to-video model (if different), allowed durations, input builder
MODELS = {
    "kwaivgi/kling-v2.5-turbo-pro": {
        "label": "Kling 2.5 Turbo Pro  (best cartoon look, 5/10 s)",
        "durations": [5, 10],
        "build": lambda p, n, d, a, img: {
            "prompt": p, "negative_prompt": n, "duration": d, "aspect_ratio": a,
            **({"start_image": img} if img else {})},
    },
    "google/veo-3-fast": {
        "label": "Google Veo 3 Fast  (8 s, generates sound/voices)",
        "durations": [8],
        "build": lambda p, n, d, a, img: {
            "prompt": p, "negative_prompt": n, "aspect_ratio": a, "generate_audio": True,
            **({"image": img} if img else {})},
    },
    "minimax/hailuo-02": {
        "label": "MiniMax Hailuo 02  (6/10 s, 16:9 only)",
        "durations": [6, 10],
        "build": lambda p, n, d, a, img: {
            "prompt": p, "duration": d, "resolution": "768p", "prompt_optimizer": False,
            **({"first_frame_image": img} if img else {})},
    },
    "bytedance/seedance-1-lite": {
        "label": "Seedance 1 Lite  (cheap, 5/10 s)",
        "durations": [5, 10],
        "build": lambda p, n, d, a, img: {
            "prompt": p, "duration": d, "aspect_ratio": a, "resolution": "720p",
            **({"image": img} if img else {})},
    },
    "wan-video/wan-2.2-t2v-fast": {
        "label": "Wan 2.2 Fast  (cheapest, ~5 s)",
        "i2v": "wan-video/wan-2.2-i2v-fast",
        "durations": [5],
        "build": lambda p, n, d, a, img: {
            "prompt": p, "aspect_ratio": a, **({"image": img} if img else {})},
    },
}


def _data_uri(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"


class ReplicateProvider:
    API = "https://api.replicate.com/v1"

    def __init__(self, token, model, extra_input=None):
        if not token:
            raise ValueError("Replicate API token missing - add it in Settings.")
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {token}"
        self.model = model
        self.extra = extra_input or {}

    def generate(self, prompt, negative, duration, aspect, image_path, out_path, log):
        spec = MODELS.get(self.model)
        img = _data_uri(image_path) if image_path else None
        model = self.model
        if spec:
            allowed = spec["durations"]
            duration = min(allowed, key=lambda x: abs(x - duration))
            inp = spec["build"](prompt, negative, duration, aspect, img)
            if img and spec.get("i2v"):
                model = spec["i2v"]
        else:  # custom model id: send the common fields
            inp = {"prompt": prompt, "duration": duration, "aspect_ratio": aspect}
            if img:
                inp["image"] = img
        inp.update(self.extra)
        log(f"  sending to Replicate: {model} ({duration}s)")
        r = self.s.post(f"{self.API}/models/{model}/predictions",
                        json={"input": inp}, headers={"Prefer": "wait=5"}, timeout=120)
        if r.status_code >= 400:
            raise RuntimeError(f"Replicate error {r.status_code}: {r.text[:500]}")
        pred = r.json()
        started = time.time()
        while pred["status"] not in ("succeeded", "failed", "canceled"):
            time.sleep(4)
            pred = self.s.get(pred["urls"]["get"], timeout=60).json()
            log(f"  ...{pred['status']} ({int(time.time() - started)}s)", replace=True)
            if time.time() - started > 1800:
                raise TimeoutError("Generation took over 30 minutes")
        if pred["status"] != "succeeded":
            raise RuntimeError(f"Generation {pred['status']}: {pred.get('error')}")
        url = pred["output"]
        if isinstance(url, list):
            url = url[0]
        log("  downloading clip")
        with self.s.get(url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(1 << 16):
                    f.write(chunk)
        return out_path


class DemoProvider:
    """Draws a simple animated placeholder so you can test captions, layout,
    music and joining without spending API credit."""

    def generate(self, prompt, negative, duration, aspect, image_path, out_path, log):
        w, h = (1280, 720) if aspect == "16:9" else (720, 1280) if aspect == "9:16" else (960, 960)
        fps, n = 30, int(duration * 30)
        base = Image.open(image_path).convert("RGB").resize((w, h)) if image_path else None
        font = _font(TEXT_FONTS, 34)
        log(f"  drawing {duration}s demo clip")
        p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                              "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path],
                             stdin=subprocess.PIPE)
        for i in range(n):
            t = i / fps
            im = base.copy() if base else Image.new("RGB", (w, h), (int(120 + 60 * math.sin(t)), 90, 70))
            d = ImageDraw.Draw(im)
            for k in range(2):  # two bouncing "characters"
                cx = w * (0.35 + 0.3 * k) + 20 * math.sin(t * 2 + k)
                cy = h * 0.6 + 15 * math.sin(t * 4 + k * 2)
                r = h * 0.16
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(150, 95, 55))
                d.ellipse([cx - r * .5, cy - r * .3, cx - r * .1, cy + r * .1], fill="white")
                d.ellipse([cx + r * .1, cy - r * .3, cx + r * .5, cy + r * .1], fill="white")
            d.text((30, 30), "DEMO CLIP - " + prompt[:70], font=font, fill="white")
            p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("Demo clip encoding failed")
        return out_path


def make_provider(name, token=None, model=None, extra_json=""):
    if name == "demo":
        return DemoProvider()
    extra = json.loads(extra_json) if extra_json.strip() else {}
    return ReplicateProvider(token, model, extra)
