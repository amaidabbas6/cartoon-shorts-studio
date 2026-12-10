"""Find and remove the watermarks that AI video sites (Kling, Hailuo, ...) put on clips.

How it finds them: a watermark sits in exactly the same place in every frame, while
the cartoon moves. So the app looks at frames from the whole clip and keeps only the
sharp edges that are there in *every* frame. Those are the watermarks. It only keeps
spots near the edges of the picture, where sites put them, so a still background in
the middle is never touched.

Two ways to remove them:
  remove - takes off only the logo's own pixels: its letter strokes plus a 2-pixel
           edge (where video compression leaves a faint shadow), about 5-7 pixels wide.
           Those are filled in from the picture right beside them; everything else,
           even inside the logo's box, stays exactly as it was, so there is no blur.
  zoom   - zoom in just enough that the spots are outside the picture. Perfectly clean,
           but loses a little of the picture's edges.
"""
import re
import subprocess

import numpy as np

import imageio_ffmpeg
from PIL import Image, ImageChops, ImageFilter

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SAMPLE_W = 640          # frames are studied at this width
FRAMES = 30             # frames sampled across the clip
EDGE = 22               # how sharp an edge must be in every frame (0-255)
CELL = 8                # spots are grouped on a grid of this many pixels
BAND = 0.25             # spots must be within this share of the picture from an edge
MAX_AREA = 0.04         # a single spot bigger than this share of the picture isn't a watermark


def _frames(src, duration, w, h):
    fps = max(0.5, FRAMES / max(duration, 0.5))
    p = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-vf", f"fps={fps:.3f},scale={w}:{h},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True)
    size = w * h
    return [Image.frombytes("L", (w, h), p.stdout[i * size:(i + 1) * size]) for i in range(len(p.stdout) // size)]


def detect(src, width, height, duration):
    """Return the watermark spots as (x, y, w, h) boxes in the clip's own pixels."""
    sw = SAMPLE_W
    sh = max(2, round(sw * height / width / 2) * 2)
    frames = _frames(src, duration, sw, sh)
    if len(frames) < 4:                 # too short to tell moving from still
        return []
    still = None
    for f in frames:                    # keep only edges present in every frame
        e = f.filter(ImageFilter.FIND_EDGES)
        still = e if still is None else ImageChops.darker(still, e)
    px = still.load()

    # mark grid cells with enough steady edge pixels (ignoring the outer 3 px, where
    # the edge filter always fires)
    cols, rows = sw // CELL, sh // CELL
    on = set()
    for cy in range(rows):
        for cx in range(cols):
            n = 0
            for y in range(max(3, cy * CELL), min(sh - 3, (cy + 1) * CELL)):
                for x in range(max(3, cx * CELL), min(sw - 3, (cx + 1) * CELL)):
                    if px[x, y] >= EDGE:
                        n += 1
            if n >= 3:
                on.add((cx, cy))

    # join touching cells (with a one-cell gap allowed, so letters join into words)
    boxes, seen = [], set()
    for start in on:
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            cx, cy = stack.pop()
            group.append((cx, cy))
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-1, 0, 1):
                    nb = (cx + dx, cy + dy)
                    if nb in on and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        x0 = min(c[0] for c in group) * CELL
        y0 = min(c[1] for c in group) * CELL
        x1 = (max(c[0] for c in group) + 1) * CELL
        y1 = (max(c[1] for c in group) + 1) * CELL
        boxes.append((x0, y0, x1, y1, len(group)))

    found = []
    for x0, y0, x1, y1, cells in boxes:
        bw, bh = x1 - x0, y1 - y0
        if cells < 2 or bw * bh > MAX_AREA * sw * sh:
            continue
        if bw > 7 * bh or bh > 7 * bw:       # a long thin strip is the edge of black bars, not a logo
            continue
        near_edge = (y0 < BAND * sh or y1 > (1 - BAND) * sh or x0 < BAND * sw * 0.6 or x1 > (1 - BAND * 0.6) * sw)
        if not near_edge:
            continue
        k = width / sw                       # back to the clip's own pixels, with a margin
        m = 4
        bx, by = max(1, int(x0 * k) - m), max(1, int(y0 * k) - m)
        bx2, by2 = min(width - 2, int(x1 * k) + m), min(height - 2, int(y1 * k) + m)
        if bx2 - bx > 4 and by2 - by > 4:
            found.append((bx, by, bx2 - bx, by2 - by))
    return found


def blur_filter(boxes):
    """ffmpeg filters that fill each spot in from its surroundings."""
    return ",".join(f"delogo=x={x}:y={y}:w={w}:h={h}" for x, y, w, h in boxes)


def zoom_filter(boxes, width, height):
    """ffmpeg filters that zoom in (same shape) just past every spot, or None if that
    would need more than 35% zoom."""
    def clear(x0, y0, cw, ch):
        return all(bx + bw <= x0 or bx >= x0 + cw or by + bh <= y0 or by >= y0 + ch for bx, by, bw, bh in boxes)

    for step in range(0, 36):
        z = 1 + step / 100
        cw, ch = int(width / z) // 2 * 2, int(height / z) // 2 * 2
        best = None
        for fx in (0.5, 0, 1, 0.25, 0.75):          # prefer a centred crop
            for fy in (0.5, 0, 1, 0.25, 0.75):
                x0, y0 = int((width - cw) * fx), int((height - ch) * fy)
                if clear(x0, y0, cw, ch):
                    best = (x0, y0)
                    break
            if best:
                break
        if best:
            return None if step == 0 else f"crop={cw}:{ch}:{best[0]}:{best[1]},scale={width}:{height}"
    return None


# ---------------------------------------------------------------- removal
# Works on the video's own format (yuv420p): brightness (Y) for every pixel, colour (U, V)
# for every 2x2 block, so nothing is converted or softened on the way.
EDGE_PX = 2        # also take this many pixels around each stroke (compression shadows)


def _planes(src, w, h, vf=""):
    """Yield the clip's frames as (Y, U, V) uint8 arrays, one frame at a time."""
    cw, ch = (w + 1) // 2, (h + 1) // 2
    cmd = [FFMPEG, "-v", "error", "-i", src]
    if vf:
        cmd += ["-vf", vf]
    p = subprocess.Popen(cmd + ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ys, cs = w * h, cw * ch
    try:
        while True:
            buf = p.stdout.read(ys + 2 * cs)
            if len(buf) < ys + 2 * cs:
                break
            a = np.frombuffer(buf, np.uint8)
            yield (a[:ys].reshape(h, w), a[ys:ys + cs].reshape(ch, cw), a[ys + cs:].reshape(ch, cw))
    finally:
        p.stdout.close()
        p.wait()


def _grow(mask, r):
    """Grow a True/False mask by r pixels in every direction."""
    out = mask.copy()
    for _ in range(r):
        m = out.copy()
        m[1:] |= out[:-1]; m[:-1] |= out[1:]
        m[:, 1:] |= out[:, :-1]; m[:, :-1] |= out[:, 1:]
        out = m
    return out


def _even(box, w, h):
    """Widen a box to even edges so it lines up with the 2x2 colour blocks."""
    x, y, bw, bh = box
    x0, y0 = x // 2 * 2, y // 2 * 2
    x1, y1 = min(w, (x + bw + 1) // 2 * 2), min(h, (y + bh + 1) // 2 * 2)
    return x0, y0, x1 - x0, y1 - y0


def _half(mask):
    """True for each 2x2 colour block that touches the mask."""
    h, w = mask.shape
    m = np.pad(mask, ((0, h % 2), (0, w % 2)))
    return m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2).any(axis=(1, 3))


def measure(src, w, h, duration, boxes):
    """Find exactly which pixels of each spot belong to the logo.
    Returns [(box, mask)], mask True where a logo pixel is."""
    rough = blur_filter(boxes)   # delogo wants the boxes as found (off the frame edge)
    boxes = [_even(b, w, h) for b in boxes]
    fps = f"fps={min(8.0, max(1.0, 40 / max(duration, 0.5))):.3f}"
    seen = [[] for _ in boxes]
    guess = [[] for _ in boxes]  # the picture without the logo, roughly (blended in)
    for store, vf in ((seen, fps), (guess, rough + "," + fps)):
        for Y, U, V in _planes(src, w, h, vf):
            for k, (x, y, bw, bh) in enumerate(boxes):
                store[k].append(Y[y:y + bh, x:x + bw].astype(np.float32))

    out = []
    for k, box in enumerate(boxes):
        n = min(len(seen[k]), len(guess[k]))
        if n < 4:
            continue
        I, B = np.stack(seen[k][:n]), np.stack(guess[k][:n])
        # the logo is on or right beside an edge that never moves...
        grad = np.zeros_like(I)
        grad[:, :, 1:] = np.abs(np.diff(I, axis=2))
        grad[:, 1:, :] = np.maximum(grad[:, 1:, :], np.abs(np.diff(I, axis=1)))
        near = _grow(grad.min(axis=0) >= 14, 2)
        # ...and, frame after frame, it is brighter (or darker) than the picture around it
        light = np.median((I - B)[:, near]) >= 0
        c = 255.0 if light else 0.0
        room = (c - B) if light else B
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = (I - B) / np.where(room > 30, room, 1) * (1 if light else -1)
            strength = np.nanmedian(np.where(room > 30, ratio, np.nan), axis=0)
        strength = np.nan_to_num(strength, nan=1.0)
        mask = _grow(near & (strength > 0.08), EDGE_PX)
        if mask.any():
            out.append((box, mask))
    return out


def _fill(img, known):
    """Fill unknown pixels from their known neighbours, working inwards a ring at a time."""
    img, known = img.copy(), known.copy()
    h, w = known.shape
    for _ in range(40):
        if known.all():
            break
        v = np.zeros((h + 2, w + 2), np.float32)
        c = np.zeros((h + 2, w + 2), np.float32)
        v[1:-1, 1:-1] = img * known
        c[1:-1, 1:-1] = known
        tot = np.zeros((h, w), np.float32)
        cnt = np.zeros((h, w), np.float32)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy != 1 or dx != 1:
                    tot += v[dy:dy + h, dx:dx + w]
                    cnt += c[dy:dy + h, dx:dx + w]
        new = ~known & (cnt > 0)
        if not new.any():
            break
        img[new] = tot[new] / cnt[new]
        known |= new
    return img


def _fps(src):
    p = subprocess.run([FFMPEG, "-hide_banner", "-i", src], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"Video:.*?([\d.]+) (?:fps|tbr)", p.stderr)
    return m.group(1) if m else "30"


def remove(src, dst, w, h, logos):
    """Write a copy of the clip with the logo pixels filled in (sound kept as is)."""
    plan = [(box, mask, _half(mask)) for box, mask in logos]
    enc = subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                            "-s", f"{w}x{h}", "-framerate", _fps(src), "-i", "-", "-i", src,
                            "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", dst],
                           stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for Y, U, V in _planes(src, w, h):
            Y, U, V = Y.copy(), U.copy(), V.copy()
            for (x, y, bw, bh), full, half in plan:
                hx, hy, hh, hw = x // 2, y // 2, half.shape[0], half.shape[1]
                for P, m, (px, py, ph, pw) in ((Y, full, (x, y, bh, bw)),
                                               (U, half, (hx, hy, hh, hw)),
                                               (V, half, (hx, hy, hh, hw))):
                    region = P[py:py + ph, px:px + pw].astype(np.float32)
                    P[py:py + ph, px:px + pw] = _fill(region, ~m) + 0.5
            enc.stdin.write(Y.tobytes() + U.tobytes() + V.tobytes())
    finally:
        enc.stdin.close()
        err = enc.stderr.read().decode("utf-8", "replace")
        enc.wait()
    if enc.returncode != 0:
        raise RuntimeError("could not save the clip without watermarks:\n" + err[-800:])
    return dst
