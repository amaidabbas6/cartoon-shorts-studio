"""Find and remove the watermarks that AI video sites (Kling, Hailuo, ...) put on clips.

How it finds them: a watermark sits in exactly the same place in every frame, while
the cartoon moves. So the app looks at frames from the whole clip and keeps only the
sharp edges that are there in *every* frame. Those are the watermarks. It only keeps
spots near the edges of the picture, where sites put them, so a still background in
the middle is never touched.

Two ways to remove them:
  blur  - fill each spot in from the pixels around it (ffmpeg "delogo"). Keeps the
          whole picture; the spot can look slightly soft.
  zoom  - zoom in just enough that the spots are outside the picture. Perfectly clean,
          but loses a little of the picture's edges.
"""
import subprocess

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
