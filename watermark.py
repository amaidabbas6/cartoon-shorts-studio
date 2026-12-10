"""Find and remove the watermarks that AI video sites (Kling, Hailuo, ...) put on clips.

How it finds them, two ways together:
  by shape  - the app keeps a picture ("template") of every logo it knows in the
              watermarks folder, like Kling's "AI" badge and "KlingAI 4.0" text, and
              looks for them at any size in the clip. This works even when the camera
              doesn't move at all.
  by motion - a watermark sits in exactly the same place in every frame, while the
              cartoon moves. When the scene really moves, the sharp edges that are there
              in *every* frame, near the picture's edges, are watermarks. A logo found
              this way is saved as a new template, so it is recognised by shape next time.
              In a still scene (the furniture never moves either) this is skipped, so
              the app never mistakes the scene for a logo.

Two ways to remove them:
  remove - takes off only the logo's own pixels: its letter strokes plus a 2-pixel
           edge (where video compression leaves a faint shadow), about 5-7 pixels wide.
           Those are filled in from the picture right beside them; everything else,
           even inside the logo's box, stays exactly as it was, so there is no blur.
  zoom   - zoom in just enough that the spots are outside the picture. Perfectly clean,
           but loses a little of the picture's edges.
"""
import hashlib
import os
import re
import subprocess
import warnings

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
STILL_LIMIT = 0.025     # above this share of never-moving edge pixels the scene counts as still
TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watermarks")
MATCH = 0.8             # how closely a spot must match a known logo's shape (0-1)


def _frames(src, duration, w, h):
    fps = max(0.5, FRAMES / max(duration, 0.5))
    p = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-vf", f"fps={fps:.3f},scale={w}:{h},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True)
    size = w * h
    return [Image.frombytes("L", (w, h), p.stdout[i * size:(i + 1) * size]) for i in range(len(p.stdout) // size)]


def detect(src, width, height, duration):
    """Spots that never move, as (x, y, w, h) boxes in the clip's own pixels, and the
    share of the picture that never moves (high = a still scene, where those spots
    can't be trusted)."""
    sw = SAMPLE_W
    sh = max(2, round(sw * height / width / 2) * 2)
    frames = _frames(src, duration, sw, sh)
    if len(frames) < 4:                 # too short to tell moving from still
        return [], 1.0
    still = None
    for f in frames:                    # keep only edges present in every frame
        e = f.filter(ImageFilter.FIND_EDGES)
        still = e if still is None else ImageChops.darker(still, e)
    hist = still.crop((3, 3, sw - 3, sh - 3)).histogram()
    share = sum(hist[EDGE:]) / max(1, (sw - 6) * (sh - 6))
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
        thin = min(bw, bh) <= CELL           # a one-cell-thin line across much of the picture is
        if thin and max(bw, bh) > 0.3 * min(sw, sh):   # the edge of black bars, not a logo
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
    return found, share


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
SMOOTH = 40        # rounds of smoothing for the filled-in pixels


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
    Returns [(box, mask, strength)]: mask True where a logo pixel is, strength how
    strongly the logo covers each pixel (0-1)."""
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
        if not near.any():
            continue
        # ...and, frame after frame, it is brighter (or darker) than the picture around it
        light = np.median((I - B)[:, near]) >= 0
        c = 255.0 if light else 0.0
        room = (c - B) if light else B
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ratio = (I - B) / np.where(room > 30, room, 1) * (1 if light else -1)
            strength = np.nanmedian(np.where(room > 30, ratio, np.nan), axis=0)
        strength = np.nan_to_num(strength, nan=1.0)
        strength = np.where(near, strength.clip(0, 1), 0).astype(np.float32)
        ys, xs = np.nonzero(strength > 0.1)
        if not len(ys):
            continue
        # a logo is a compact thing with a little room around it: a spot that runs off
        # its own box or touches the picture's border is part of the still scene
        x, y, bw, bh = box
        if (ys.min() < 2 or xs.min() < 2 or ys.max() > bh - 3 or xs.max() > bw - 3
                or y + ys.min() < 4 or x + xs.min() < 4 or y + ys.max() > h - 5 or x + xs.max() > w - 5):
            continue
        mask = _grow(strength > 0.08, EDGE_PX)
        out.append((box, mask, strength))
    return out


def _fill(img, known):
    """Fill unknown pixels from their known neighbours, working inwards a ring at a time."""
    img, known = img.copy(), known.copy()
    known0 = known.copy()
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
    # smooth the filled pixels: each one becomes the average of its 4 neighbours, over
    # and over, so the fill blends evenly from every side instead of in rings
    todo = ~known0
    if todo.any():
        for _ in range(SMOOTH):
            p = np.pad(img, 1, mode="edge")
            avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
            img[todo] = avg[todo]
    return img


def _fps(src):
    p = subprocess.run([FFMPEG, "-hide_banner", "-i", src], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"Video:.*?([\d.]+) (?:fps|tbr)", p.stderr)
    return m.group(1) if m else "30"


def remove(src, dst, w, h, logos):
    """Write a copy of the clip with the logo pixels filled in (sound kept as is)."""
    plan = [(box, mask, _half(mask)) for box, mask, *_ in logos]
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


# ---------------------------------------------------------------- known logos (templates)
def _hp(a, r=3):
    """Fine detail only: each pixel minus the average around it."""
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").cumsum(0).cumsum(1)
    n = 2 * r + 1
    return a - (p[n:, n:] - p[:-n, n:] - p[n:, :-n] + p[:-n, :-n]) / (n * n)


def _templates():
    """The logos the app knows: [(name, strength 0-1, light)]."""
    out = []
    if os.path.isdir(TEMPLATES):
        for f in sorted(os.listdir(TEMPLATES)):
            if f.lower().endswith(".png"):
                a = np.asarray(Image.open(os.path.join(TEMPLATES, f)).convert("L"), np.float32) / 255
                out.append((f[:-4], a, not f[:-4].endswith("_dark")))
    return out


def _still_picture(src, w, h, duration):
    """The clip's brightness with moving things averaged away (median of ~16 frames)."""
    fps = f"fps={min(8.0, max(0.5, 16 / max(duration, 0.5))):.3f}"
    frames = [Y.astype(np.float32) for Y, U, V in _planes(src, w, h, fps)]
    return np.median(np.stack(frames), axis=0) if frames else None


def _fast(n):
    """The next size at or above n that the FFT handles quickly (only factors 2, 3, 5)."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class _Pic:
    """A picture's fine detail, prepared once for matching many templates against it."""
    def __init__(self, H):
        self.H = H
        self.fh, self.fw = H.shape
        self.size = (_fast(self.fh), _fast(self.fw))
        self.F = np.fft.rfft2(H, s=self.size)
        self.H2 = np.pad(H * H, ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _ncc(pic, Th):
    """How well the template's detail Th matches the picture's detail at every
    position (1 = perfect). Flat areas (like black bars) score 0."""
    sh, sw = Th.shape
    if sh >= pic.fh or sw >= pic.fw:
        return None
    tn = np.sqrt((Th * Th).sum())
    if tn < 1e-3:
        return None
    corr = np.fft.irfft2(pic.F * np.conj(np.fft.rfft2(Th, s=pic.size)), s=pic.size)[:pic.fh - sh + 1, :pic.fw - sw + 1]
    H2 = pic.H2
    energy = H2[sh:, sw:] - H2[:-sh, sw:] - H2[sh:, :-sw] + H2[:-sh, :-sw]
    return corr / (tn * np.sqrt(np.maximum(energy, sh * sw * 4.0)))


def _sized(tpl, k, light):
    """The template at k times its size, and its detail (sign flipped for dark logos)."""
    th, tw = tpl.shape
    sh, sw = max(6, round(th * k)), max(6, round(tw * k))
    T = np.asarray(Image.fromarray(tpl.astype(np.float32), "F").resize((sw, sh), Image.BILINEAR), np.float32)
    Th = _hp(T) * (1 if light else -1)
    return T, Th - Th.mean()


def _match(still, w, h, skip=()):
    """Find known logos in the picture at any size, keeping clear of the boxes in skip.
    Returns [(box, mask, name, score)]."""
    tpls = _templates()
    if not tpls:
        return []
    # 1) rough search on a small copy of the picture
    f = max(1.0, min(w, h) / 360)
    small = np.asarray(Image.fromarray(still.astype(np.float32), "F").resize(
        (max(8, round(w / f)), max(8, round(h / f))), Image.BILINEAR), np.float32)
    Hs = _Pic(_hp(small))
    cands = []
    for ti, (name, tpl, light) in enumerate(tpls):
        for k in np.geomspace(0.35, 3.0, 30):
            T, Th = _sized(tpl, k / f, light)
            ncc = _ncc(Hs, Th)
            if ncc is None:
                continue
            for _ in range(3):                      # the 3 best spots at this size
                y, x = np.unravel_index(np.argmax(ncc), ncc.shape)
                if ncc[y, x] < MATCH - 0.25:
                    break
                cands.append((float(ncc[y, x]), ti, k, x * f, y * f))
                ncc[max(0, y - T.shape[0]):y + T.shape[0], max(0, x - T.shape[1]):x + T.shape[1]] = -1
    cands.sort(reverse=True)
    per = {}
    cands = [c for c in cands if per.setdefault(c[1], []).append(c) or len(per[c[1]]) <= 6]

    # 2) check the best candidates closely at full size
    H = _hp(still)
    fine, seen = [], []
    for _, ti, k, cx, cy in cands:
        name, tpl, light = tpls[ti]
        key = (ti, round(cx / 8), round(cy / 8), round(np.log(k) * 10))
        if key in seen:
            continue
        seen.append(key)
        th, tw = tpl.shape
        pad = int(max(th, tw) * k * 0.3) + 6
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        x1, y1 = min(w, int(cx + tw * k * 1.15) + pad), min(h, int(cy + th * k * 1.15) + pad)
        crop = _Pic(H[y0:y1, x0:x1])
        best = None
        for sizes in (k * np.geomspace(0.9, 1.1, 9), None):   # rough steps, then fine ones
            if sizes is None:
                if best is None:
                    break
                sizes = best[4] * np.geomspace(0.975, 1.025, 7)
            for kk in sizes:
                T, Th = _sized(tpl, kk, light)
                ncc = _ncc(crop, Th)
                if ncc is None:
                    continue
                y, x = np.unravel_index(np.argmax(ncc), ncc.shape)
                if best is None or ncc[y, x] > best[0]:
                    best = (float(ncc[y, x]), x0 + x, y0 + y, T, kk)
        if best and best[0] >= MATCH:
            fine.append((best, name))

    # 3) keep the best matches that don't overlap each other (or the skip boxes)
    found = []
    for (score, x, y, T, _), name in sorted(fine, key=lambda c: -c[0][0]):
        sh, sw = T.shape
        if not (y < BAND * h or y + sh > (1 - BAND) * h or x < BAND * w * 0.6 or x + sw > (1 - BAND * 0.6) * w):
            continue
        m = 3 + EDGE_PX            # room for the logo's edge, compression shadows and rounding
        box = _even((max(0, x - m), max(0, y - m), min(w, x + sw + m) - max(0, x - m),
                     min(h, y + sh + m) - max(0, y - m)), w, h)
        if any(_overlaps(box, b) for b in list(skip) + [f[0] for f in found]):
            continue
        mask = np.zeros((box[3], box[2]), bool)
        mask[y - box[1]:y - box[1] + sh, x - box[0]:x - box[0] + sw] = T > 0.1
        found.append((box, _grow(mask, EDGE_PX + 1), name, score))
    return found


def _overlaps(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _learn(strength):
    """Save a logo found by motion as a template, so it is found by shape next time."""
    ys, xs = np.nonzero(strength > 0.1)
    if len(ys) < 30 or strength.max() < 0.3:
        return None
    crop = strength[max(0, ys.min() - 2):ys.max() + 3, max(0, xs.min() - 2):xs.max() + 3]
    img = Image.fromarray((crop * 255).clip(0, 255).astype(np.uint8))
    name = "learned_" + hashlib.md5(img.tobytes()).hexdigest()[:8]
    os.makedirs(TEMPLATES, exist_ok=True)
    img.save(os.path.join(TEMPLATES, name + ".png"))
    return name


def find(src, w, h, duration, log=print, learn=True):
    """All the watermarks on a clip: [(box, mask)], ready for remove()."""
    logos = []
    boxes, share = detect(src, w, h, duration)
    if share <= STILL_LIMIT and boxes:
        # the scene moves, so what never moves is a logo: measure it exactly
        for box, mask, strength in measure(src, w, h, duration, boxes):
            logos.append((box, mask))
            if learn and not _match_one(strength) and _learn(strength):
                log("  learned a new logo: it will be recognised by its shape from now on")
    still = _still_picture(src, w, h, duration)
    known = _match(still, w, h, skip=[b for b, _ in logos]) if still is not None else []
    logos += [(box, mask) for box, mask, name, score in known]
    if known:
        log(f"  recognised {len(known)} known logo{'s' if len(known) > 1 else ''}")
    if not logos and share > STILL_LIMIT:
        log("  the scene hardly moves and no known logo is on it")
    return logos


def _match_one(strength):
    """Is this measured logo one the app already knows?"""
    ys, xs = np.nonzero(strength > 0.1)
    if not len(ys):
        return True
    crop = strength[max(0, ys.min() - 8):ys.max() + 9, max(0, xs.min() - 8):xs.max() + 9]
    pic = 40 + crop * 200
    return bool(_match(pic, pic.shape[1], pic.shape[0]))


def boxes_of(logos):
    """The spots' outer boxes, for zoom_filter."""
    return [box for box, *_ in logos]
