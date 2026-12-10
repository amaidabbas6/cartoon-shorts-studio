"""Cartoon Shorts Studio - prompt -> AI video clips -> captioned 9:16 short.
Run:  start.bat   (or .venv\\Scripts\\python app.py)  then open http://127.0.0.1:5000
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from composer import compose
from providers import MODELS, make_provider
from remake import analyse, frame_at, seconds_sheet

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
UPLOADS = os.path.join(ROOT, "uploads")
REMAKES = os.path.join(ROOT, "remakes")
CONFIG = os.path.join(ROOT, "config.json")
CHARACTERS = os.path.join(ROOT, "characters.json")
CHARPICS = os.path.join(ROOT, "characters")  # pictures of your finished characters
for d in (OUT, UPLOADS, REMAKES, CHARPICS):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
JOBS = {}


def load_config():
    cfg = {"replicate_token": os.environ.get("REPLICATE_API_TOKEN", "")}
    if os.path.exists(CONFIG):
        with open(CONFIG, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if v})
    return cfg


def build_prompt(style, characters, scene):
    parts = [style.strip(), characters.strip() and f"Characters: {characters.strip()}",
             f"Scene: {scene.strip()}"]
    return ". ".join(p.rstrip(".") for p in parts if p) + "."


def job_logger(job):
    def log(msg, replace=False):
        if replace and job["log"] and job["log"][-1].startswith("  ..."):
            job["log"][-1] = msg
        else:
            job["log"].append(msg)
    return log


def run_job(job_id, project, files):
    job = JOBS[job_id]
    log = job_logger(job)

    try:
        cfg = load_config()
        provider = make_provider(project["provider"], cfg.get("replicate_token"),
                                 project.get("model"), project.get("extra_json", ""))
        work = os.path.join(UPLOADS, job_id)
        clips = []
        scenes = project["scenes"]
        for i, sc in enumerate(scenes):
            job["progress"] = f"Scene {i + 1}/{len(scenes)}"
            if sc.get("video_key") in files:  # user supplied their own clip
                log(f"Scene {i + 1}: using uploaded clip")
                clips.append(files[sc["video_key"]])
                continue
            prompt = build_prompt(project.get("style", ""), project.get("characters", ""), sc["prompt"])
            log(f"Scene {i + 1}: {prompt}")
            out = os.path.join(work, f"scene{i + 1}.mp4")
            provider.generate(prompt, project.get("negative", ""), int(sc.get("duration", 5)),
                              project.get("aspect", "16:9"), files.get(sc.get("image_key")), out, log)
            clips.append(out)
            job["clips"].append(f"/uploads/{job_id}/scene{i + 1}.mp4")
        job["progress"] = "Composing final video"
        log("Composing final 9:16 video")
        name = time.strftime("short_%Y%m%d_%H%M%S") + ".mp4"
        compose(clips, os.path.join(OUT, name), caption=project.get("caption", ""),
                layout=project.get("layout", "letterbox"),
                keep_clip_audio=project.get("keep_audio", True),
                music=files.get("music"), music_volume=float(project.get("music_volume", 0.6)),
                caption_size=int(project.get("caption_size", 52)),
                caption_color=project.get("caption_color", "#FFFFFF"), log=log)
        job["result"] = f"/output/{name}"
        job["status"] = "done"
        log(f"Done! Saved to output\\{name}")
    except Exception as e:  # report every failure to the UI
        traceback.print_exc()
        job["status"] = "error"
        log(f"ERROR: {e}")


@app.get("/")
def index():
    models = {k: v["label"] for k, v in MODELS.items()}
    return render_template("index.html", models=models,
                           has_token=bool(load_config().get("replicate_token")))


@app.post("/api/settings")
def save_settings():
    token = (request.json or {}).get("replicate_token", "").strip()
    cfg = {}
    if os.path.exists(CONFIG):
        with open(CONFIG, encoding="utf-8") as f:
            cfg = json.load(f)
    cfg["replicate_token"] = token
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return jsonify(ok=True, has_token=bool(token))


@app.post("/api/generate")
def generate():
    project = json.loads(request.form["project"])
    job_id = uuid.uuid4().hex[:10]
    work = os.path.join(UPLOADS, job_id)
    os.makedirs(work, exist_ok=True)
    files = {}
    for key, f in request.files.items():
        if f and f.filename:
            p = os.path.join(work, key + "_" + secure_filename(f.filename))
            f.save(p)
            files[key] = p
    JOBS[job_id] = {"status": "running", "log": [], "progress": "Starting", "clips": [], "result": None}
    threading.Thread(target=run_job, args=(job_id, project, files), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/status/<job_id>")
def status(job_id):
    return jsonify(JOBS.get(job_id) or {"status": "missing"})


@app.get("/api/gallery")
def gallery():
    vids = sorted((f for f in os.listdir(OUT) if f.endswith(".mp4")), reverse=True)
    return jsonify([f"/output/{v}" for v in vids])


@app.get("/output/<path:name>")
def output_file(name):
    return send_from_directory(OUT, name)


@app.get("/uploads/<path:name>")
def upload_file(name):
    return send_from_directory(UPLOADS, name)


# ====================================================================== Remake a video
def _rdir(rid):
    if not re.fullmatch(r"[0-9a-f]{10}", rid or ""):
        abort(404)
    return os.path.join(REMAKES, rid)


def _read_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


@app.get("/remake")
def remake_page():
    return render_template("remake.html")


def run_analyse_job(job_id, src, folder, name):
    job = JOBS[job_id]

    def log(msg, pct=None):
        job["progress"], job["pct"] = msg, pct
        job["log"].append(msg)

    try:
        analyse(src, folder, name, log=log)
        job["result"] = os.path.basename(folder)
        job["status"] = "done"
    except Exception as e:  # report every failure to the UI
        traceback.print_exc()
        shutil.rmtree(folder, ignore_errors=True)
        job["status"] = "error"
        job["error"] = f"Couldn't study this video: {e}"


@app.post("/api/remake/analyze")
def remake_analyze():
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(error="Choose a video file first."), 400
    rid = uuid.uuid4().hex[:10]
    folder = _rdir(rid)
    os.makedirs(folder)
    ext = os.path.splitext(f.filename)[1].lower()
    ext = ext if re.fullmatch(r"\.[a-z0-9]{2,4}", ext) else ".mp4"
    src = os.path.join(folder, "original" + ext)
    f.save(src)
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"status": "running", "log": [], "progress": "Starting", "pct": 0, "result": None}
    threading.Thread(target=run_analyse_job, args=(job_id, src, folder, f.filename), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/remake/list")
def remake_list():
    items = []
    for rid in os.listdir(REMAKES):
        a = _read_json(os.path.join(REMAKES, rid, "analysis.json"), None)
        if a:
            st = _read_json(os.path.join(REMAKES, rid, "state.json"), {}) or {}
            items.append({"id": rid, "name": a.get("name", rid), "created": a.get("created", ""),
                          "duration": a.get("duration"), "step": st.get("step", 1)})
    return jsonify(sorted(items, key=lambda x: x["created"], reverse=True))


@app.get("/api/remake/<rid>")
def remake_get(rid):
    folder = _rdir(rid)
    a = _read_json(os.path.join(folder, "analysis.json"), None)
    if not a:
        return jsonify(error="Not found"), 404
    return jsonify(analysis=a, state=_read_json(os.path.join(folder, "state.json"), None))


@app.get("/api/remake/<rid>/seconds.jpg")
def remake_seconds(rid):
    """The one-picture-per-second frame sheet (made the first time it's asked for)."""
    folder = _rdir(rid)
    if not os.path.isfile(os.path.join(folder, "analysis.json")):
        abort(404)
    return send_from_directory(folder, seconds_sheet(folder))


@app.get("/api/remake/<rid>/at/<t>.jpg")
def remake_frame_at(rid, t):
    """A clean frame of the original at t seconds, for the pictures at the clip cuts."""
    folder = _rdir(rid)
    try:
        t = float(t)
    except ValueError:
        abort(404)
    if not os.path.isfile(os.path.join(folder, "analysis.json")):
        abort(404)
    return send_from_directory(folder, frame_at(folder, t))


@app.post("/api/remake/<rid>/state")
def remake_save_state(rid):
    folder = _rdir(rid)
    if not os.path.isdir(folder):
        return jsonify(error="Not found"), 404
    _write_json(os.path.join(folder, "state.json"), request.json or {})
    return jsonify(ok=True)


@app.post("/api/remake/<rid>/delete")
def remake_delete(rid):
    shutil.rmtree(_rdir(rid), ignore_errors=True)
    return jsonify(ok=True)


@app.get("/api/characters")
def characters_get():
    return jsonify(_read_json(CHARACTERS, {}))


@app.post("/api/characters")
def characters_save():
    body = request.json or {}
    name = (body.get("name") or "").strip()
    if not name:
        return jsonify(error="Give the character set a name."), 400
    sets = _read_json(CHARACTERS, {})
    sets[name] = body.get("data") or {}
    _write_json(CHARACTERS, sets)
    return jsonify(sets)


@app.post("/api/charpic")
def charpic_upload():
    """Save a picture of the user's finished characters (a character sheet, or picture 1
    from a video they made). It is attached to the picture prompts so every video keeps
    the same characters."""
    f = request.files.get("file")
    if not f:
        return jsonify(error="No picture received."), 400
    from PIL import Image, ImageOps
    try:
        img = ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB")
    except Exception:
        return jsonify(error="That file isn't a picture the app can read."), 400
    img.thumbnail((1600, 1600))
    name = f"characters_{uuid.uuid4().hex[:8]}.png"
    img.save(os.path.join(CHARPICS, name))
    return jsonify(file=name)


@app.get("/characters/<path:name>")
def charpic_file(name):
    return send_from_directory(CHARPICS, name)


def run_remake_job(job_id, rid, opts, clips, music):
    job = JOBS[job_id]
    log = job_logger(job)
    try:
        folder = _rdir(rid)
        a = _read_json(os.path.join(folder, "analysis.json"), {})
        lay = a.get("layout", {"type": "letterbox", "top": 0.25, "bottom": 0.75})
        layout, center_y, caption_y = opts.get("layout", "same"), None, None
        if layout == "same":
            layout = "fill" if lay["type"] == "fill" else "letterbox"
            center_y = (lay["top"] + lay["bottom"]) / 2
            if lay.get("caption"):
                caption_y = (lay["caption"]["top"] + lay["caption"]["bottom"]) / 2
        sound, volume = opts.get("sound", "none"), float(opts.get("music_volume", 1.0))
        if sound == "original":
            music = os.path.join(folder, a.get("files", {}).get("sound", "sound.m4a"))
            if not os.path.exists(music):
                raise ValueError("The original video has no sound to reuse.")
        elif sound != "music":
            music = None
        job["progress"] = "Composing final video"
        log(f"Composing your remake from {len(clips)} clip(s)")
        name = time.strftime("remake_%Y%m%d_%H%M%S") + ".mp4"
        compose(clips, os.path.join(OUT, name), caption=opts.get("caption", ""), layout=layout,
                keep_clip_audio=bool(opts.get("keep_audio")), music=music, music_volume=volume,
                caption_size=int(opts.get("caption_size") or 52),
                caption_color=opts.get("caption_color") or "#FFFFFF", log=log, center_y=center_y,
                caption_center_y=caption_y,
                target_duration=a.get("duration") if opts.get("match_length") else None,
                clean=opts.get("watermark", "remove"))
        job["result"] = f"/output/{name}"
        job["status"] = "done"
        log(f"Done! Saved to output\\{name}")
    except Exception as e:  # report every failure to the UI
        traceback.print_exc()
        job["status"] = "error"
        log(f"ERROR: {e}")


@app.post("/api/remake/<rid>/compose")
def remake_compose(rid):
    folder = _rdir(rid)
    opts = json.loads(request.form.get("options") or "{}")
    job_id = uuid.uuid4().hex[:10]
    work = os.path.join(folder, "clips_" + job_id)
    os.makedirs(work, exist_ok=True)
    clips, music = [], None
    for key in sorted((k for k in request.files if k.startswith("clip")), key=lambda k: int(k[4:] or 0)):
        f = request.files[key]
        if f and f.filename:
            p = os.path.join(work, key + "_" + secure_filename(f.filename))
            f.save(p)
            clips.append(p)
    if request.files.get("music") and request.files["music"].filename:
        music = os.path.join(work, "music_" + secure_filename(request.files["music"].filename))
        request.files["music"].save(music)
    if not clips:
        return jsonify(error="Add at least one clip you made (from Kling, Hailuo, Veo...)."), 400
    JOBS[job_id] = {"status": "running", "log": [], "progress": "Starting", "clips": [], "result": None}
    threading.Thread(target=run_remake_job, args=(job_id, rid, opts, clips, music), daemon=True).start()
    return jsonify(job_id=job_id)


@app.post("/api/reveal")
def reveal():
    """Open the output folder in Explorer with the finished video selected."""
    name = os.path.basename((request.json or {}).get("path") or "")
    path = os.path.join(OUT, name)
    if name and os.path.isfile(path) and os.name == "nt":
        subprocess.Popen(["explorer", "/select,", path])
    elif os.name == "nt":
        os.startfile(OUT)
    return jsonify(ok=True)


@app.get("/remakes/<path:name>")
def remake_file(name):
    return send_from_directory(REMAKES, name)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    if os.environ.get("NO_BROWSER") != "1" and "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}/remake")).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
