"""
realtime_web.py - Server-side camera streaming + realtime detection UI.

Why server-side capture:
This machine's camera is an Intel RealSense depth camera that exposes several
/dev/video* nodes (depth/IR/color). Browser getUserMedia cannot reliably pick
the color node, so preview fails. Instead the backend opens the color node with
OpenCV, runs detection on the latest frame in a background thread, overlays the
most recent boxes on every frame, and streams the result to the browser as
MJPEG. The video stays smooth while detection refreshes as fast as the GPU
allows. Type a keyword in the page to change targets live.

Run:
  DTYPE=fp16 CAMERA=4 python webui/realtime_web.py
Then open http://localhost:7861
"""

import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from locateanything_worker import LocateAnythingWorker

PAGE_HTML = BASE_DIR / "realtime.html"


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_default_model_path() -> str:
    # Prefer the in-repo copy so it survives ~/.cache cleanups.
    project_copy = Path(__file__).resolve().parents[1] / "models" / "LocateAnything-3B"
    if (project_copy / "config.json").exists() and (project_copy / "tokenizer_config.json").exists():
        return str(project_copy)
    snapshot = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--nvidia--LocateAnything-3B"
        / "snapshots"
        / "7a81d810571dc5f244b2f0b6868128f24b1cbd85"
    )
    if (snapshot / "config.json").exists() and (snapshot / "tokenizer_config.json").exists():
        return str(snapshot)
    return "nvidia/LocateAnything-3B"


MODEL_PATH = os.environ.get("MODEL_PATH", _resolve_default_model_path())
DEVICE = os.environ.get("DEVICE", "cuda")
LOCAL_FILES_ONLY = _env_flag("LOCAL_FILES_ONLY", True)
QUANT = os.environ.get("QUANT", "none").strip().lower()   # "int8" | "int4" | "none"
DTYPE = os.environ.get("DTYPE", "fp16").strip().lower()    # "bf16" | "fp16"
# 64 tokens is too short: a single `<ref>...</ref><box><x><y><x><y></box>` already costs ~12 tokens,
# so the model often gets cut off before emitting a complete box. 256 leaves room for ~10 boxes.
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))
CAMERA_INDEX = int(os.environ.get("CAMERA", "4"))          # RealSense color node
CAP_WIDTH = int(os.environ.get("CAP_WIDTH", "640"))
CAP_HEIGHT = int(os.environ.get("CAP_HEIGHT", "480"))
INFER_LONG_SIDE = int(os.environ.get("INFER_LONG_SIDE", "640"))
INITIAL_PROMPT = os.environ.get("PROMPT", "person")

COLORS = [(36, 74, 220), (138, 143, 11), (32, 160, 240), (247, 129, 47), (80, 200, 120)]


def _load_label_font(size: int = 20):
    """Load a CJK-capable TrueType font so Chinese labels render correctly."""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


LABEL_FONT = _load_label_font(20)


def parse_categories(prompt: str) -> list[str]:
    return [p.strip() for p in re.split(r"[,\n，]+", prompt) if p.strip()]


def parse_boxes_normalized(answer: str) -> list[dict]:
    """Parse '<ref>category</ref><box>...</box><box>...</box>' output.

    A single <ref> may be followed by several complete <box> blocks, and the
    stream can be truncated mid-token. We only accept fully-formed boxes whose
    four coordinates are integers and that end with </box>, so partial garbage
    like '<box>None</b' is ignored instead of being shown as a label.
    """
    results = []
    ref_pattern = re.compile(r"<ref>(.*?)</ref>((?:\s*<box>.*?</box>)+)", re.IGNORECASE | re.DOTALL)
    box_pattern = re.compile(
        r"<box>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*</box>", re.IGNORECASE
    )
    for ref_m in ref_pattern.finditer(answer):
        label = (ref_m.group(1) or "object").strip() or "object"
        for bx in box_pattern.finditer(ref_m.group(2)):
            x1, y1, x2, y2 = [int(bx.group(i)) for i in range(1, 5)]
            results.append(
                {
                    "label": label,
                    "x1": x1 / 1000.0, "y1": y1 / 1000.0,
                    "x2": x2 / 1000.0, "y2": y2 / 1000.0,
                }
            )

    # Fallback: boxes that appear without any <ref> wrapper.
    if not results:
        for bx in box_pattern.finditer(answer):
            x1, y1, x2, y2 = [int(bx.group(i)) for i in range(1, 5)]
            results.append(
                {
                    "label": "object",
                    "x1": x1 / 1000.0, "y1": y1 / 1000.0,
                    "x2": x2 / 1000.0, "y2": y2 / 1000.0,
                }
            )
    return results


def _frame_is_color(frame, threshold: float = 3.0) -> bool:
    """True if the frame carries real color, not a grey/IR stream replicated
    into 3 identical channels (as RealSense IR nodes produce)."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    b = frame[..., 0].astype(np.int16)
    g = frame[..., 1].astype(np.int16)
    r = frame[..., 2].astype(np.int16)
    diff = (np.abs(b - g).mean() + np.abs(g - r).mean()) / 2.0
    return diff > threshold


def try_open_camera(index: int, require_color: bool = False):
    """Try to open one node and verify it yields a real (color) frame."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    ok = False
    frame = None
    for _ in range(3):
        ok, frame = cap.read()
    if not ok or frame is None or frame.ndim != 3:
        cap.release()
        return None
    if require_color and not _frame_is_color(frame):
        cap.release()
        return None
    return cap


def list_usable_cameras(max_index: int = 10) -> list[int]:
    """Return indices that produce a frame, preferring real color over IR/grey."""
    color, mono = [], []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
        ok = False
        frame = None
        for _ in range(3):
            ok, frame = cap.read()
        if ok and frame is not None and frame.ndim == 3:
            (color if _frame_is_color(frame) else mono).append(i)
        cap.release()
    return color if color else mono


def open_camera(index: int):
    """Open the requested node, preferring a real color node, then any node."""
    cap = try_open_camera(index, require_color=True)
    if cap is not None:
        print(f"[camera] opened color index {index}")
        return cap, index
    for i in range(0, 10):
        if i == index:
            continue
        cap = try_open_camera(i, require_color=True)
        if cap is not None:
            print(f"[camera] auto-selected color index {i}")
            return cap, i
    # Fallback: accept any node that produces a frame.
    cap = try_open_camera(index, require_color=False)
    if cap is not None:
        print(f"[camera] opened index {index} (no color node found)")
        return cap, index
    for i in range(0, 10):
        if i == index:
            continue
        cap = try_open_camera(i, require_color=False)
        if cap is not None:
            print(f"[camera] auto-selected index {i} (no color node found)")
            return cap, i
    raise RuntimeError("No usable camera node found.")


class RealtimeEngine:
    """Owns the model, camera capture thread, and inference thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None        # BGR np.ndarray
        self.boxes = []                 # normalized
        self.infer_ms = 0.0
        self.categories = parse_categories(INITIAL_PROMPT)
        self.fps = 0.0
        self._stop = threading.Event()

        quantization = QUANT if QUANT in {"int8", "int4"} else None
        dtype = torch.bfloat16 if DTYPE == "bf16" else torch.float16
        print(f"[load] model={MODEL_PATH} quant={quantization} dtype={DTYPE}")
        self.worker = LocateAnythingWorker(
            MODEL_PATH, device=DEVICE, dtype=dtype,
            local_files_only=LOCAL_FILES_ONLY, quantization=quantization,
        )
        print("[load] ready")

        self.cap, self.camera_index = open_camera(CAMERA_INDEX)
        # Guards camera switching so capture loop never reads a closing handle.
        self.cap_lock = threading.Lock()

        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._infer_loop, daemon=True).start()

    def set_categories(self, cats: list[str]):
        if cats:
            with self.lock:
                self.categories = cats

    def switch_camera(self, index: int) -> bool:
        """Switch to another camera node at runtime. Returns success."""
        new_cap = try_open_camera(index)
        if new_cap is None:
            return False
        with self.cap_lock:
            old = self.cap
            self.cap = new_cap
            self.camera_index = index
            try:
                old.release()
            except Exception:
                pass
        with self.lock:
            self.latest_frame = None
            self.boxes = []
            self.fps = 0.0
        print(f"[camera] switched to index {index}")
        return True

    def _capture_loop(self):
        last = time.perf_counter()
        while not self._stop.is_set():
            with self.cap_lock:
                cap = self.cap
                ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            now = time.perf_counter()
            inst = 1.0 / max(1e-6, now - last)
            last = now
            with self.lock:
                self.latest_frame = frame
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst

    def _infer_loop(self):
        while not self._stop.is_set():
            with self.lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()
                cats = list(self.categories)
            if frame is None or not cats:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            scale = INFER_LONG_SIDE / max(h, w)
            small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            t0 = time.perf_counter()
            answer = ""
            try:
                result = self.worker.detect(
                    image, cats, generation_mode="fast",
                    max_new_tokens=MAX_NEW_TOKENS, temperature=0.0,
                    do_sample=False, verbose=False,
                )
                answer = result.get("answer", "") or ""
                boxes = parse_boxes_normalized(answer)
            except Exception as exc:
                print(f"[infer] error: {type(exc).__name__}: {exc}")
                boxes = []
            dt = (time.perf_counter() - t0) * 1000.0

            # When parsing yields no box, log the raw model output (rate-limited)
            # so it is obvious whether the prompt simply finds nothing or the
            # generation got truncated / refused.
            if not boxes:
                now = time.perf_counter()
                if now - getattr(self, "_last_dbg_ts", 0.0) > 2.0:
                    self._last_dbg_ts = now
                    snippet = answer.replace("\n", " ")[:240]
                    print(f"[infer] cats={cats} no_box raw={snippet!r}")

            with self.lock:
                self.boxes = boxes
                self.infer_ms = dt

    def render_jpeg(self):
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            boxes = list(self.boxes)
            fps = self.fps
            infer_ms = self.infer_ms
        if frame is None:
            return None

        h, w = frame.shape[:2]
        thickness = max(2, int(min(w, h) * 0.005))

        # Draw rectangles with OpenCV (fast), but render text with PIL so that
        # non-ASCII (e.g. Chinese) labels are not shown as garbled boxes.
        for i, b in enumerate(boxes):
            x1, y1 = int(b["x1"] * w), int(b["y1"] * h)
            x2, y2 = int(b["x2"] * w), int(b["y2"] * h)
            if x2 <= x1 or y2 <= y1:
                continue
            color = COLORS[i % len(COLORS)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Text layer via PIL (RGB).
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        for i, b in enumerate(boxes):
            x1, y1 = int(b["x1"] * w), int(b["y1"] * h)
            x2, y2 = int(b["x2"] * w), int(b["y2"] * h)
            if x2 <= x1 or y2 <= y1:
                continue
            color_bgr = COLORS[i % len(COLORS)]
            color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
            label = b.get("label", "object")
            box = draw.textbbox((0, 0), label, font=LABEL_FONT)
            tw, th = box[2] - box[0], box[3] - box[1]
            ly = max(0, y1 - th - 8)
            draw.rectangle([x1, ly, x1 + tw + 10, ly + th + 8], fill=color_rgb)
            draw.text((x1 + 5, ly + 3), label, fill=(255, 255, 255), font=LABEL_FONT)

        hud = f"display {fps:4.1f} FPS | infer {infer_ms:5.0f} ms | boxes {len(boxes)}"
        draw.rectangle([0, 0, 360, 26], fill=(0, 0, 0))
        draw.text((6, 5), hud, fill=(0, 255, 0), font=LABEL_FONT)

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    def stop(self):
        self._stop.set()
        try:
            self.cap.release()
        except Exception:
            pass


app = FastAPI(title="LocateAnything Realtime Web")
_engine = None
_engine_lock = threading.Lock()


def get_engine() -> RealtimeEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = RealtimeEngine()
    return _engine


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(PAGE_HTML.read_text(encoding="utf-8"))


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    engine = get_engine()
    target_fps = 30.0
    interval = 1.0 / target_fps

    def gen():
        while True:
            t0 = time.perf_counter()
            jpeg = engine.render_jpeg()
            if jpeg is not None:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            dt = time.perf_counter() - t0
            if dt < interval:
                time.sleep(interval - dt)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/set_prompt")
def set_prompt(prompt: str = Form(...)) -> JSONResponse:
    cats = parse_categories(prompt)
    if not cats:
        return JSONResponse({"ok": False, "error": "empty prompt"}, status_code=400)
    get_engine().set_categories(cats)
    return JSONResponse({"ok": True, "categories": cats})


@app.get("/api/cameras")
def cameras() -> JSONResponse:
    engine = get_engine()
    usable = list_usable_cameras()
    # Ensure the currently active node is always listed.
    if engine.camera_index not in usable:
        usable.append(engine.camera_index)
        usable.sort()
    return JSONResponse({"ok": True, "cameras": usable, "current": engine.camera_index})


@app.post("/api/set_camera")
def set_camera(index: int = Form(...)) -> JSONResponse:
    ok = get_engine().switch_camera(index)
    if not ok:
        return JSONResponse(
            {"ok": False, "error": f"camera index {index} not usable"}, status_code=400
        )
    return JSONResponse({"ok": True, "current": index})


if __name__ == "__main__":
    import uvicorn

    get_engine()  # warm up model + camera before serving
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7861")))
