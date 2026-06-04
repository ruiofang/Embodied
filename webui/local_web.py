import base64
import io
import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from locateanything_worker import LocateAnythingWorker

INDEX_HTML = BASE_DIR / "index.html"


def _load_label_font(size: int = 18):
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


LABEL_FONT = _load_label_font(18)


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
CAP_WIDTH = int(os.environ.get("CAP_WIDTH", "640"))
CAP_HEIGHT = int(os.environ.get("CAP_HEIGHT", "480"))
DEFAULT_CAMERA = int(os.environ.get("CAMERA", "4"))

app = FastAPI(title="LocateAnything Local Web")
_worker = None
_worker_lock = threading.Lock()


# --------------------------------------------------------------------------
# Server-side camera capture.
#
# Browser getUserMedia cannot reliably pick the RealSense color node, so the
# server opens the camera itself and exposes an MJPEG preview plus a snapshot
# endpoint that the page uses as the image to run inference on.
# --------------------------------------------------------------------------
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
    """Open one /dev/video node and verify it yields a real (color) frame."""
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
    """List nodes that yield a frame, preferring real color nodes over IR/grey."""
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
    # First pass: require a true color frame (skip IR/grey nodes).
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


class CameraManager:
    """Owns a single camera node and a background capture thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cap = None
        self.index = None
        self.latest = None
        self.thread = None
        self._stop = threading.Event()

    def start(self, index: int) -> int:
        self.stop()
        cap, idx = open_camera(index)
        with self.lock:
            self.cap = cap
            self.index = idx
            self.latest = None
            self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return idx

    def _loop(self):
        while not self._stop.is_set():
            with self.lock:
                cap = self.cap
            if cap is None:
                break
            ok, frame = cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.latest = frame
            else:
                time.sleep(0.01)

    def latest_frame(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()

    def read_jpeg(self, quality: int = 85):
        frame = self.latest_frame()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def is_running(self) -> bool:
        with self.lock:
            return self.cap is not None

    def stop(self):
        self._stop.set()
        t = self.thread
        if t is not None:
            t.join(timeout=1.0)
        self.thread = None
        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
            self.cap = None
            self.latest = None


_camera = CameraManager()


def get_worker() -> LocateAnythingWorker:
    global _worker
    if _worker is None:
        with _worker_lock:
            if _worker is None:
                _worker = LocateAnythingWorker(
                    MODEL_PATH,
                    device=DEVICE,
                    local_files_only=LOCAL_FILES_ONLY,
                )
    return _worker


def parse_categories(prompt: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[,\n，]+", prompt) if p.strip()]
    return parts


def parse_labeled_boxes(answer: str, image_width: int, image_height: int) -> list[dict]:
    """Parse '<ref>category</ref><box>...</box><box>...</box>' output.

    A single <ref> may be followed by several complete <box> blocks. We only
    accept fully-formed boxes (four integer coords ending with </box>) so that
    truncated fragments are ignored instead of being shown as labels.
    """
    results = []
    ref_pattern = re.compile(
        r"<ref>(.*?)</ref>((?:\s*<box>.*?</box>)+)", re.IGNORECASE | re.DOTALL
    )
    box_pattern = re.compile(
        r"<box>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*</box>", re.IGNORECASE
    )

    def _add(label: str, coords: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = coords
        results.append(
            {
                "label": label,
                "x1": x1 / 1000 * image_width,
                "y1": y1 / 1000 * image_height,
                "x2": x2 / 1000 * image_width,
                "y2": y2 / 1000 * image_height,
            }
        )

    for ref_m in ref_pattern.finditer(answer):
        label = (ref_m.group(1) or "object").strip() or "object"
        for bx in box_pattern.finditer(ref_m.group(2)):
            _add(label, tuple(int(bx.group(i)) for i in range(1, 5)))

    if not results:
        for bx in box_pattern.finditer(answer):
            _add("object", tuple(int(bx.group(i)) for i in range(1, 5)))
    return results


def draw_detections(image: Image.Image, detections: list[dict]) -> Image.Image:
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    w, h = out.size
    thickness = max(2, int(min(w, h) * 0.006))

    for idx, det in enumerate(detections):
        x1 = max(0, min(w - 1, int(det["x1"])))
        y1 = max(0, min(h - 1, int(det["y1"])))
        x2 = max(0, min(w - 1, int(det["x2"])))
        y2 = max(0, min(h - 1, int(det["y2"])))
        if x2 <= x1 or y2 <= y1:
            continue

        color = (220, 74, 36) if idx % 2 == 0 else (11, 143, 138)
        for t in range(thickness):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        label = det.get("label", "object")
        tb = draw.textbbox((0, 0), label, font=LABEL_FONT)
        label_w, label_h = tb[2] - tb[0], tb[3] - tb[1]
        bg_h = label_h + 8
        draw.rectangle([x1, max(0, y1 - bg_h), x1 + label_w + 12, y1], fill=color)
        draw.text((x1 + 6, max(0, y1 - bg_h + 3)), label, fill=(255, 255, 255), font=LABEL_FONT)

    return out


def image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/cameras")
def api_cameras() -> JSONResponse:
    cams = list_usable_cameras()
    with _camera.lock:
        current = _camera.index
    return JSONResponse({"ok": True, "cameras": cams, "current": current})


@app.post("/api/camera/start")
def api_camera_start(index: int = Form(DEFAULT_CAMERA)) -> JSONResponse:
    try:
        idx = _camera.start(index)
        return JSONResponse({"ok": True, "index": idx})
    except Exception as exc:
        return JSONResponse(
            {"ok": False, "error": f"无法打开相机: {type(exc).__name__}: {exc}"},
            status_code=500,
        )


@app.post("/api/camera/stop")
def api_camera_stop() -> JSONResponse:
    _camera.stop()
    return JSONResponse({"ok": True})


@app.get("/api/camera/stream")
def api_camera_stream() -> StreamingResponse:
    def gen():
        boundary = b"--frame\r\n"
        while True:
            jpeg = _camera.read_jpeg()
            if jpeg is None:
                time.sleep(0.05)
                continue
            yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(1 / 30)

    return StreamingResponse(
        gen(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/api/camera/snapshot")
def api_camera_snapshot() -> JSONResponse:
    frame = _camera.latest_frame()
    if frame is None:
        return JSONResponse(
            {"ok": False, "error": "相机未就绪，请先打开相机"}, status_code=400
        )
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return JSONResponse({"ok": False, "error": "截图失败"}, status_code=500)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")
    return JSONResponse({"ok": True, "image_data_url": data_url})


@app.post("/api/infer")
async def infer(image: UploadFile = File(...), prompt: str = Form(...)) -> JSONResponse:
    if not prompt.strip():
        return JSONResponse({"ok": False, "error": "提示词不能为空"}, status_code=400)

    categories = parse_categories(prompt)
    if not categories:
        return JSONResponse({"ok": False, "error": "未解析到有效提示词"}, status_code=400)

    raw = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return JSONResponse({"ok": False, "error": "无法解析图片文件"}, status_code=400)

    try:
        worker = get_worker()
        t0 = time.perf_counter()
        result = worker.detect(
            pil_image,
            categories,
            generation_mode="fast",
            max_new_tokens=256,
            temperature=0.0,
            verbose=False,
        )
        inference_time_ms = (time.perf_counter() - t0) * 1000.0
        answer = result.get("answer", "")
        print(f"[infer] categories={categories} inference_time_ms={inference_time_ms:.2f}")

        detections = parse_labeled_boxes(answer, pil_image.width, pil_image.height)
        annotated = draw_detections(pil_image, detections)

        return JSONResponse(
            {
                "ok": True,
                "answer": answer,
                "detections": detections,
                "inference_time_ms": round(inference_time_ms, 2),
                "result_image_data_url": image_to_data_url(annotated),
            }
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"推理失败: {type(exc).__name__}: {exc}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    # Preload the model in the background so the first inference request does
    # not appear frozen while the 3B weights are loaded.
    threading.Thread(target=lambda: get_worker(), daemon=True).start()

    uvicorn.run(app, host="0.0.0.0", port=7860)
