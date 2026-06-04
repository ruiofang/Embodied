import argparse
import os
import re
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from locateanything_worker import LocateAnythingWorker


def resolve_default_model() -> str:
    # Prefer the in-repo copy so it survives ~/.cache cleanups.
    project_copy = Path(__file__).resolve().parent / "models" / "LocateAnything-3B"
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


def parse_labeled_boxes(answer: str, image_width: int, image_height: int) -> list[dict]:
    """Parse `<ref>label</ref><box>...</box><box>...</box>...` style output.

    The model emits one `<ref>` tag followed by one or more `<box>` tags that
    all belong to that category. We scan tokens in order and carry the most
    recent label forward until the next `<ref>` resets it.
    """
    token_pattern = re.compile(
        r"<ref>(.*?)</ref>|<box><(\d+)><(\d+)><(\d+)><(\d+)></box>",
        re.IGNORECASE,
    )
    boxes = []
    current_label = "object"
    for m in token_pattern.finditer(answer):
        if m.group(1) is not None:
            current_label = m.group(1).strip() or "object"
            continue
        x1, y1, x2, y2 = [int(m.group(i)) for i in range(2, 6)]
        boxes.append(
            {
                "label": current_label,
                "x1": x1 / 1000 * image_width,
                "y1": y1 / 1000 * image_height,
                "x2": x2 / 1000 * image_width,
                "y2": y2 / 1000 * image_height,
            }
        )
    return boxes


def draw_boxes(image: Image.Image, boxes: list[dict]) -> Image.Image:
    output = image.copy().convert("RGB")
    draw = ImageDraw.Draw(output)
    w, h = output.size
    thickness = max(2, int(min(w, h) * 0.006))

    for idx, box in enumerate(boxes):
        x1 = max(0, min(w - 1, int(box["x1"])))
        y1 = max(0, min(h - 1, int(box["y1"])))
        x2 = max(0, min(w - 1, int(box["x2"])))
        y2 = max(0, min(h - 1, int(box["y2"])))
        if x2 <= x1 or y2 <= y1:
            continue

        color = (220, 74, 36) if idx % 2 == 0 else (11, 143, 138)
        for t in range(thickness):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        label = box.get("label", "object")
        label_bg_h = 20
        label_w = max(42, 8 * len(label) + 18)
        draw.rectangle([x1, max(0, y1 - label_bg_h), x1 + label_w, y1], fill=color)
        draw.text((x1 + 6, max(0, y1 - label_bg_h + 3)), label, fill=(255, 255, 255))

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="LocateAnything single-image annotate runner")
    parser.add_argument(
        "--image",
        default="assets/images/OIP.jpeg",
        help="Input image path (default: assets/images/OIP.jpeg)",
    )
    parser.add_argument(
        "--prompt",
        default="person,car,bicycle",
        help="Detection categories separated by comma (default: 'person,car,bicycle')",
    )
    parser.add_argument(
        "--model",
        default=resolve_default_model(),
        help="Model path or HF repo (default prefers local HF cache snapshot)",
    )
    parser.add_argument("--device", default="cuda", help="Device: cuda or cpu")
    parser.add_argument(
        "--output",
        default="assets/results/OIP_annotated.jpg",
        help="Output image path (default: assets/results/OIP_annotated.jpg)",
    )
    parser.add_argument("--generation_mode", default="fast", choices=["fast", "slow", "hybrid"])
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp16"],
        help="Compute dtype (default: bf16). fp16 can be faster on some GPUs.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for better steady-state latency (slower first run).",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Low-latency preset: fast mode + greedy decode + fewer new tokens.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        default=True,
        help="Load only local model files without network access (default: enabled)",
    )
    parser.add_argument(
        "--allow_download",
        action="store_true",
        help="Allow downloading from HuggingFace if local files are incomplete",
    )
    parser.add_argument(
        "--hf_endpoint",
        default="https://hf-mirror.com",
        help="HuggingFace endpoint (default: https://hf-mirror.com)",
    )
    args = parser.parse_args()

    if args.realtime:
        args.generation_mode = "fast"
        args.temperature = 0.0
        args.max_new_tokens = min(args.max_new_tokens, 96)

    image_path = Path(args.image)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}. Use --image to specify another file."
        )

    image = Image.open(image_path).convert("RGB")
    categories = [c.strip() for c in re.split(r"[,，\n]+", args.prompt) if c.strip()]

    os.environ.setdefault("HF_ENDPOINT", args.hf_endpoint)
    os.environ.setdefault("HUGGINGFACE_HUB_BASE_URL", args.hf_endpoint)
    local_only = args.local_files_only and not args.allow_download
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    try:
        worker = LocateAnythingWorker(
            args.model,
            device=args.device,
            dtype=dtype,
            local_files_only=local_only,
            use_compile=args.compile,
        )
        t0 = time.perf_counter()
        result = worker.detect(
            image,
            categories,
            generation_mode=args.generation_mode,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=args.temperature > 0.0,
            verbose=False,
        )
        inference_time_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        raise RuntimeError(
            "Model load/inference failed. Check local model path passed by --model. "
            "If local files are incomplete, run with --allow_download or specify a complete local snapshot path."
        ) from exc

    answer = result.get("answer", "")
    boxes = parse_labeled_boxes(answer, image.width, image.height)
    annotated = draw_boxes(image, boxes)
    annotated.save(output_path)

    print(f"raw_answer: {answer}")
    print(f"boxes: {len(boxes)}")
    print(f"inference_time_ms: {inference_time_ms:.2f}")
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
