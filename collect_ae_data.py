import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import time  
from datetime import datetime  
from pathlib import Path  

import cv2  
import numpy as np  
from ultralytics import YOLO  

PROJECT_ROOT = Path.cwd()
YOLO_WEIGHTS = PROJECT_ROOT / "runs" / "segment" / "runs" / "segment" / "smartblock_seg" / "weights" / "best.pt"
AE_TRAIN_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "train" / "ok"
AE_VAL_DIR = PROJECT_ROOT / "dataset" / "autoencoder" / "val" / "ok"
AE_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
AE_VAL_DIR.mkdir(parents=True, exist_ok=True)
SNAP_TIME = 1.0 # In seconds


def create_display_window(window_name: str, width: int = 1100, height: int = 540) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    cv2.waitKey(1)


def extract_segmented_piece(
    frame_bgr: np.ndarray,
    seg_model: YOLO,
    size: int = 256,
    conf_threshold: float = 0.70,
    pad: int = 12,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    results = seg_model.predict(frame_bgr, conf=conf_threshold, verbose=False)
    result = results[0]

    if result.masks is None or len(result.boxes) == 0:
        return None

    best_idx = int(result.boxes.conf.argmax())
    x1, y1, x2, y2 = map(int, result.boxes.xyxy[best_idx].tolist())

    h, w = frame_bgr.shape[:2]
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    raw_mask = result.masks.data[best_idx].cpu().numpy()
    full_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    crop_mask = (full_mask[cy1:cy2, cx1:cx2] > 0.5).astype(np.uint8)

    crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    isolated = np.full_like(crop_bgr, 128)
    isolated[crop_mask == 1] = crop_bgr[crop_mask == 1]

    crop_h, crop_w = isolated.shape[:2]
    scale = min(size / crop_w, size / crop_h)
    new_w = max(1, round(crop_w * scale))
    new_h = max(1, round(crop_h * scale))
    resized = cv2.resize(isolated, (new_w, new_h), interpolation=cv2.INTER_AREA)

    standardized = np.full((size, size, 3), 128, dtype=np.uint8)
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    standardized[top:top + new_h, left:left + new_w] = resized

    return standardized, (cx1, cy1, cx2 - cx1, cy2 - cy1)


def save_ae_sample(crop_256: np.ndarray, total_saved: int, val_every: int = 5) -> Path:
    target_dir = AE_VAL_DIR if (total_saved % val_every == 0) else AE_TRAIN_DIR
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = target_dir / f"ok_{timestamp}_{total_saved:04d}.png"
    cv2.imwrite(str(out_path), crop_256)
    return out_path


def build_preview(
    frame_bgr: np.ndarray,
    crop_256: np.ndarray | None,
    bbox: tuple[int, int, int, int] | None,
    saved_count: int,
    auto_mode: bool,
    flash_frames: int,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    if bbox is not None:
        bx, by, bw, bh = bbox
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 220, 0), 2)

    mode_text = f"AUTO ({SNAP_TIME})" if auto_mode else "MANUAL (SPACE)"
    det_text = "LOCKED" if crop_256 is not None else "NO PIECE"
    status = f"OK Samples: {saved_count} | {det_text} | {mode_text} | [SPACE] Snap [A] Auto [Q] Quit"

    cv2.rectangle(canvas, (16, 16), (1080, 58), (20, 20, 20), thickness=cv2.FILLED)
    cv2.putText(
        canvas,
        status,
        (28, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Embed the 256x256 segmented preview in the top-right corner
    preview_tile = crop_256 if crop_256 is not None else np.full((256, 256, 3), 60, dtype=np.uint8)
    h, w = canvas.shape[:2]
    x_off = w - 276
    y_off = 20
    canvas[y_off:y_off + 256, x_off:x_off + 256] = preview_tile
    cv2.rectangle(canvas, (x_off, y_off), (x_off + 256, y_off + 256), (255, 255, 255), 2)

    if flash_frames > 0:
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (0, 220, 0), thickness=8)

    return canvas


def process_stream_loop(get_frame_fn, cleanup_fn, seg_model: YOLO, window_name: str) -> int:
    create_display_window(window_name)
    saved_count = len(list(AE_TRAIN_DIR.glob("*.png"))) + len(list(AE_VAL_DIR.glob("*.png")))
    auto_mode = False
    last_auto_save = 0.0
    flash_frames = 0

    try:
        while True:
            frame_bgr = get_frame_fn()
            if frame_bgr is None:
                break

            extracted = extract_segmented_piece(frame_bgr, seg_model, size=256, conf_threshold=0.70)
            crop_256 = extracted[0] if extracted is not None else None
            bbox = extracted[1] if extracted is not None else None

            now = time.monotonic()
            should_save = auto_mode and (now - last_auto_save >= SNAP_TIME)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                should_save = True
            elif key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                last_auto_save = now
            elif key in (ord("q"), ord("Q"), 27):
                break

            if should_save and crop_256 is not None:
                saved_count += 1
                out_path = save_ae_sample(crop_256, saved_count)
                last_auto_save = now
                flash_frames = 2
                print(f"[{saved_count}] Saved {out_path.relative_to(PROJECT_ROOT)}")

            preview = build_preview(frame_bgr, crop_256, bbox, saved_count, auto_mode, flash_frames)
            if flash_frames > 0:
                flash_frames -= 1

            cv2.imshow(window_name, preview)
    finally:
        cleanup_fn()
        cv2.destroyAllWindows()

    return saved_count


def run_realsense(seg_model: YOLO, width: int = 1920, height: int = 1080) -> int:
    import pyrealsense2 as rs

    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise RuntimeError("No Intel RealSense device detected.")

    usb_type = devices[0].get_info(rs.camera_info.usb_type_descriptor)
    fps = 30 if usb_type.startswith("3.") else 8

    pipeline = rs.pipeline(ctx)
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)

    pipeline.wait_for_frames(timeout_ms=10000)
    for _ in range(14):
        pipeline.wait_for_frames()

    def get_frame() -> np.ndarray | None:
        frameset = pipeline.wait_for_frames()
        color_frame = frameset.get_color_frame()
        return np.asanyarray(color_frame.get_data()) if color_frame else None

    return process_stream_loop(
        get_frame,
        pipeline.stop,
        seg_model,
        "Autoencoder OK Dataset Collector (RealSense D415)",
    )


def run_usb(seg_model: YOLO, device_index: int = 0) -> int:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_DSHOW
    capture = cv2.VideoCapture(device_index, backend)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open USB camera (index {device_index}).")

    def get_frame() -> np.ndarray | None:
        ok, frame = capture.read()
        return frame if ok else None

    return process_stream_loop(
        get_frame,
        capture.release,
        seg_model,
        "Autoencoder OK Dataset Collector (USB)",
    )


def main() -> None:
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"YOLO weights not found at {YOLO_WEIGHTS}")
    
    print(f"Loading YOLO segmentation weights from: {YOLO_WEIGHTS}")
    seg_model = YOLO(str(YOLO_WEIGHTS))

    print("1 - Intel RealSense D415")
    print("2 - Generic USB camera")
    choice = input("Select camera source (1 or 2): ").strip()

    if choice == "1":
        total = run_realsense(seg_model)
    elif choice == "2":
        total = run_usb(seg_model)
    else:
        raise ValueError("Invalid option. Enter 1 or 2.")

    print(f"Collection finished. Total OK samples: {total}")


if __name__ == "__main__":
    main()
