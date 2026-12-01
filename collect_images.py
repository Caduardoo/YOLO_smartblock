import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import time  
from datetime import datetime  
from pathlib import Path  

import cv2  
import numpy as np  

PROJECT_ROOT = Path.cwd()
IMAGES_DIR = PROJECT_ROOT / "dataset" / "yolo" / "images" / "train"
LABELS_DIR = PROJECT_ROOT / "dataset" / "yolo" / "labels" / "train"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)


def create_display_window(window_name: str, width: int = 960, height: int = 540) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    cv2.waitKey(1)


def draw_hud(
    frame_bgr: np.ndarray,
    saved_count: int,
    auto_mode: bool,
    flash_frames: int,
) -> np.ndarray:
    hud = frame_bgr.copy()
    mode_text = "AUTO (0.5s)" if auto_mode else "MANUAL (SPACE)"
    status = f"Saved: {saved_count} | Mode: {mode_text} | [SPACE] Snap  [A] Auto  [Q] Quit"

    cv2.rectangle(hud, (16, 16), (920, 58), (20, 20, 20), thickness=cv2.FILLED)
    cv2.putText(
        hud,
        status,
        (28, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if flash_frames > 0:
        h, w = hud.shape[:2]
        cv2.rectangle(hud, (0, 0), (w - 1, h - 1), (0, 220, 0), thickness=8)

    return hud


def save_clean_frame(clean_bgr: np.ndarray, counter: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"smartblock_{timestamp}_{counter:04d}.png"
    out_path = IMAGES_DIR / filename
    cv2.imwrite(str(out_path), clean_bgr)
    return out_path


def run_realsense_capture(width: int = 1920, height: int = 1080) -> int:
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

    window_name = "YOLO Dataset Collector (RealSense D415)"
    create_display_window(window_name)
    print(f"RealSense D415 connected (USB {usb_type} | {width}x{height} @ {fps}fps).")
    print(f"Saving clean frames to: {IMAGES_DIR}")

    saved_count = len(list(IMAGES_DIR.glob("*.png")))
    auto_mode = False
    last_auto_save = 0.0
    flash_frames = 0

    try:
        pipeline.wait_for_frames(timeout_ms=10000)
        for _ in range(14):
            pipeline.wait_for_frames()

        while True:
            frameset = pipeline.wait_for_frames()
            color_frame = frameset.get_color_frame()
            if not color_frame:
                continue

            clean_frame = np.asanyarray(color_frame.get_data())
            now = time.monotonic()

            should_save = auto_mode and (now - last_auto_save >= 0.5)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                should_save = True
            elif key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                last_auto_save = now
            elif key in (ord("q"), ord("Q"), 27):
                break

            if should_save:
                saved_count += 1
                path = save_clean_frame(clean_frame, saved_count)
                last_auto_save = now
                flash_frames = 3
                print(f"[{saved_count}] Saved {path.name}")

            display = draw_hud(clean_frame, saved_count, auto_mode, flash_frames)
            if flash_frames > 0:
                flash_frames -= 1

            cv2.imshow(window_name, display)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    return saved_count


def run_usb_capture(device_index: int = 0) -> int:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_DSHOW
    capture = cv2.VideoCapture(device_index, backend)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open USB camera (index {device_index}).")

    window_name = "YOLO Dataset Collector (USB)"
    create_display_window(window_name)
    print(f"USB camera connected. Saving clean frames to: {IMAGES_DIR}")

    saved_count = len(list(IMAGES_DIR.glob("*.png")))
    auto_mode = False
    last_auto_save = 0.0
    flash_frames = 0

    try:
        while True:
            success, clean_frame = capture.read()
            if not success:
                break

            now = time.monotonic()
            should_save = auto_mode and (now - last_auto_save >= 0.5)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                should_save = True
            elif key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                last_auto_save = now
            elif key in (ord("q"), ord("Q"), 27):
                break

            if should_save:
                saved_count += 1
                path = save_clean_frame(clean_frame, saved_count)
                last_auto_save = now
                flash_frames = 3
                print(f"[{saved_count}] Saved {path.name}")

            display = draw_hud(clean_frame, saved_count, auto_mode, flash_frames)
            if flash_frames > 0:
                flash_frames -= 1

            cv2.imshow(window_name, display)
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return saved_count


def main() -> None:
    print("1 - Intel RealSense D415")
    print("2 - Generic USB camera")
    choice = input("Select camera source (1 or 2): ").strip()

    if choice == "1":
        total = run_realsense_capture()
    elif choice == "2":
        total = run_usb_capture()
    else:
        raise ValueError("Invalid option. Enter 1 or 2.")

    print(f"Done. Total images in {IMAGES_DIR}: {total}")


if __name__ == "__main__":
    main()
