import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

PROJECT_ROOT = Path.cwd()
CAPTURES_DIR = PROJECT_ROOT / "captures"
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

ROI_V2 = (576, 21, 1344, 1058)


class BoxSmoother:
    def __init__(self, alpha: float = 0.25, max_missing: int = 4):
        self.alpha = alpha
        self.max_missing = max_missing
        self.state: dict[str, list[float]] = {}
        self.missing_count: dict[str, int] = {}

    def update(
        self,
        detections: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]],
    ):
        active_keys = set()
        results = []

        for label, (x, y, w, h), color in detections:
            key = label.split()[-1]
            active_keys.add(key)
            self.missing_count[key] = 0

            if key not in self.state:
                self.state[key] = [float(x), float(y), float(w), float(h)]
            else:
                prev = self.state[key]
                if abs(x - prev[0]) > 120 or abs(y - prev[1]) > 120:
                    self.state[key] = [float(x), float(y), float(w), float(h)]
                else:
                    a = self.alpha
                    self.state[key] = [
                        a * x + (1 - a) * prev[0],
                        a * y + (1 - a) * prev[1],
                        a * w + (1 - a) * prev[2],
                        a * h + (1 - a) * prev[3],
                    ]

            sx, sy, sw, sh = map(round, self.state[key])
            results.append((label, (sx, sy, sw, sh), color))

        for key in list(self.state.keys()):
            if key not in active_keys:
                self.missing_count[key] = self.missing_count.get(key, 0) + 1
                if self.missing_count[key] > self.max_missing:
                    del self.state[key]
                    del self.missing_count[key]

        return results


BOX_SMOOTHER = BoxSmoother(alpha=0.25, max_missing=4)
ASSEMBLY_HISTORY: deque[bool] = deque(maxlen=8)


def check_housing_assembly(
    hsv_frame: np.ndarray,
) -> tuple[bool, list[tuple[int, int, int, int]]]:
    housing_mask = cv2.inRange(hsv_frame, (92, 115, 75), (104, 255, 255))

    open_kernel = np.ones((5, 5), np.uint8)
    close_kernel = np.ones((5, 5), np.uint8)
    housing_mask = cv2.morphologyEx(housing_mask, cv2.MORPH_OPEN, open_kernel)
    housing_mask = cv2.morphologyEx(housing_mask, cv2.MORPH_CLOSE, close_kernel)

    contours, hierarchy = cv2.findContours(
        housing_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return False, []

    outer_indices = []
    outer_boxes = []
    for idx, contour in enumerate(contours):
        if hierarchy[0][idx][3] == -1 and cv2.contourArea(contour) >= 8000:
            outer_indices.append(idx)
            outer_boxes.append(cv2.boundingRect(contour))

    if len(outer_indices) != 1:
        return False, outer_boxes

    main_idx = outer_indices[0]
    main_contour = contours[main_idx]
    real_area = cv2.contourArea(main_contour)
    hull_area = cv2.contourArea(cv2.convexHull(main_contour))
    solidity = real_area / float(hull_area) if hull_area > 0 else 0

    # Case 1: closed rectangle
    if solidity >= 0.88:
        return True, outer_boxes

    # Case 2: lid closed
    has_closed_window_hole = any(
        hierarchy[0][idx][3] == main_idx and cv2.contourArea(contours[idx]) >= 4000
        for idx in range(len(contours))
    )

    return has_closed_window_hole, outer_boxes


def draw_assembly_banner(frame_bgr: np.ndarray, is_ok: bool) -> None:
    text = "OK!" if is_ok else "Defect detected!"
    bg_color = (0, 165, 0) if is_ok else (0, 0, 220)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.95
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)

    pad_x, pad_y = 16, 12
    x1, y1 = 20, 20
    x2, y2 = x1 + text_w + 2 * pad_x, y1 + text_h + 2 * pad_y

    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), bg_color, thickness=cv2.FILLED)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 255, 255), thickness=2)
    cv2.putText(
        frame_bgr,
        text,
        (x1 + pad_x, y1 + pad_y + text_h),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def detect_and_draw_colors(frame_bgr: np.ndarray, min_area: int = 3500) -> np.ndarray:
    annotated_frame = frame_bgr.copy()
    hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    frame_ok, housing_boxes = check_housing_assembly(hsv_frame)
    ASSEMBLY_HISTORY.append(frame_ok)
    stable_ok = sum(ASSEMBLY_HISTORY) >= (len(ASSEMBLY_HISTORY) / 2)

    if not stable_ok:
        for hx, hy, hw, hh in housing_boxes:
            cv2.rectangle(
                annotated_frame, (hx, hy), (hx + hw, hy + hh), (0, 140, 255), 2
            )

    color_ranges = [
        (
            "Red",
            [
                ((0, 145, 70), (8, 255, 255)),
                ((172, 145, 70), (179, 255, 255)),
            ],
        ),
        (
            "Green",
            [
                ((35, 100, 50), (85, 255, 255)),
            ],
        ),
        (
            "Blue",
            [
                ((105, 115, 25), (135, 255, 220)),
            ],
        ),
        (
            "Blue",
            [
                ((92, 115, 75), (104, 255, 255)),
            ],
        ),
    ]

    open_kernel = np.ones((5, 5), np.uint8)
    shrink_kernel = np.ones((7, 7), np.uint8)
    candidates = []

    for base_color, bounds_list in color_ranges:
        color_mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)
        for lower, upper in bounds_list:
            color_mask = cv2.bitwise_or(
                color_mask, cv2.inRange(hsv_frame, lower, upper)
            )

        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, open_kernel)
        color_mask = cv2.erode(color_mask, shrink_kernel, iterations=1)

        contours, _ = cv2.findContours(
            color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            real_area = cv2.contourArea(contour)
            if real_area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            solidity = real_area / float(hull_area) if hull_area > 0 else 0
            extent = real_area / float(w * h)

            if solidity < 0.85 or extent < 0.65:
                continue

            obj_mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)
            cv2.drawContours(obj_mask, [contour], -1, 255, thickness=cv2.FILLED)
            obj_mask = cv2.bitwise_and(obj_mask, color_mask)

            mean_h, mean_s, mean_v, _ = cv2.mean(hsv_frame, mask=obj_mask)
            label, box_color = classify_intensity(base_color, mean_s, mean_v)
            candidates.append((f"{label} (H:{int(mean_h)})", (x, y, w, h), box_color))

    raw_detections = []
    for i, (label, (x1, y1, w1, h1), color) in enumerate(candidates):
        encloses_inner = any(
            i != j
            and x1 <= x2
            and y1 <= y2
            and (x1 + w1) >= (x2 + w2)
            and (y1 + h1) >= (y2 + h2)
            for j, (_, (x2, y2, w2, h2), _) in enumerate(candidates)
        )
        if not encloses_inner:
            raw_detections.append((label, (x1, y1, w1, h1), color))
    # Temporal moving average to stabilize bounding boxes
    smoothed_detections = BOX_SMOOTHER.update(raw_detections)
    for text, (sx, sy, sw, sh), box_color in smoothed_detections:
        cv2.rectangle(annotated_frame, (sx, sy), (sx + sw, sy + sh), box_color, 2)
        cv2.putText(
            annotated_frame,
            text,
            (sx, max(24, sy - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            box_color,
            2,
            cv2.LINE_AA,
        )

    draw_assembly_banner(annotated_frame, stable_ok)

    return annotated_frame


def classify_intensity(
    base_color: str, s: float, v: float
) -> tuple[str, tuple[int, int, int]]:
    color_bgr_map = {
        "Red": (0, 0, 255),
        "Green": (0, 255, 0),
        "Blue": (255, 0, 0),
    }

    if v < 105:
        intensity = "Dark"
    elif v > 180 and s < 145:
        intensity = "Light"
    else:
        intensity = "Medium"

    return f"{intensity} {base_color}", color_bgr_map[base_color]


def prepare_image(
    image_bgr: np.ndarray, roi: tuple[int, int, int, int] = ROI_V2, size: int = 256
):
    x1, y1, x2, y2 = roi
    height, width = image_bgr.shape[:2]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("ROI is out of frame bounds.")

    crop = image_bgr[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]
    scale_factor = min(size / crop_w, size / crop_h)
    new_width = max(1, round(crop_w * scale_factor))
    new_height = max(1, round(crop_h * scale_factor))
    resized = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_AREA)

    standardized = np.full((size, size, 3), 128, dtype=np.uint8)
    left_offset = (size - new_width) // 2
    top_offset = (size - new_height) // 2
    standardized[
        top_offset : top_offset + new_height, left_offset : left_offset + new_width
    ] = resized

    rgb = cv2.cvtColor(standardized, cv2.COLOR_BGR2RGB)
    model_input = rgb.astype(np.float32) / 255.0
    return standardized, model_input


def create_display_window(
    window_name: str, width: int = 960, height: int = 540
) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    cv2.waitKey(1)


def run_realsense_stream(
    width: int = 1920, height: int = 1080, fps: int = 8
) -> list[np.ndarray]:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    pipeline.start(config)
    recorded_frames: list[np.ndarray] = []
    window_name = "SmartBlock Live Feed (RealSense D415)"
    create_display_window(window_name)
    print(f"Streaming RealSense D415 ({width}x{height} @ {fps}fps). Press 'q' to stop.")

    try:
        for _ in range(15):
            pipeline.wait_for_frames()

        while True:
            frameset = pipeline.wait_for_frames()
            color_frame = frameset.get_color_frame()
            if not color_frame:
                continue

            bgr_frame = np.asanyarray(color_frame.get_data())
            annotated = detect_and_draw_colors(bgr_frame)
            recorded_frames.append(annotated)

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    return recorded_frames


def run_usb_stream(device_index: int = 0) -> list[np.ndarray]:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_DSHOW
    capture = cv2.VideoCapture(device_index, backend)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open USB camera (index {device_index}).")

    recorded_frames: list[np.ndarray] = []
    window_name = "SmartBlock Live Feed (USB)"
    create_display_window(window_name)
    print(
        f"Streaming USB camera (index {device_index}). Press 'q' on the video window to stop."
    )

    try:
        while True:
            success, bgr_frame = capture.read()
            if not success:
                print("Failed to grab frame from USB camera.")
                break

            annotated = detect_and_draw_colors(bgr_frame)
            recorded_frames.append(annotated)

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return recorded_frames


def save_recording(frames: list[np.ndarray], fps: int = 30) -> None:
    import av

    if not frames:
        print("No frames captured to save.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = CAPTURES_DIR / f"smartblock_feed_{timestamp}.mp4"
    image_path = CAPTURES_DIR / f"smartblock_last_frame_{timestamp}.png"

    height, width = frames[0].shape[:2]
    even_width = width - (width % 2)
    even_height = height - (height % 2)

    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = even_width
    stream.height = even_height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "fast"}

    for frame in frames:
        cropped = frame[:even_height, :even_width]
        av_frame = av.VideoFrame.from_ndarray(cropped, format="bgr24")
        for packet in stream.encode(av_frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()

    cv2.imwrite(str(image_path), frames[-1])
    print(f"Video saved to: {video_path}")
    print(f"Final frame saved to: {image_path}")


def main() -> None:
    print("Project Root:", PROJECT_ROOT)
    print("1 - Intel RealSense D415 (1080p RGB)")
    print("2 - Generic USB camera")
    choice = input("Select camera source (1 or 2): ").strip()

    if choice == "1":
        frames = run_realsense_stream(width=1920, height=1080, fps=8)
        recording_fps = 8
    elif choice == "2":
        frames = run_usb_stream(0)
        recording_fps = 30
    else:
        raise ValueError("Invalid option. Please enter 1 or 2.")

    if not frames:
        raise RuntimeError("No frames were captured during the session.")

    save_choice = (
        input("Do you want to save the recorded result? (y/n): ").strip().lower()
    )
    if save_choice in ("y", "yes"):
        save_recording(frames, fps=recording_fps)

    last_frame = frames[-1]
    if last_frame.shape[1] >= ROI_V2[2] and last_frame.shape[0] >= ROI_V2[3]:
        image_256, autoencoder_input = prepare_image(last_frame)
        print("Prepared image shape:", image_256.shape)
        print("Autoencoder input shape:", autoencoder_input.shape)
        print("Autoencoder input dtype:", autoencoder_input.dtype)


if __name__ == "__main__":
    main()
