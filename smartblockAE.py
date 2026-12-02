import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import json  
from collections import deque  
from datetime import datetime  
from pathlib import Path  

import cv2  
import numpy as np  
import torch  
from ultralytics import YOLO  

from train_ae import (
    FeatureAutoencoder,
    ResNetFeatureExtractor,
    compute_anomaly_scores,
)

PROJECT_ROOT = Path.cwd()
YOLO_WEIGHTS = PROJECT_ROOT / "runs" / "segment" / "runs" / "segment" / "smartblock_seg" / "weights" / "best.pt"
AE_WEIGHTS = PROJECT_ROOT / "models" / "autoencoder" / "autoencoder_best.pt"
AE_META = PROJECT_ROOT / "models" / "autoencoder" / "threshold.json"
CAPTURES_DIR = PROJECT_ROOT / "captures"
CAPTURES_DIR.mkdir(parents=True, exist_ok=True)


class SmartBlockInspector:

    def __init__(
        self,
        yolo_weights: Path,
        ae_weights: Path,
        ae_meta: Path,
        yolo_conf: float = 0.70,
        history_len: int = 6,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_conf = yolo_conf

        self.seg_model = YOLO(str(yolo_weights))

        meta = json.loads(ae_meta.read_text(encoding="utf-8"))
        self.threshold = float(meta["threshold"])
        self.top_ratio = float(meta.get("top_ratio", 0.05))
        self.input_size = int(meta.get("input_size", 256))

        self.extractor = ResNetFeatureExtractor().to(self.device).eval()
        self.ae_model = FeatureAutoencoder(in_channels=192).to(self.device)
        self.ae_model.load_state_dict(
            torch.load(ae_weights, map_location=self.device, weights_only=True)
        )
        self.ae_model.eval()

        self.ok_history: deque[bool] = deque(maxlen=history_len)


    def _segment_piece(
        self, frame_bgr: np.ndarray, pad: int = 12
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        results = self.seg_model.predict(frame_bgr, conf=self.yolo_conf, verbose=False)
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
        scale = min(self.input_size / crop_w, self.input_size / crop_h)
        new_w = max(1, round(crop_w * scale))
        new_h = max(1, round(crop_h * scale))
        resized = cv2.resize(isolated, (new_w, new_h), interpolation=cv2.INTER_AREA)

        standardized = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
        left = (self.input_size - new_w) // 2
        top = (self.input_size - new_h) // 2
        standardized[top:top + new_h, left:left + new_w] = resized

        return standardized, (cx1, cy1, cx2 - cx1, cy2 - cy1)

    def inspect_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        annotated = frame_bgr.copy()
        extracted = self._segment_piece(frame_bgr)

        if extracted is None:
            self.ok_history.clear()
            self._draw_banner(annotated, status="NO PIECE", is_ok=None, score=None)
            return annotated

        crop_256, (bx, by, bw, bh) = extracted
        rgb = cv2.cvtColor(crop_256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor_in = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat = self.extractor(tensor_in)
            recon_feat = self.ae_model(feat)
            scores_tensor, masked_err = compute_anomaly_scores(
                recon_feat, feat, tensor_in, top_ratio=self.top_ratio
            )
            score = float(scores_tensor.item())
            err_map = masked_err.squeeze(0).cpu().numpy()

        frame_ok = score <= self.threshold
        self.ok_history.append(frame_ok)
        stable_ok = sum(self.ok_history) >= (len(self.ok_history) / 2)

        box_color = (0, 200, 0) if stable_ok else (0, 0, 230)
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), box_color, 3)

        status_text = "OK!" if stable_ok else "Defect detected!"
        self._draw_banner(annotated, status=status_text, is_ok=stable_ok, score=score)
        self._draw_diagnostic_tiles(annotated, crop_256, err_map)

        return annotated

    def _draw_banner(
        self,
        frame_bgr: np.ndarray,
        status: str,
        is_ok: bool | None,
        score: float | None,
    ) -> None:
        if is_ok is None:
            bg_color = (90, 90, 90)
        elif is_ok:
            bg_color = (0, 165, 0)
        else:
            bg_color = (0, 0, 220)

        label = (
            f"{status}  [err: {score:.4f} / thr: {self.threshold:.4f}]"
            if score is not None
            else status
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.85
        thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)

        pad_x, pad_y = 16, 12
        x1, y1 = 20, 20
        x2, y2 = x1 + text_w + 2 * pad_x, y1 + text_h + 2 * pad_y

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), bg_color, thickness=cv2.FILLED)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 255, 255), thickness=2)
        cv2.putText(
            frame_bgr,
            label,
            (x1 + pad_x, y1 + pad_y + text_h),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    def _draw_diagnostic_tiles(
        self, frame_bgr: np.ndarray, crop_256: np.ndarray, err_map: np.ndarray
    ) -> None:
        """Embeds the segmented 256x256 input and reconstruction error heatmap on top-right."""
        norm_err = np.clip((err_map / max(self.threshold * 1.5, 1e-6)) * 255.0, 0, 255).astype(
            np.uint8
        )
        heatmap_bgr = cv2.applyColorMap(norm_err, cv2.COLORMAP_JET)

        tile = 200
        in_tile = cv2.resize(crop_256, (tile, tile), interpolation=cv2.INTER_AREA)
        hm_tile = cv2.resize(heatmap_bgr, (tile, tile), interpolation=cv2.INTER_AREA)

        h, w = frame_bgr.shape[:2]
        if w < (2 * tile + 60) or h < (tile + 60):
            return

        y0 = 20
        x_hm = w - tile - 20
        x_in = x_hm - tile - 12

        frame_bgr[y0:y0 + tile, x_in:x_in + tile] = in_tile
        frame_bgr[y0:y0 + tile, x_hm:x_hm + tile] = hm_tile
        cv2.rectangle(frame_bgr, (x_in, y0), (x_in + tile, y0 + tile), (255, 255, 255), 2)
        cv2.rectangle(frame_bgr, (x_hm, y0), (x_hm + tile, y0 + tile), (255, 255, 255), 2)


def create_display_window(window_name: str, width: int = 1100, height: int = 620) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    cv2.waitKey(1)


def run_realsense_stream(
    inspector: SmartBlockInspector, width: int = 1920, height: int = 1080
) -> tuple[list[np.ndarray], int]:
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

    recorded_frames: list[np.ndarray] = []
    window_name = "SmartBlock Live Inspection (RealSense D415)"
    create_display_window(window_name)
    print(f"Streaming RealSense D415 (USB {usb_type} | {width}x{height} @ {fps}fps). Press 'q' to stop.")

    try:
        pipeline.wait_for_frames(timeout_ms=10000)
        for _ in range(14):
            pipeline.wait_for_frames()

        while True:
            frameset = pipeline.wait_for_frames()
            color_frame = frameset.get_color_frame()
            if not color_frame:
                continue

            bgr_frame = np.asanyarray(color_frame.get_data())
            annotated = inspector.inspect_frame(bgr_frame)
            recorded_frames.append(annotated)

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    return recorded_frames, fps


def run_usb_stream(inspector: SmartBlockInspector, device_index: int = 0) -> list[np.ndarray]:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_DSHOW
    capture = cv2.VideoCapture(device_index, backend)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    if not capture.isOpened():
        raise RuntimeError(f"Could not open USB camera (index {device_index}).")

    recorded_frames: list[np.ndarray] = []
    window_name = "SmartBlock Live Inspection (USB)"
    create_display_window(window_name)
    print(f"Streaming USB camera (index {device_index}). Press 'q' to stop.")

    try:
        while True:
            success, bgr_frame = capture.read()
            if not success:
                break

            annotated = inspector.inspect_frame(bgr_frame)
            recorded_frames.append(annotated)

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return recorded_frames


def save_recording(frames: list[np.ndarray], fps: int = 30) -> None:
    import av

    if not frames:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = CAPTURES_DIR / f"smartblock_ae_{timestamp}.mp4"
    image_path = CAPTURES_DIR / f"smartblock_ae_last_{timestamp}.png"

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
    for required in (YOLO_WEIGHTS, AE_WEIGHTS, AE_META):
        if not required.exists():
            raise FileNotFoundError(f"Required model artifact not found: {required}")

    inspector = SmartBlockInspector(
        yolo_weights=YOLO_WEIGHTS,
        ae_weights=AE_WEIGHTS,
        ae_meta=AE_META,
        yolo_conf=0.70,
    )
    print(f"Loaded YOLO-seg + Autoencoder (threshold={inspector.threshold:.5f})")

    print("1 - Intel RealSense D415")
    print("2 - Generic USB camera")
    choice = input("Select camera source (1 or 2): ").strip()

    if choice == "1":
        frames, rec_fps = run_realsense_stream(inspector)
    elif choice == "2":
        frames = run_usb_stream(inspector, 0)
        rec_fps = 30
    else:
        raise ValueError("Invalid option. Enter 1 or 2.")

    if not frames:
        raise RuntimeError("No frames captured.")

    save_choice = input("Save recorded inspection video? (y/n): ").strip().lower()
    if save_choice in ("y", "yes"):
        save_recording(frames, fps=rec_fps)


if __name__ == "__main__":
    main()
