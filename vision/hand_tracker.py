from __future__ import annotations

import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision


# 模型下载地址放在追踪模块里，因为它属于检测能力本身。
# Keep the model URL inside the tracker module because it belongs to detection.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
RunningMode = vision.RunningMode


# 这个配置对象只描述“如何检测”，不关心显示层。
# This config object only describes how to detect, not how to render.
@dataclass(slots=True)
class HandTrackerConfig:
    camera_index: int = 0
    model_path: Path = DEFAULT_MODEL_PATH
    max_hands: int = 2
    min_detection: float = 0.6
    min_presence: float = 0.5
    min_tracking: float = 0.6
    frame_width: int = 1280
    frame_height: int = 720
    inference_width: int = 1280
    inference_height: int = 720
    capture_buffer_size: int = 1
    auto_crop_black_borders: bool = True


class HandTracker:
    # 追踪器负责模型、摄像头和单帧推理，主程序只调用公开方法。
    # The tracker owns model setup, camera setup, and per-frame inference.
    def __init__(self, config: HandTrackerConfig) -> None:
        self.config = config

    def ensure_model(self) -> Path:
        # 首次运行时自动补齐模型文件，减少手动准备步骤。
        # Download the model on first run so setup stays lightweight.
        model_path = self.config.model_path.resolve()
        if model_path.exists():
            return model_path

        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to: {model_path}")
        try:
            urllib.request.urlretrieve(MODEL_URL, model_path)
        except Exception as exc:
            raise RuntimeError(
                "Failed to download the MediaPipe hand landmarker model. "
                f"Download it manually from {MODEL_URL} and place it at {model_path}."
            ) from exc

        return model_path

    def open_camera(self) -> cv2.VideoCapture:
        # Windows 上优先尝试 DirectShow，通常能更稳地打开摄像头。
        # On Windows we try DirectShow first because it is often more stable.
        camera_index = self.config.camera_index
        if sys.platform.startswith("win"):
            capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if capture.isOpened():
                self._configure_capture(capture)
                return capture
            capture.release()

        capture = cv2.VideoCapture(camera_index)
        self._configure_capture(capture)
        return capture

    def create_landmarker(self) -> HandLandmarker:
        # 把 MediaPipe 初始化封装起来，避免入口文件知道太多细节。
        # Wrap MediaPipe initialization so the entry file stays small.
        model_path = self.ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=self.config.max_hands,
            min_hand_detection_confidence=self.config.min_detection,
            min_hand_presence_confidence=self.config.min_presence,
            min_tracking_confidence=self.config.min_tracking,
        )
        return HandLandmarker.create_from_options(options)

    def normalize_frame(self, frame):
        # 某些摄像头在不兼容分辨率下会返回带大块黑边的画面，这里先做一次自动裁切。
        # Some cameras return heavily padded frames at unsupported resolutions, so crop them first.
        if not self.config.auto_crop_black_borders:
            return frame
        return crop_black_borders(frame)

    def detect_frame(self, landmarker: HandLandmarker, frame):
        # 检测阶段单独走更轻的分辨率，显示仍然保留高清原图。
        # Run detection at a lighter resolution while keeping the displayed frame high-resolution.
        inference_frame = self.prepare_inference_frame(frame)

        # OpenCV 用 BGR，MediaPipe Tasks 用 SRGB，这里做一次格式桥接。
        # OpenCV uses BGR while MediaPipe Tasks expects SRGB, so bridge formats here.
        frame_rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = monotonic_ms()
        return landmarker.detect_for_video(mp_image, timestamp_ms)

    @staticmethod
    def extract_handedness_label(result, hand_index: int) -> str | None:
        # 把 MediaPipe 的分类结果转成适合 UI 直接显示的短文本。
        # Convert MediaPipe classification output into a short UI-friendly label.
        if hand_index >= len(result.handedness):
            return None

        hand_categories = result.handedness[hand_index]
        if not hand_categories:
            return None

        top_category = hand_categories[0]
        return f"{top_category.category_name} {top_category.score:.2f}"

    @staticmethod
    def normalize_handedness_label(handedness_label: str | None, mirrored: bool) -> str | None:
        # 镜像显示时，把左右手标签交换回来，这样界面显示会和真实左右手一致。
        # When the frame is mirrored, swap left/right labels so the UI matches the real left/right hand.
        if handedness_label is None or not mirrored:
            return handedness_label

        if handedness_label.startswith("Left"):
            return handedness_label.replace("Left", "Right", 1)
        if handedness_label.startswith("Right"):
            return handedness_label.replace("Right", "Left", 1)
        return handedness_label

    @staticmethod
    def describe_capture(capture: cv2.VideoCapture) -> str:
        # 启动时打印实际返回的分辨率和编码，方便判断“请求的 4K 是否真的生效”。
        # Print the real capture resolution and codec so we can verify whether 4K was applied.
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((fourcc_value >> (8 * idx)) & 0xFF) for idx in range(4)).strip("\x00")
        if not fourcc:
            fourcc = "UNKNOWN"
        return f"Camera stream: {width}x{height} @ {fps:.1f} FPS | codec={fourcc}"

    def _configure_capture(self, capture: cv2.VideoCapture) -> None:
        # 先请求 MJPG，再请求分辨率；很多高分辨率 USB 摄像头必须这样才不容易糊。
        # Ask for MJPG before requesting resolution because many high-res USB cameras depend on it.
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        capture.set(cv2.CAP_PROP_FOURCC, mjpg)

        # 缓冲区压小一些，减少高分辨率下的画面排队和延迟。
        # Keep the buffer small to reduce queueing and latency at high resolutions.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, self.config.capture_buffer_size)

        # 输入分辨率统一在这里设置，避免散落在别的文件里。
        # Keep capture resolution changes here instead of scattering them elsewhere.
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)

    def prepare_inference_frame(self, frame):
        # 把送进模型的图像按比例缩到预设上限，避免每一帧都直接做 4K 推理。
        # Fit the model input to the preset limit so each frame does not run full 4K inference.
        target_width = max(self.config.inference_width, 1)
        target_height = max(self.config.inference_height, 1)
        frame_height, frame_width = frame.shape[:2]

        scale = min(
            target_width / max(frame_width, 1),
            target_height / max(frame_height, 1),
            1.0,
        )
        if scale >= 0.999:
            return frame

        resized_width = max(int(frame_width * scale), 1)
        resized_height = max(int(frame_height * scale), 1)
        return cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)


def monotonic_ms() -> int:
    # 视频模式要求时间戳单调递增，所以这里统一用单调时钟。
    # Video mode needs monotonically increasing timestamps, so use a monotonic clock.
    return time.monotonic_ns() // 1_000_000


def crop_black_borders(frame, threshold: int = 12, min_crop_ratio: float = 0.15):
    # 只有在黑边很大时才裁切，避免误伤正常的暗背景画面。
    # Only crop when the black border is substantial so normal dark scenes are preserved.
    if frame is None or frame.size == 0:
        return frame

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = gray > threshold
    if not mask.any():
        return frame

    ys, xs = mask.nonzero()
    top, bottom = ys.min(), ys.max() + 1
    left, right = xs.min(), xs.max() + 1

    height, width = frame.shape[:2]
    cropped_width = right - left
    cropped_height = bottom - top
    width_reduction = 1.0 - (cropped_width / max(width, 1))
    height_reduction = 1.0 - (cropped_height / max(height, 1))

    if width_reduction < min_crop_ratio and height_reduction < min_crop_ratio:
        return frame

    return frame[top:bottom, left:right]
