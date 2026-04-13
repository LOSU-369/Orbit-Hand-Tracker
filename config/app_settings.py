from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from vision.hand_tracker import HandTrackerConfig


# ==============================
# 用户预设区 / User Preset Zone
# 以后优先改这里，不用每次靠命令行参数调整。
# Edit these values first in the future instead of relying on CLI arguments.
# ==============================
DEFAULT_CAMERA_INDEX = 0
DEFAULT_MAX_HANDS = 2
DEFAULT_FRAME_WIDTH = 2560
DEFAULT_FRAME_HEIGHT = 1440
DEFAULT_INFERENCE_WIDTH = 1280
DEFAULT_INFERENCE_HEIGHT = 720
DEFAULT_CAPTURE_BUFFER_SIZE = 1
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 720
DEFAULT_SHOW_LABELS = False
DEFAULT_SELFIE_VIEW = True
DEFAULT_AUTO_CROP_BLACK_BORDERS = True


# 统一维护应用运行配置，避免把参数细节堆在入口文件里。
# Keep runtime configuration in one place so the entry file stays focused.
@dataclass(slots=True)
class AppConfig:
    tracker: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    show_labels: bool = DEFAULT_SHOW_LABELS
    selfie_view: bool = DEFAULT_SELFIE_VIEW
    # 直接固定显示窗口像素尺寸，避免 scale 在不同输入分辨率下跳变。
    # Use a fixed display size so the window stays stable across different input resolutions.
    window_width: int = DEFAULT_WINDOW_WIDTH
    window_height: int = DEFAULT_WINDOW_HEIGHT


def build_arg_parser() -> argparse.ArgumentParser:
    # 单独构建参数解析器，方便后续扩展或单元测试。
    # Build the CLI parser separately so it is easier to extend and test.
    default_tracker = HandTrackerConfig(
        camera_index=DEFAULT_CAMERA_INDEX,
        max_hands=DEFAULT_MAX_HANDS,
        frame_width=DEFAULT_FRAME_WIDTH,
        frame_height=DEFAULT_FRAME_HEIGHT,
        inference_width=DEFAULT_INFERENCE_WIDTH,
        inference_height=DEFAULT_INFERENCE_HEIGHT,
        capture_buffer_size=DEFAULT_CAPTURE_BUFFER_SIZE,
        auto_crop_black_borders=DEFAULT_AUTO_CROP_BLACK_BORDERS,
    )

    parser = argparse.ArgumentParser(
        description="Realtime hand and wrist tracking with landmark joints and bone overlays."
    )
    parser.set_defaults(
        labels=DEFAULT_SHOW_LABELS,
        no_mirror=not DEFAULT_SELFIE_VIEW,
        no_auto_crop=not DEFAULT_AUTO_CROP_BLACK_BORDERS,
    )
    parser.add_argument("--camera", type=int, default=default_tracker.camera_index, help="Camera index to open.")
    parser.add_argument(
        "--model",
        type=Path,
        default=default_tracker.model_path,
        help="Path to a MediaPipe Hand Landmarker .task model.",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=default_tracker.max_hands,
        help="Maximum number of hands to track.",
    )
    parser.add_argument(
        "--min-detection",
        type=float,
        default=default_tracker.min_detection,
        help="Minimum confidence for the initial hand detection.",
    )
    parser.add_argument(
        "--min-presence",
        type=float,
        default=default_tracker.min_presence,
        help="Minimum confidence for hand presence between frames.",
    )
    parser.add_argument(
        "--min-tracking",
        type=float,
        default=default_tracker.min_tracking,
        help="Minimum confidence for landmark tracking.",
    )
    parser.add_argument("--width", type=int, default=default_tracker.frame_width, help="Camera frame width.")
    parser.add_argument("--height", type=int, default=default_tracker.frame_height, help="Camera frame height.")
    parser.add_argument("--window-width", type=int, default=DEFAULT_WINDOW_WIDTH, help="Displayed OpenCV window width in pixels.")
    parser.add_argument("--window-height", type=int, default=DEFAULT_WINDOW_HEIGHT, help="Displayed OpenCV window height in pixels.")
    parser.add_argument(
        "--labels",
        action="store_true",
        help="Show landmark ids and names from startup.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable selfie-view horizontal flip.",
    )
    parser.add_argument(
        "--no-auto-crop",
        action="store_true",
        help="Disable automatic cropping for abnormal black borders.",
    )
    return parser


def parse_app_config() -> AppConfig:
    # 把命令行参数转换成应用内部配置对象，主程序只消费结构化数据。
    # Convert CLI arguments into structured runtime config for the main loop.
    args = build_arg_parser().parse_args()
    tracker_config = HandTrackerConfig(
        camera_index=args.camera,
        model_path=args.model,
        max_hands=args.max_hands,
        min_detection=args.min_detection,
        min_presence=args.min_presence,
        min_tracking=args.min_tracking,
        frame_width=args.width,
        frame_height=args.height,
        inference_width=DEFAULT_INFERENCE_WIDTH,
        inference_height=DEFAULT_INFERENCE_HEIGHT,
        capture_buffer_size=DEFAULT_CAPTURE_BUFFER_SIZE,
        auto_crop_black_borders=not args.no_auto_crop,
    )
    return AppConfig(
        tracker=tracker_config,
        show_labels=args.labels,
        selfie_view=not args.no_mirror,
        window_width=max(args.window_width, 1),
        window_height=max(args.window_height, 1),
    )
