from __future__ import annotations

import math

import cv2
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark


# ==============================
# 显示预设区 / Display Preset Zone
# 以后如果你要直接手调画面，就优先改这里。
# Edit this section first whenever you want to tune the visuals by hand.
# ==============================
WINDOW_NAME = "Orbit Hand + Wrist Tracking"
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_COLOR = (245, 245, 245)
PANEL_COLOR = (24, 24, 24)

# 左上角 HUD 在当前基础上再放大 10%，保持三块面板的比例一致。
# Increase the top-left HUD by another 10% from the current size while keeping panel proportions aligned.
HUD_FONT_SCALE = 0.40
HUD_LINE_STEP = 21
HUD_PANEL_PADDING_X = 13
HUD_PANEL_PADDING_Y = 12
HUD_PANEL_MARGIN = 13

# 右下角角度面板单独用一套参数，保证信息多的时候仍然可读。
# Use a dedicated style for the angle panel so it stays readable with dense text.
ANGLE_FONT_SCALE = 0.37
ANGLE_LINE_STEP = 20
ANGLE_PANEL_PADDING_X = 14
ANGLE_PANEL_PADDING_Y = 13
ANGLE_PANEL_MARGIN = 18

# 左下角位置面板显示左手全部节点相对右手手腕的位置，因此用更紧凑的排版。
# The bottom-left position panel lists all left-hand points relative to the right wrist, so it uses a tighter layout.
POSITION_FONT_SCALE = 0.32
POSITION_LINE_STEP = 14
POSITION_PANEL_PADDING_X = 13
POSITION_PANEL_PADDING_Y = 11
POSITION_PANEL_MARGIN = 18

# 右上角手势状态面板专门用来显示当前是否识别到“点赞”。
# The top-right gesture panel is dedicated to showing the current gesture state.
GESTURE_FONT_SCALE = 0.34
GESTURE_LINE_STEP = 17
GESTURE_PANEL_PADDING_X = 12
GESTURE_PANEL_PADDING_Y = 10
GESTURE_PANEL_MARGIN = 16
GESTURE_OK_COLOR = (120, 245, 150)
GESTURE_WAIT_COLOR = (210, 210, 210)

# 手部标记整体缩细 20%。
# Make hand annotations 20% slimmer overall.
BONE_THICKNESS = 2
WRIST_OUTER_RADIUS = 6
WRIST_INNER_RADIUS = 4
JOINT_OUTER_RADIUS = 5
JOINT_INNER_RADIUS = 2
LABEL_FONT_SCALE = 0.31
LABEL_LINE_THICKNESS = 1
HAND_TITLE_FONT_SCALE = 0.48

WRIST = HandLandmark.WRIST.value
THUMB_CMC = HandLandmark.THUMB_CMC.value
THUMB_MCP = HandLandmark.THUMB_MCP.value
THUMB_IP = HandLandmark.THUMB_IP.value
THUMB_TIP = HandLandmark.THUMB_TIP.value
INDEX_MCP = HandLandmark.INDEX_FINGER_MCP.value
INDEX_PIP = HandLandmark.INDEX_FINGER_PIP.value
INDEX_DIP = HandLandmark.INDEX_FINGER_DIP.value
INDEX_TIP = HandLandmark.INDEX_FINGER_TIP.value
MIDDLE_MCP = HandLandmark.MIDDLE_FINGER_MCP.value
MIDDLE_PIP = HandLandmark.MIDDLE_FINGER_PIP.value
MIDDLE_DIP = HandLandmark.MIDDLE_FINGER_DIP.value
MIDDLE_TIP = HandLandmark.MIDDLE_FINGER_TIP.value
RING_MCP = HandLandmark.RING_FINGER_MCP.value
RING_PIP = HandLandmark.RING_FINGER_PIP.value
RING_DIP = HandLandmark.RING_FINGER_DIP.value
RING_TIP = HandLandmark.RING_FINGER_TIP.value
PINKY_MCP = HandLandmark.PINKY_MCP.value
PINKY_PIP = HandLandmark.PINKY_PIP.value
PINKY_DIP = HandLandmark.PINKY_DIP.value
PINKY_TIP = HandLandmark.PINKY_TIP.value

LANDMARK_NAMES = {landmark.value: landmark.name for landmark in HandLandmark}
LANDMARK_SHORT_NAMES = {
    WRIST: "WRT",
    THUMB_CMC: "TCMC",
    THUMB_MCP: "TMCP",
    THUMB_IP: "TIP",
    THUMB_TIP: "TTIP",
    INDEX_MCP: "IMCP",
    INDEX_PIP: "IPIP",
    INDEX_DIP: "IDIP",
    INDEX_TIP: "ITIP",
    MIDDLE_MCP: "MMCP",
    MIDDLE_PIP: "MPIP",
    MIDDLE_DIP: "MDIP",
    MIDDLE_TIP: "MTIP",
    RING_MCP: "RMCP",
    RING_PIP: "RPIP",
    RING_DIP: "RDIP",
    RING_TIP: "RTIP",
    PINKY_MCP: "PMCP",
    PINKY_PIP: "PPIP",
    PINKY_DIP: "PDIP",
    PINKY_TIP: "PTIP",
}

ANGLE_GROUPS = (
    ("Thumb", ((THUMB_CMC, "CMC"), (THUMB_MCP, "MCP"), (THUMB_IP, "IP"), (THUMB_TIP, "TIP"))),
    ("Index", ((INDEX_MCP, "MCP"), (INDEX_PIP, "PIP"), (INDEX_DIP, "DIP"), (INDEX_TIP, "TIP"))),
    ("Middle", ((MIDDLE_MCP, "MCP"), (MIDDLE_PIP, "PIP"), (MIDDLE_DIP, "DIP"), (MIDDLE_TIP, "TIP"))),
    ("Ring", ((RING_MCP, "MCP"), (RING_PIP, "PIP"), (RING_DIP, "DIP"), (RING_TIP, "TIP"))),
    ("Pinky", ((PINKY_MCP, "MCP"), (PINKY_PIP, "PIP"), (PINKY_DIP, "DIP"), (PINKY_TIP, "TIP"))),
)

# 每一组连接都对应一类“骨头”颜色，方便后面单独调视觉风格。
# Each connection group maps to one bone color for easier visual tuning later.
BONE_GROUPS = (
    (
        "palm",
        (0, 215, 255),
        [
            (WRIST, THUMB_CMC),
            (THUMB_CMC, INDEX_MCP),
            (INDEX_MCP, MIDDLE_MCP),
            (MIDDLE_MCP, RING_MCP),
            (RING_MCP, PINKY_MCP),
            (PINKY_MCP, WRIST),
        ],
    ),
    (
        "thumb",
        (90, 170, 255),
        [
            (THUMB_CMC, THUMB_MCP),
            (THUMB_MCP, THUMB_IP),
            (THUMB_IP, THUMB_TIP),
        ],
    ),
    (
        "index",
        (255, 200, 70),
        [
            (INDEX_MCP, INDEX_PIP),
            (INDEX_PIP, INDEX_DIP),
            (INDEX_DIP, INDEX_TIP),
        ],
    ),
    (
        "middle",
        (100, 255, 120),
        [
            (MIDDLE_MCP, MIDDLE_PIP),
            (MIDDLE_PIP, MIDDLE_DIP),
            (MIDDLE_DIP, MIDDLE_TIP),
        ],
    ),
    (
        "ring",
        (255, 120, 215),
        [
            (RING_MCP, RING_PIP),
            (RING_PIP, RING_DIP),
            (RING_DIP, RING_TIP),
        ],
    ),
    (
        "pinky",
        (120, 185, 255),
        [
            (PINKY_MCP, PINKY_PIP),
            (PINKY_PIP, PINKY_DIP),
            (PINKY_DIP, PINKY_TIP),
        ],
    ),
)

JOINT_COLORS = {}
for _, color, connections in BONE_GROUPS:
    for start_idx, end_idx in connections:
        JOINT_COLORS.setdefault(start_idx, color)
        JOINT_COLORS.setdefault(end_idx, color)
JOINT_COLORS[WRIST] = (0, 235, 255)


class HandDisplay:
    # 显示器只关心“怎么画”，完全不碰检测参数和模型细节。
    # The display layer only cares about rendering and ignores tracking internals.
    def __init__(
        self,
        show_labels: bool = False,
        window_name: str = WINDOW_NAME,
        window_width: int = 1280,
        window_height: int = 720,
    ) -> None:
        self.show_labels = show_labels
        self.window_name = window_name

        # 直接固定窗口尺寸，这样屏幕上看到的就是指定的像素大小。
        # Keep the window at a fixed size so the on-screen result matches the preset exactly.
        self.window_width = max(window_width, 1)
        self.window_height = max(window_height, 1)
        self._window_initialized = False

    def toggle_labels(self) -> None:
        # 标签开关单独收口，主程序不需要直接改内部状态。
        # Keep label toggling encapsulated so the main loop stays clean.
        self.show_labels = not self.show_labels

    def prepare_display_frame(self, frame):
        # 所有显示元素都画在最终显示尺寸上，避免原始高分辨率图像再缩小时让 UI 突然变迷你。
        # Draw all overlays on the final display-sized frame so shrinking a high-res source does not make the UI tiny.
        return cv2.resize(
            frame,
            (self.window_width, self.window_height),
            interpolation=cv2.INTER_AREA,
        )

    def annotate_hand(
        self,
        frame,
        hand_landmarks,
        handedness_label: str | None,
    ) -> None:
        # 先把归一化坐标映射到像素坐标，再统一绘制骨架和关节。
        # Convert normalized coordinates to pixels before drawing bones and joints.
        height, width = frame.shape[:2]
        points = self._to_pixel_points(hand_landmarks, width, height)

        self._draw_bones(frame, points)
        self._draw_joints(frame, points)

        wrist_x, wrist_y = points[WRIST]
        hand_title = handedness_label or "hand"
        cv2.putText(
            frame,
            f"{hand_title} | wrist + 21 joints",
            (wrist_x + 12, wrist_y + 20),
            FONT,
            HAND_TITLE_FONT_SCALE,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

    def draw_status(self, frame, hand_count: int, max_hands: int, fps: float) -> None:
        # 左上角状态区统一在一个方法里维护，避免主循环拼 UI 文本。
        # Keep the HUD in one method so the main loop does not assemble UI text.
        lines = [
            "Orbit hand + wrist tracking",
            f"Detected hands: {hand_count}/{max_hands} | FPS: {fps:.1f}",
            "ESC quit | L labels on/off | M mirror on/off",
            "Points = joints, lines = bones",
        ]
        panel_width, panel_height, baseline_y = self._measure_text_block(
            lines,
            font_scale=HUD_FONT_SCALE,
            line_step=HUD_LINE_STEP,
            padding_x=HUD_PANEL_PADDING_X,
            padding_y=HUD_PANEL_PADDING_Y,
        )
        panel_x = HUD_PANEL_MARGIN
        panel_y = HUD_PANEL_MARGIN
        self._draw_translucent_panel(frame, (panel_x, panel_y), (panel_width, panel_height))
        self._draw_multiline_text(
            frame,
            lines,
            (panel_x + HUD_PANEL_PADDING_X, panel_y + baseline_y),
            font_scale=HUD_FONT_SCALE,
            line_step=HUD_LINE_STEP,
        )

    def draw_right_hand_gesture(self, frame, gesture_result) -> None:
        # 右上角也统一走 OpenCV 英文文本，避免单独字体链路导致再次出问题。
        # Keep the gesture panel on the same OpenCV ASCII path as the other panels for maximum stability.
        lines = getattr(gesture_result, "display_lines", ["Right gesture", "Unavailable"])
        panel_width, panel_height, baseline_y = self._measure_text_block(
            lines,
            font_scale=GESTURE_FONT_SCALE,
            line_step=GESTURE_LINE_STEP,
            padding_x=GESTURE_PANEL_PADDING_X,
            padding_y=GESTURE_PANEL_PADDING_Y,
        )
        frame_width = frame.shape[1]
        panel_x = max(frame_width - panel_width - GESTURE_PANEL_MARGIN, 0)
        panel_y = GESTURE_PANEL_MARGIN
        self._draw_translucent_panel(frame, (panel_x, panel_y), (panel_width, panel_height))

        status_color = GESTURE_OK_COLOR if getattr(gesture_result, "matched", False) else GESTURE_WAIT_COLOR
        line_colors = [status_color if idx == 1 else TEXT_COLOR for idx, _ in enumerate(lines)]
        self._draw_multiline_text(
            frame,
            lines,
            (panel_x + GESTURE_PANEL_PADDING_X, panel_y + baseline_y),
            font_scale=GESTURE_FONT_SCALE,
            line_step=GESTURE_LINE_STEP,
            line_colors=line_colors,
        )

    def draw_right_hand_angles(self, frame, hand_landmarks) -> None:
        # 右下角显示右手各节点相对手腕的角度，方便后面直接接控制映射。
        # Show each right-hand joint angle relative to the wrist so it can feed later control mapping.
        lines = self._build_right_hand_angle_lines(frame, hand_landmarks)
        panel_width, panel_height, baseline_y = self._measure_text_block(
            lines,
            font_scale=ANGLE_FONT_SCALE,
            line_step=ANGLE_LINE_STEP,
            padding_x=ANGLE_PANEL_PADDING_X,
            padding_y=ANGLE_PANEL_PADDING_Y,
        )
        frame_height, frame_width = frame.shape[:2]
        panel_x = max(frame_width - panel_width - ANGLE_PANEL_MARGIN, 0)
        panel_y = max(frame_height - panel_height - ANGLE_PANEL_MARGIN, 0)
        self._draw_translucent_panel(frame, (panel_x, panel_y), (panel_width, panel_height))
        self._draw_multiline_text(
            frame,
            lines,
            (panel_x + ANGLE_PANEL_PADDING_X, panel_y + baseline_y),
            font_scale=ANGLE_FONT_SCALE,
            line_step=ANGLE_LINE_STEP,
        )

    def draw_left_hand_relative_positions(self, frame, right_hand_landmarks, left_hand_landmarks) -> None:
        # 左下角列出左手全部点相对右手手腕的位移，方便你后面直接做双手关系映射。
        # List all left-hand points relative to the right wrist in the bottom-left corner for later bimanual mapping.
        lines = self._build_left_hand_position_lines(frame, right_hand_landmarks, left_hand_landmarks)
        panel_width, panel_height, baseline_y = self._measure_text_block(
            lines,
            font_scale=POSITION_FONT_SCALE,
            line_step=POSITION_LINE_STEP,
            padding_x=POSITION_PANEL_PADDING_X,
            padding_y=POSITION_PANEL_PADDING_Y,
        )
        frame_height = frame.shape[0]
        panel_x = POSITION_PANEL_MARGIN
        panel_y = max(frame_height - panel_height - POSITION_PANEL_MARGIN, 0)
        self._draw_translucent_panel(frame, (panel_x, panel_y), (panel_width, panel_height))
        self._draw_multiline_text(
            frame,
            lines,
            (panel_x + POSITION_PANEL_PADDING_X, panel_y + baseline_y),
            font_scale=POSITION_FONT_SCALE,
            line_step=POSITION_LINE_STEP,
        )

    def show(self, frame) -> None:
        # 允许窗口显示按比例放大，这样不用强迫摄像头输出更大分辨率。
        # Allow the window to scale independently so camera resolution need not change.
        self._ensure_window(frame)
        cv2.imshow(self.window_name, frame)

    def close(self) -> None:
        # 显示层自己负责清理窗口资源。
        # Let the display layer own its window cleanup.
        cv2.destroyAllWindows()

    def _ensure_window(self, frame) -> None:
        if self._window_initialized:
            return

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.window_name, self.window_width, self.window_height)
        self._window_initialized = True

    def _to_pixel_points(self, hand_landmarks, width: int, height: int) -> list[tuple[int, int]]:
        return [
            (
                self._clamp_pixel(landmark.x * width, width),
                self._clamp_pixel(landmark.y * height, height),
            )
            for landmark in hand_landmarks
        ]

    @staticmethod
    def _clamp_pixel(value: float, upper_bound: int) -> int:
        # 防止关键点超出图像边界，避免绘制时出现索引越界风格的问题。
        # Clamp points to image bounds so drawing stays predictable.
        return max(0, min(int(value), upper_bound - 1))

    @staticmethod
    def _draw_translucent_panel(
        frame, top_left: tuple[int, int], size: tuple[int, int]
    ) -> None:
        x, y = top_left
        width, height = size
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height), PANEL_COLOR, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    @staticmethod
    def _draw_multiline_text(
        frame,
        lines: list[str],
        origin: tuple[int, int],
        font_scale: float = HUD_FONT_SCALE,
        line_step: int = HUD_LINE_STEP,
        line_colors: list[tuple[int, int, int]] | None = None,
    ) -> None:
        x, y = origin
        for idx, line in enumerate(lines):
            line_y = y + idx * line_step
            line_color = line_colors[idx] if line_colors and idx < len(line_colors) else TEXT_COLOR
            cv2.putText(
                frame,
                line,
                (x, line_y),
                FONT,
                font_scale,
                line_color,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _measure_text_block(
        lines: list[str],
        font_scale: float,
        line_step: int,
        padding_x: int,
        padding_y: int,
    ) -> tuple[int, int, int]:
        # 动态测量文字块，避免面板尺寸写死后和新内容打架。
        # Measure the text block dynamically so panel sizing keeps up with new content.
        max_width = 0
        max_height = 0
        max_baseline = 0
        for line in lines:
            (text_width, text_height), baseline = cv2.getTextSize(line, FONT, font_scale, 1)
            max_width = max(max_width, text_width)
            max_height = max(max_height, text_height)
            max_baseline = max(max_baseline, baseline)

        block_width = max_width + padding_x * 2
        block_height = padding_y * 2 + max_height + max_baseline + line_step * max(len(lines) - 1, 0)
        baseline_y = padding_y + max_height
        return block_width, block_height, baseline_y

    @staticmethod
    def _draw_bones(frame, points: list[tuple[int, int]]) -> None:
        # 先画骨架线，再画关节点，视觉层次会更清楚。
        # Draw bones before joints so the landmarks stay visually on top.
        for _, color, connections in BONE_GROUPS:
            for start_idx, end_idx in connections:
                cv2.line(frame, points[start_idx], points[end_idx], color, BONE_THICKNESS, cv2.LINE_AA)

    def _draw_joints(self, frame, points: list[tuple[int, int]]) -> None:
        # 外圈白色、内圈彩色，这样在复杂背景里也更容易看清。
        # Use a white outer ring plus colored inner dot for better visibility.
        for landmark_idx, point in enumerate(points):
            color = JOINT_COLORS.get(landmark_idx, (255, 255, 255))
            outer_radius = WRIST_OUTER_RADIUS if landmark_idx == WRIST else JOINT_OUTER_RADIUS
            inner_radius = WRIST_INNER_RADIUS if landmark_idx == WRIST else JOINT_INNER_RADIUS

            cv2.circle(frame, point, outer_radius, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, point, inner_radius, color, -1, cv2.LINE_AA)

            if not self.show_labels:
                continue

            label = LANDMARK_NAMES.get(landmark_idx, str(landmark_idx))
            cv2.putText(
                frame,
                f"{landmark_idx}:{label}",
                (point[0] + 7, point[1] - 7),
                FONT,
                LABEL_FONT_SCALE,
                color,
                LABEL_LINE_THICKNESS,
                cv2.LINE_AA,
            )

    def _build_right_hand_angle_lines(self, frame, hand_landmarks) -> list[str]:
        if hand_landmarks is None:
            return [
                "Right wrist angles (deg)",
                "Right hand not detected",
            ]

        frame_height, frame_width = frame.shape[:2]
        points = self._to_pixel_points(hand_landmarks, frame_width, frame_height)
        wrist_point = points[WRIST]
        lines = [
            "Right wrist angles (deg)",
            "0=right, +90=up",
        ]

        for finger_name, joints in ANGLE_GROUPS:
            joint_angles = []
            for landmark_idx, short_name in joints:
                angle = self._compute_relative_angle(wrist_point, points[landmark_idx])
                joint_angles.append(f"{short_name}:{angle:+06.1f}")
            lines.append(f"{finger_name}: {' '.join(joint_angles)}")

        return lines

    def _build_left_hand_position_lines(self, frame, right_hand_landmarks, left_hand_landmarks) -> list[str]:
        if right_hand_landmarks is None:
            return [
                "Left pts rel Right wrist",
                "Right hand not detected",
            ]

        if left_hand_landmarks is None:
            return [
                "Left pts rel Right wrist",
                "Left hand not detected",
            ]

        frame_height, frame_width = frame.shape[:2]
        right_points = self._to_pixel_points(right_hand_landmarks, frame_width, frame_height)
        left_points = self._to_pixel_points(left_hand_landmarks, frame_width, frame_height)
        right_wrist = right_points[WRIST]
        lines = [
            "Left pts rel Right wrist",
            "dx=right+, dy=up+",
        ]

        for landmark_idx, left_point in enumerate(left_points):
            dx = left_point[0] - right_wrist[0]
            dy = right_wrist[1] - left_point[1]
            short_name = LANDMARK_SHORT_NAMES.get(landmark_idx, str(landmark_idx))
            lines.append(f"{short_name:>4} dx:{dx:+4d} dy:{dy:+4d}")

        return lines

    @staticmethod
    def _compute_relative_angle(origin: tuple[int, int], point: tuple[int, int]) -> float:
        # 以手腕为原点，用屏幕坐标计算极角；这里把“向上”定义成正角度。
        # Compute the polar angle from the wrist in screen space, with upward treated as positive.
        dx = point[0] - origin[0]
        dy = origin[1] - point[1]
        return math.degrees(math.atan2(dy, dx))
