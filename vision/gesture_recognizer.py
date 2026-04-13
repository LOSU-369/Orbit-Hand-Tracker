from __future__ import annotations

import math
import time
from dataclasses import dataclass

from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark


# Gesture presets / 手势预设
# Keep the hold time in code so you can tune it directly later. / 把保持时长直接写在代码里，后面你可以自己手改。
HOLD_DURATION_SECONDS = 1.0
HOLD_SOFT_SCORE = 0.52
HOLD_START_SCORE = 0.58
HOLD_MARGIN_SCORE = 0.04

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

NON_THUMB_FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

GESTURE_DISPLAY_NAMES = {
    "NO_RIGHT_HAND": "No right hand",
    "UNKNOWN": "Unknown",
    "THUMBS_UP": "Thumbs up",
    "FINGER_HEART": "Finger heart",
    "PEACE": "Peace",
    "OK": "OK",
    "STOP": "Stop",
}


@dataclass(slots=True)
class FingerState:
    name: str
    tip_to_palm_ratio: float
    pip_angle_deg: float
    dip_angle_deg: float
    direction_deg: float
    extended: bool
    folded: bool

    def is_extendedish(self) -> bool:
        # Accept a slightly softer extended state for live video jitter. / 对实时视频抖动放宽一点“伸直”判断。
        return self.extended or (
            self.tip_to_palm_ratio >= 1.02
            and self.pip_angle_deg >= 142.0
            and self.dip_angle_deg >= 142.0
        )

    def is_curledish(self) -> bool:
        # Accept a slightly softer curled state for live video jitter. / 对实时视频抖动放宽一点“卷曲”判断。
        return self.folded or (
            self.tip_to_palm_ratio <= 1.00
            and self.pip_angle_deg <= 165.0
            and self.dip_angle_deg <= 168.0
        )


@dataclass(slots=True)
class ThumbState:
    tip_palm_ratio: float
    wrist_ratio: float
    direction_deg: float
    mcp_angle_deg: float
    ip_angle_deg: float
    extended: bool
    folded: bool
    up: bool
    sideways: bool


@dataclass(slots=True)
class GestureCheck:
    gesture_name: str
    matched: bool
    score: float
    hint: str


@dataclass(slots=True)
class RightHandGestureResult:
    gesture_name: str
    display_name: str
    matched: bool
    score: float
    display_lines: list[str]


class RightHandGestureRecognizer:
    # Use per-frame heuristics plus a hold gate so the robot has reaction time. / 单帧规则外再加一层保持确认，给后续机器人模仿留反应时间。
    def __init__(
        self,
        hold_duration_seconds: float = HOLD_DURATION_SECONDS,
        hold_soft_score: float = HOLD_SOFT_SCORE,
    ) -> None:
        self.hold_duration_seconds = max(hold_duration_seconds, 0.0)
        self.hold_soft_score = hold_soft_score
        self._pending_gesture_name: str | None = None
        self._pending_started_at: float | None = None

    def recognize(
        self,
        hand_landmarks,
        timestamp_seconds: float | None = None,
    ) -> RightHandGestureResult:
        if timestamp_seconds is None:
            timestamp_seconds = time.perf_counter()

        if hand_landmarks is None:
            self._reset_hold()
            return self._build_result(
                "NO_RIGHT_HAND",
                matched=False,
                score=0.0,
                line3=f"hold: 0.00/{self.hold_duration_seconds:.2f}s",
                line4="state: unavailable",
            )

        points = [(landmark.x, landmark.y, landmark.z) for landmark in hand_landmarks]
        palm_center = self._average_points(
            points[WRIST],
            points[INDEX_MCP],
            points[MIDDLE_MCP],
            points[RING_MCP],
            points[PINKY_MCP],
        )
        palm_size = max(
            self._distance_2d(points[WRIST], points[MIDDLE_MCP]),
            self._distance_2d(points[INDEX_MCP], points[PINKY_MCP]),
            1e-6,
        )

        finger_states = {
            finger_name: self._analyze_finger(points, finger_name, indices, palm_center, palm_size)
            for finger_name, indices in NON_THUMB_FINGERS.items()
        }
        thumb_state = self._analyze_thumb(points, palm_center, palm_size)

        checks = [
            self._detect_thumbs_up(finger_states, thumb_state),
            self._detect_finger_heart(points, palm_size, finger_states, thumb_state),
            self._detect_peace(points, palm_size, finger_states),
            self._detect_ok(points, palm_size, finger_states, thumb_state),
            self._detect_stop(points, palm_size, finger_states, thumb_state),
        ]

        sorted_checks = sorted(checks, key=lambda item: item.score, reverse=True)
        best_check = sorted_checks[0]
        second_best_score = sorted_checks[1].score if len(sorted_checks) > 1 else 0.0
        hard_matches = [item for item in checks if item.matched]
        candidate = max(hard_matches, key=lambda item: item.score) if hard_matches else None

        # If one gesture is clearly the best, let it enter the hold stage earlier. / 如果某个手势明显最像，就允许更早进入保持计时。
        if candidate is None and best_check.score >= HOLD_START_SCORE and (best_check.score - second_best_score) >= HOLD_MARGIN_SCORE:
            candidate = GestureCheck(
                gesture_name=best_check.gesture_name,
                matched=False,
                score=best_check.score,
                hint=best_check.hint,
            )

        # Allow the same pending gesture to survive brief score dips. / 允许同一个候选手势在短暂抖动时继续积累保持时间。
        if candidate is None and self._pending_gesture_name == best_check.gesture_name and best_check.score >= self.hold_soft_score:
            candidate = GestureCheck(
                gesture_name=best_check.gesture_name,
                matched=False,
                score=best_check.score,
                hint=best_check.hint,
            )

        hold_elapsed = self._update_hold(candidate.gesture_name if candidate else None, timestamp_seconds)
        hold_completed = candidate is not None and hold_elapsed >= self.hold_duration_seconds

        if candidate is not None:
            display_name = GESTURE_DISPLAY_NAMES.get(candidate.gesture_name, candidate.gesture_name)
            line2 = display_name if hold_completed else f"Holding {display_name}"
            return self._build_result(
                candidate.gesture_name,
                matched=hold_completed,
                score=candidate.score,
                line3=f"hold: {min(hold_elapsed, self.hold_duration_seconds):.2f}/{self.hold_duration_seconds:.2f}s",
                line4=f"score: {candidate.score:.2f} | {candidate.hint}",
                display_name_override=display_name,
                line2_override=line2,
            )

        self._reset_hold()
        best_display = GESTURE_DISPLAY_NAMES.get(best_check.gesture_name, best_check.gesture_name)
        return self._build_result(
            "UNKNOWN",
            matched=False,
            score=best_check.score,
            line3=f"best: {best_display}",
            line4=f"score: {best_check.score:.2f} | {best_check.hint}",
        )

    def _analyze_finger(
        self,
        points: list[tuple[float, float, float]],
        finger_name: str,
        indices: tuple[int, int, int, int],
        palm_center: tuple[float, float, float],
        palm_size: float,
    ) -> FingerState:
        mcp_idx, pip_idx, dip_idx, tip_idx = indices
        mcp_point = points[mcp_idx]
        pip_point = points[pip_idx]
        dip_point = points[dip_idx]
        tip_point = points[tip_idx]

        tip_to_palm_ratio = self._distance_2d(tip_point, palm_center) / palm_size
        pip_angle_deg = self._joint_angle(mcp_point, pip_point, dip_point)
        dip_angle_deg = self._joint_angle(pip_point, dip_point, tip_point)
        direction_deg = self._angle_from_origin(mcp_point, tip_point)
        extended = tip_to_palm_ratio >= 1.08 and pip_angle_deg >= 148.0 and dip_angle_deg >= 148.0
        folded = tip_to_palm_ratio <= 0.95 and pip_angle_deg <= 158.0 and dip_angle_deg <= 162.0

        return FingerState(
            name=finger_name,
            tip_to_palm_ratio=tip_to_palm_ratio,
            pip_angle_deg=pip_angle_deg,
            dip_angle_deg=dip_angle_deg,
            direction_deg=direction_deg,
            extended=extended,
            folded=folded,
        )

    def _analyze_thumb(
        self,
        points: list[tuple[float, float, float]],
        palm_center: tuple[float, float, float],
        palm_size: float,
    ) -> ThumbState:
        wrist = points[WRIST]
        thumb_tip = points[THUMB_TIP]
        thumb_mcp = points[THUMB_MCP]
        thumb_ip = points[THUMB_IP]
        thumb_cmc = points[THUMB_CMC]

        tip_palm_ratio = self._distance_2d(thumb_tip, palm_center) / palm_size
        wrist_ratio = self._distance_2d(thumb_tip, wrist) / palm_size
        direction_deg = self._angle_from_origin(wrist, thumb_tip)
        mcp_angle_deg = self._joint_angle(thumb_cmc, thumb_mcp, thumb_ip)
        ip_angle_deg = self._joint_angle(thumb_mcp, thumb_ip, thumb_tip)

        return ThumbState(
            tip_palm_ratio=tip_palm_ratio,
            wrist_ratio=wrist_ratio,
            direction_deg=direction_deg,
            mcp_angle_deg=mcp_angle_deg,
            ip_angle_deg=ip_angle_deg,
            extended=wrist_ratio >= 0.98 and mcp_angle_deg >= 122.0 and ip_angle_deg >= 142.0,
            folded=tip_palm_ratio <= 0.96,
            up=55.0 <= direction_deg <= 125.0,
            sideways=abs(direction_deg) <= 50.0 or abs(direction_deg) >= 130.0,
        )

    def _detect_thumbs_up(
        self,
        finger_states: dict[str, FingerState],
        thumb_state: ThumbState,
    ) -> GestureCheck:
        folded_count = sum(finger_states[name].is_curledish() for name in ("index", "middle", "ring", "pinky"))
        checks = [
            thumb_state.extended,
            thumb_state.up,
            thumb_state.wrist_ratio >= 1.06,
            folded_count >= 3,
        ]
        score = sum(checks) / len(checks)
        hint = f"thumb_up:{int(thumb_state.up)} folded:{folded_count}"
        matched = thumb_state.extended and thumb_state.up and folded_count >= 3 and score >= 0.70
        return GestureCheck("THUMBS_UP", matched, score, hint)

    def _detect_finger_heart(
        self,
        points: list[tuple[float, float, float]],
        palm_size: float,
        finger_states: dict[str, FingerState],
        thumb_state: ThumbState,
    ) -> GestureCheck:
        # Finger-heart should be driven by a straight index finger plus a thumb crossing the index shaft.
        # 比心重点改成“食指伸直 + 拇指跨到食指轴线上”，不再把食指卷曲当成前提。
        index_extended = finger_states["index"].is_extendedish()
        thumb_extended = thumb_state.extended or thumb_state.tip_palm_ratio >= 0.84
        thumb_tip_to_index_shaft = self._distance_point_to_segment_2d(
            points[THUMB_TIP],
            points[INDEX_MCP],
            points[INDEX_TIP],
        ) / palm_size
        thumb_ip_to_index_shaft = self._distance_point_to_segment_2d(
            points[THUMB_IP],
            points[INDEX_MCP],
            points[INDEX_TIP],
        ) / palm_size
        thumb_index_cross_distance = min(thumb_tip_to_index_shaft, thumb_ip_to_index_shaft)
        thumb_tip_index_tip_gap = self._distance_2d(points[THUMB_TIP], points[INDEX_TIP]) / palm_size
        support_not_open = sum(not finger_states[name].is_extendedish() for name in ("middle", "ring", "pinky"))
        checks = [
            index_extended,
            thumb_extended,
            thumb_index_cross_distance <= 0.26,
            thumb_tip_index_tip_gap <= 0.55,
            support_not_open >= 1,
        ]
        score = sum(checks) / len(checks)
        hint = f"cross:{thumb_index_cross_distance:.2f} idx:{int(index_extended)}"
        matched = (
            index_extended
            and thumb_extended
            and thumb_index_cross_distance <= 0.22
            and thumb_tip_index_tip_gap <= 0.50
            and support_not_open >= 1
            and score >= 0.62
        )
        return GestureCheck("FINGER_HEART", matched, score, hint)

    def _detect_peace(
        self,
        points: list[tuple[float, float, float]],
        palm_size: float,
        finger_states: dict[str, FingerState],
    ) -> GestureCheck:
        index_middle_gap = self._distance_2d(points[INDEX_TIP], points[MIDDLE_TIP]) / palm_size
        v_angle = self._angle_difference_deg(
            finger_states["index"].direction_deg,
            finger_states["middle"].direction_deg,
        )
        folded_pair = sum(finger_states[name].is_curledish() for name in ("ring", "pinky"))
        checks = [
            finger_states["index"].is_extendedish(),
            finger_states["middle"].is_extendedish(),
            folded_pair >= 1,
            index_middle_gap >= 0.22,
            5.0 <= v_angle <= 55.0,
        ]
        score = sum(checks) / len(checks)
        hint = f"V:{v_angle:.0f} gap:{index_middle_gap:.2f}"
        matched = (
            finger_states["index"].is_extendedish()
            and finger_states["middle"].is_extendedish()
            and folded_pair >= 1
            and index_middle_gap >= 0.20
            and 5.0 <= v_angle <= 60.0
            and score >= 0.60
        )
        return GestureCheck("PEACE", matched, score, hint)

    def _detect_ok(
        self,
        points: list[tuple[float, float, float]],
        palm_size: float,
        finger_states: dict[str, FingerState],
        thumb_state: ThumbState,
    ) -> GestureCheck:
        circle_gap = min(
            self._distance_2d(points[THUMB_TIP], points[INDEX_TIP]),
            self._distance_2d(points[THUMB_TIP], points[INDEX_DIP]),
        ) / palm_size
        trailing_extended = sum(finger_states[name].is_extendedish() for name in ("middle", "ring", "pinky"))
        trailing_parallel = self._direction_spread_deg(
            [finger_states["middle"], finger_states["ring"], finger_states["pinky"]]
        )
        checks = [
            circle_gap <= 0.34,
            not finger_states["index"].extended,
            trailing_extended >= 2,
            trailing_parallel <= 35.0,
            thumb_state.extended or thumb_state.tip_palm_ratio >= 0.92,
        ]
        score = sum(checks) / len(checks)
        hint = f"circle:{circle_gap:.2f} spread:{trailing_parallel:.0f}"
        matched = (
            circle_gap <= 0.30
            and trailing_extended >= 2
            and trailing_parallel <= 40.0
            and not finger_states["index"].extended
            and score >= 0.60
        )
        return GestureCheck("OK", matched, score, hint)

    def _detect_stop(
        self,
        points: list[tuple[float, float, float]],
        palm_size: float,
        finger_states: dict[str, FingerState],
        thumb_state: ThumbState,
    ) -> GestureCheck:
        index_extended = finger_states["index"].is_extendedish()
        middle_extended = finger_states["middle"].is_extendedish()
        ring_extended = finger_states["ring"].is_extendedish()
        pinky_extended = finger_states["pinky"].is_extendedish()
        non_thumb_extended = sum((index_extended, middle_extended, ring_extended, pinky_extended))
        parallel_spread = self._direction_spread_deg(
            [finger_states["index"], finger_states["middle"], finger_states["ring"], finger_states["pinky"]]
        )
        adjacent_tip_gap = max(
            self._distance_2d(points[INDEX_TIP], points[MIDDLE_TIP]),
            self._distance_2d(points[MIDDLE_TIP], points[RING_TIP]),
            self._distance_2d(points[RING_TIP], points[PINKY_TIP]),
        ) / palm_size
        tip_column_width = (
            max(points[INDEX_TIP][0], points[MIDDLE_TIP][0], points[RING_TIP][0], points[PINKY_TIP][0])
            - min(points[INDEX_TIP][0], points[MIDDLE_TIP][0], points[RING_TIP][0], points[PINKY_TIP][0])
        ) / max(palm_size, 1e-6)
        checks = [
            index_extended,
            middle_extended,
            non_thumb_extended >= 3,
            parallel_spread <= 38.0,
            adjacent_tip_gap <= 0.78,
            tip_column_width <= 0.95,
            thumb_state.folded or thumb_state.tip_palm_ratio <= 1.05,
        ]
        score = sum(checks) / len(checks)
        hint = f"parallel:{parallel_spread:.0f} gap:{adjacent_tip_gap:.2f} col:{tip_column_width:.2f}"
        matched = (
            index_extended
            and middle_extended
            and non_thumb_extended >= 3
            and parallel_spread <= 42.0
            and adjacent_tip_gap <= 0.85
            and tip_column_width <= 1.05
            and score >= 0.57
        )
        return GestureCheck("STOP", matched, score, hint)

    def _build_result(
        self,
        gesture_name: str,
        matched: bool,
        score: float,
        line3: str,
        line4: str,
        display_name_override: str | None = None,
        line2_override: str | None = None,
    ) -> RightHandGestureResult:
        display_name = display_name_override or GESTURE_DISPLAY_NAMES.get(gesture_name, gesture_name)
        line2 = line2_override or display_name
        return RightHandGestureResult(
            gesture_name=gesture_name,
            display_name=display_name,
            matched=matched,
            score=score,
            display_lines=[
                "Right gesture",
                line2,
                line3,
                line4,
            ],
        )

    def _update_hold(self, candidate_name: str | None, timestamp_seconds: float) -> float:
        if not candidate_name:
            self._reset_hold()
            return 0.0

        if self._pending_gesture_name != candidate_name or self._pending_started_at is None:
            self._pending_gesture_name = candidate_name
            self._pending_started_at = timestamp_seconds
            return 0.0

        return max(timestamp_seconds - self._pending_started_at, 0.0)

    def _reset_hold(self) -> None:
        self._pending_gesture_name = None
        self._pending_started_at = None

    @staticmethod
    def _direction_spread_deg(finger_states: list[FingerState]) -> float:
        if len(finger_states) <= 1:
            return 0.0

        max_spread = 0.0
        for start_index, finger_a in enumerate(finger_states):
            for finger_b in finger_states[start_index + 1 :]:
                max_spread = max(
                    max_spread,
                    RightHandGestureRecognizer._angle_difference_deg(
                        finger_a.direction_deg,
                        finger_b.direction_deg,
                    ),
                )
        return max_spread

    @staticmethod
    def _average_points(*points: tuple[float, float, float]) -> tuple[float, float, float]:
        count = max(len(points), 1)
        sum_x = sum(point[0] for point in points)
        sum_y = sum(point[1] for point in points)
        sum_z = sum(point[2] for point in points)
        return sum_x / count, sum_y / count, sum_z / count

    @staticmethod
    def _distance_2d(point_a: tuple[float, float, float], point_b: tuple[float, float, float]) -> float:
        return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])

    @staticmethod
    def _joint_angle(
        point_a: tuple[float, float, float],
        point_b: tuple[float, float, float],
        point_c: tuple[float, float, float],
    ) -> float:
        # Return the angle at point B; straighter fingers get larger values. / 返回 B 点夹角，越接近 180 度说明越伸直。
        vector_ba = (point_a[0] - point_b[0], point_a[1] - point_b[1])
        vector_bc = (point_c[0] - point_b[0], point_c[1] - point_b[1])
        length_ba = math.hypot(*vector_ba)
        length_bc = math.hypot(*vector_bc)
        if length_ba <= 1e-6 or length_bc <= 1e-6:
            return 180.0

        cosine = (vector_ba[0] * vector_bc[0] + vector_ba[1] * vector_bc[1]) / (length_ba * length_bc)
        cosine = max(-1.0, min(1.0, cosine))
        return math.degrees(math.acos(cosine))

    @staticmethod
    def _angle_from_origin(
        origin: tuple[float, float, float],
        point: tuple[float, float, float],
    ) -> float:
        dx = point[0] - origin[0]
        dy = origin[1] - point[1]
        return math.degrees(math.atan2(dy, dx))

    @staticmethod
    def _angle_difference_deg(angle_a: float, angle_b: float) -> float:
        difference = abs(angle_a - angle_b) % 360.0
        return min(difference, 360.0 - difference)

    @staticmethod
    def _distance_point_to_segment_2d(
        point: tuple[float, float, float],
        segment_start: tuple[float, float, float],
        segment_end: tuple[float, float, float],
    ) -> float:
        # Measure how tightly the thumb lies on the index shaft for finger-heart detection.
        # 这个距离专门用来衡量拇指是否“跨到”食指轴线上，提升比心容错。
        start_x, start_y = segment_start[0], segment_start[1]
        end_x, end_y = segment_end[0], segment_end[1]
        point_x, point_y = point[0], point[1]

        segment_dx = end_x - start_x
        segment_dy = end_y - start_y
        segment_length_squared = segment_dx * segment_dx + segment_dy * segment_dy
        if segment_length_squared <= 1e-9:
            return math.hypot(point_x - start_x, point_y - start_y)

        projection = (
            (point_x - start_x) * segment_dx + (point_y - start_y) * segment_dy
        ) / segment_length_squared
        projection = max(0.0, min(1.0, projection))
        closest_x = start_x + projection * segment_dx
        closest_y = start_y + projection * segment_dy
        return math.hypot(point_x - closest_x, point_y - closest_y)

    @staticmethod
    def _angle_between_points(
        origin: tuple[float, float, float],
        point_a: tuple[float, float, float],
        point_b: tuple[float, float, float],
    ) -> float:
        vector_a = (point_a[0] - origin[0], origin[1] - point_a[1])
        vector_b = (point_b[0] - origin[0], origin[1] - point_b[1])
        length_a = math.hypot(*vector_a)
        length_b = math.hypot(*vector_b)
        if length_a <= 1e-6 or length_b <= 1e-6:
            return 0.0

        cosine = (vector_a[0] * vector_b[0] + vector_a[1] * vector_b[1]) / (length_a * length_b)
        cosine = max(-1.0, min(1.0, cosine))
        return math.degrees(math.acos(cosine))
