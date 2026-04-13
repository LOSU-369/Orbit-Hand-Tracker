from __future__ import annotations

import time

import cv2

from config import parse_app_config
from vision import HandDisplay, HandTracker, RightHandGestureRecognizer


def main() -> None:
    # 入口层只负责“串流程”，不再承担配置细节和显示实现。
    # The entry layer only orchestrates the app and avoids config or rendering details.
    app_config = parse_app_config()
    display = HandDisplay(
        show_labels=app_config.show_labels,
        window_width=app_config.window_width,
        window_height=app_config.window_height,
    )
    gesture_recognizer = RightHandGestureRecognizer()
    selfie_view = app_config.selfie_view
    tracker = HandTracker(app_config.tracker)

    capture = tracker.open_camera()
    if not capture.isOpened():
        raise RuntimeError(f"Camera {app_config.tracker.camera_index} could not be opened.")
    print(tracker.describe_capture(capture))

    previous_time = time.perf_counter()

    # 检测器和摄像头循环分开管理，方便以后替换成录制视频或别的输入源。
    # Keep the detector lifecycle separate from the camera loop for future input sources.
    with tracker.create_landmarker() as landmarker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            # 先把异常黑边裁掉，再做镜像和检测，避免画面被偏置到角落。
            # Crop abnormal black borders before mirroring and detection to avoid corner-offset frames.
            frame = tracker.normalize_frame(frame)

            # 镜像只影响显示方向，不改变检测模块的职责边界。
            # Mirroring only changes the displayed orientation and stays outside the tracker.
            if selfie_view:
                frame = cv2.flip(frame, 1)

            result = tracker.detect_frame(landmarker, frame)
            display_frame = display.prepare_display_frame(frame)

            hand_count = len(result.hand_landmarks)
            right_hand_landmarks = None
            left_hand_landmarks = None
            for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
                handedness_label = tracker.extract_handedness_label(result, hand_index)
                handedness_label = tracker.normalize_handedness_label(handedness_label, mirrored=selfie_view)
                display.annotate_hand(display_frame, hand_landmarks, handedness_label)
                if handedness_label and handedness_label.startswith("Right") and right_hand_landmarks is None:
                    # 只取第一只被识别成 Right 的手，作为右下角角度面板的参考源。
                    # Use the first hand labeled as Right as the reference source for the angle panel.
                    right_hand_landmarks = hand_landmarks
                if handedness_label and handedness_label.startswith("Left") and left_hand_landmarks is None:
                    # 只取第一只被识别成 Left 的手，作为左下角相对位置面板的参考源。
                    # Use the first hand labeled as Left as the reference source for the relative-position panel.
                    left_hand_landmarks = hand_landmarks

            current_time = time.perf_counter()
            fps = 1.0 / max(current_time - previous_time, 1e-6)
            previous_time = current_time
            # Feed the same frame timestamp into the gesture hold gate. / 把同一帧时间戳传给手势保持确认层，保证 1 秒计时稳定。
            gesture_result = gesture_recognizer.recognize(right_hand_landmarks, current_time)

            display.draw_status(display_frame, hand_count, tracker.config.max_hands, fps)
            display.draw_right_hand_gesture(display_frame, gesture_result)
            display.draw_left_hand_relative_positions(display_frame, right_hand_landmarks, left_hand_landmarks)
            display.draw_right_hand_angles(display_frame, right_hand_landmarks)
            display.show(display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("l"), ord("L")):
                display.toggle_labels()
            if key in (ord("m"), ord("M")):
                selfie_view = not selfie_view

    capture.release()
    display.close()


if __name__ == "__main__":
    main()
