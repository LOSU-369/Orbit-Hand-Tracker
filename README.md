# Orbit Hand Tracker

## English

### Overview

This project is a compact real-time hand tracking demo built around MediaPipe.
It uses a webcam to detect hands, draw hand joints and bones, and show several
debug panels for tracking and gesture exploration.

The current version includes:

- Real-time right and left hand landmark tracking
- Hand skeleton and joint visualization
- Wrist-relative angle display for the right hand
- Left-hand point positions relative to the right wrist
- Right-hand gesture recognition with a 1-second hold confirmation
- Supported right-hand gestures: `Thumbs up`, `Finger heart`, `Peace`, `OK`, and `Stop`

### Project Structure

```text
Orbit/
├─ config/
│  ├─ __init__.py
│  └─ app_settings.py
├─ models/
│  └─ hand_landmarker.task
├─ vision/
│  ├─ __init__.py
│  ├─ gesture_recognizer.py
│  ├─ hand_display.py
│  └─ hand_tracker.py
├─ main.py
├─ mirror_teleop.py
├─ README.md
└─ requirements.txt
```

### File Roles

- `main.py`: main application entry and runtime loop
- `config/app_settings.py`: runtime presets and argument parsing
- `vision/hand_tracker.py`: camera setup, frame normalization, and MediaPipe hand detection
- `vision/hand_display.py`: drawing, UI panels, and OpenCV window display
- `vision/gesture_recognizer.py`: right-hand gesture recognition rules and hold-confirm logic
- `mirror_teleop.py`: compatibility launcher that forwards to `main.py`
- `models/hand_landmarker.task`: MediaPipe hand landmarker model file

### Dependency

- `mediapipe==0.10.33`

The current setup relies on the package set installed from `requirements.txt`.

### Installation

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### Run

Recommended entry:

```powershell
.\.venv\Scripts\python main.py
```

Legacy compatibility entry:

```powershell
.\.venv\Scripts\python mirror_teleop.py
```

If you want labels from startup:

```powershell
.\.venv\Scripts\python main.py --labels
```

If you want to change the camera index or capture resolution:

```powershell
.\.venv\Scripts\python main.py --camera 0 --width 1280 --height 720
```

### Keyboard Controls

- `ESC`: quit
- `L`: show or hide landmark labels
- `M`: toggle mirror view

### Notes on Gesture Recognition

- Gesture recognition is currently focused on the right hand.
- A gesture must remain stable for about `1 second` before it is confirmed on screen.
- This delay is intentional so future robot imitation or control logic has more tolerance.

### Possible Next Steps

- Export hand landmark coordinates
- Add wrist or hand pose mapping logic
- Map the tracked hand skeleton to robot hand joints
- Move more visual and recognition thresholds into dedicated config files

---

## 中文

### 项目简介

这个项目是一个基于 MediaPipe 的实时手部追踪演示程序。
它通过摄像头检测双手，绘制手部关节点和骨架，并显示若干调试面板，
方便后续继续做手势识别、机械手映射和遥操作探索。

当前版本已经包含：

- 实时左右手关键点追踪
- 手部关节与骨架绘制
- 右手相对手腕的角度显示
- 左手所有点相对右手手腕的位置显示
- 带 `1 秒保持确认` 的右手手势识别
- 当前支持的右手手势：`Thumbs up`、`Finger heart`、`Peace`、`OK`、`Stop`

### 项目结构

```text
Orbit/
├─ config/
│  ├─ __init__.py
│  └─ app_settings.py
├─ models/
│  └─ hand_landmarker.task
├─ vision/
│  ├─ __init__.py
│  ├─ gesture_recognizer.py
│  ├─ hand_display.py
│  └─ hand_tracker.py
├─ main.py
├─ mirror_teleop.py
├─ README.md
└─ requirements.txt
```

### 文件分工

- `main.py`：主程序入口和运行主循环
- `config/app_settings.py`：运行预设和命令行参数解析
- `vision/hand_tracker.py`：摄像头初始化、画面预处理、MediaPipe 手部检测
- `vision/hand_display.py`：骨架绘制、调试面板、OpenCV 窗口显示
- `vision/gesture_recognizer.py`：右手手势识别规则和保持确认逻辑
- `mirror_teleop.py`：兼容入口，内部转发到 `main.py`
- `models/hand_landmarker.task`：MediaPipe 手部识别模型文件

### 依赖

- `mediapipe==0.10.33`

当前依赖以 `requirements.txt` 为准。

### 安装

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

### 运行

推荐使用新的主入口：

```powershell
.\.venv\Scripts\python main.py
```

兼容旧入口：

```powershell
.\.venv\Scripts\python mirror_teleop.py
```

如果你希望启动时直接显示所有关键点标签：

```powershell
.\.venv\Scripts\python main.py --labels
```

如果你想调整摄像头编号或采集分辨率：

```powershell
.\.venv\Scripts\python main.py --camera 0 --width 1280 --height 720
```

### 运行时按键

- `ESC`：退出
- `L`：显示或隐藏关键点标签
- `M`：切换镜像视图

### 手势识别说明

- 当前手势识别主要针对右手。
- 一个手势需要稳定保持大约 `1 秒`，才会在右上角被正式确认显示。
- 这个延迟是刻意保留的，方便后续接入机器人模仿或控制时增加容错。

### 后续可以继续扩展的方向

- 导出手部关键点坐标
- 增加手腕或整手姿态映射
- 将视觉骨架映射到机械手关节
- 把更多显示和识别阈值拆到独立配置文件中
