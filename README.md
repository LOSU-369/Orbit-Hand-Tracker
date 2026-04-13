# Orbit Hand Tracking Demo

这个项目现在整理成了一个更清晰的最小手部追踪结构：

- `main.py` 负责程序入口和主循环
- `config/app_settings.py` 负责命令行参数和运行配置
- `vision/hand_tracker.py` 负责模型、摄像头和 MediaPipe 检测
- `vision/hand_display.py` 负责关节点、骨架和画面显示
- `models/hand_landmarker.task` 是手部模型

## 项目结构

```text
Orbit/
├─ config/
│  ├─ __init__.py
│  └─ app_settings.py
├─ main.py
├─ mirror_teleop.py
├─ README.md
├─ requirements.txt
├─ models/
│  └─ hand_landmarker.task
└─ vision/
   ├─ __init__.py
   ├─ hand_display.py
   └─ hand_tracker.py
```

说明：

- `main.py` 是现在的正式入口
- `config/` 放应用级配置和参数解析
- `mirror_teleop.py` 只是一个兼容壳，还可以继续运行旧命令

## 依赖

- `mediapipe==0.10.33`

`mediapipe` 会一起带上当前这版所需的 OpenCV 轮子。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## 运行

推荐用新的入口：

```powershell
.\.venv\Scripts\python main.py
```

旧命令也还能用：

```powershell
.\.venv\Scripts\python mirror_teleop.py
```

如果想默认显示每个关节点编号和名称：

```powershell
.\.venv\Scripts\python main.py --labels
```

如果想改摄像头编号或分辨率：

```powershell
.\.venv\Scripts\python main.py --camera 0 --width 1280 --height 720
```

## 运行时按键

- `ESC` 退出
- `L` 显示 / 隐藏关键点标签
- `M` 开启 / 关闭镜像视图

## 后续可以继续加的内容

- 手部关键点坐标导出
- 手腕姿态估计
- 手部骨架到机械手关节的映射
- 单独的配置文件
