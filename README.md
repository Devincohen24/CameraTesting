# CameraTesting

A real-time webcam **hand tracking** program built with
[MediaPipe](https://developers.google.com/mediapipe) and OpenCV.

It opens your webcam and, for each hand it sees:

- draws the 21 hand landmarks and the skeleton connecting them
- labels the hand as **Left** / **Right**
- follows your index fingertip and paints a fading **motion trail** of where it has moved
- counts how many **fingers** you are holding up
- shows a live **FPS** readout

## Requirements

- Python 3.8–3.11 (MediaPipe wheels are available for these versions)
- A working webcam

## Setup

```bash
# (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Run

```bash
python hand_tracker.py
```

Options:

```bash
python hand_tracker.py --camera 1      # use a different camera (default 0)
python hand_tracker.py --max-hands 1   # track only one hand
python hand_tracker.py --trail-length 80
```

## Controls

While the video window is focused:

| Key      | Action            |
|----------|-------------------|
| `q`/`ESC`| quit              |
| `c`      | clear motion trail|

## Troubleshooting

- **"Could not open camera index 0"** — another app may be using the camera,
  or it's at a different index. Try `--camera 1`, `--camera 2`, etc.
- **No window appears / runs on a remote machine** — this program needs a local
  display and a physical camera; it won't work over a headless SSH session or
  inside most containers.
- **macOS** — the first run will prompt for camera permission
  (System Settings → Privacy & Security → Camera).
