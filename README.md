# CameraTesting

Real-time webcam vision demos built with
[MediaPipe](https://developers.google.com/mediapipe) and OpenCV.

Two programs are included:

### `hand_tracker.py` — hand tracking

For each hand it sees, it:

- draws the 21 hand landmarks and the skeleton connecting them
- labels the hand as **Left** / **Right**
- follows your index fingertip and paints a fading **motion trail** of where it has moved
- counts how many **fingers** you are holding up
- shows a live **FPS** readout

### `face_tracker.py` — face tracking + emotion

Tracks your face with the 468-point **Face Mesh** and estimates your emotion
(**Neutral, Happy, Sad, Surprised, Angry**) from facial geometry — smile curve,
mouth width/openness, eyebrow raise, and eye openness.

Because every face is shaped differently, calibrate first for best results:
relax into a neutral expression and press **`n`** to set your baseline. After
that, expressions are measured relative to your own resting face.

## Requirements

- Python 3.8–3.12
- A working webcam

## Setup

**Use a virtual environment.** This is strongly recommended: mediapipe's
legacy API needs specific `protobuf`/`numpy` versions, and if you have a
standalone TensorFlow installed globally, importing mediapipe pulls it in and
the two fight over protobuf versions. A venv gives this project its own clean,
isolated packages (with no TensorFlow) and avoids all of that.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Your prompt should now start with `(.venv)`. Run the programs from inside it.

## Run

Hand tracking:

```bash
python hand_tracker.py
python hand_tracker.py --camera 1      # use a different camera (default 0)
python hand_tracker.py --max-hands 1   # track only one hand
python hand_tracker.py --trail-length 80
```

Face tracking + emotion:

```bash
python face_tracker.py
python face_tracker.py --camera 1      # use a different camera (default 0)
```

## Controls

While the video window is focused:

**`hand_tracker.py`**

| Key      | Action            |
|----------|-------------------|
| `q`/`ESC`| quit              |
| `c`      | clear motion trail|

**`face_tracker.py`**

| Key      | Action                             |
|----------|------------------------------------|
| `q`/`ESC`| quit                               |
| `n`      | calibrate: capture neutral face    |
| `m`      | toggle the full face-mesh overlay  |

## Troubleshooting

- **"Could not open camera index 0"** — another app may be using the camera,
  or it's at a different index. Try `--camera 1`, `--camera 2`, etc.
- **No window appears / runs on a remote machine** — this program needs a local
  display and a physical camera; it won't work over a headless SSH session or
  inside most containers.
- **macOS** — the first run will prompt for camera permission
  (System Settings → Privacy & Security → Camera).
