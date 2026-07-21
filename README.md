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

### Hand-to-MIDI chord mapper (`hand_tracker.py --midi`)

Turns your two hands into a chord instrument, sending real MIDI messages
(not audio) to a virtual MIDI port that any DAW or software synth can pick up:

- **Right hand** — horizontal position selects the **root note** (7-zone
  diatonic scale by default, or 12-zone chromatic with `--chromatic`);
  vertical position selects an **octave band**.
- **Left hand** — finger shape (curled vs. extended, palm-relative so it
  works at any hand rotation) selects the **chord quality**: fist = minor,
  open palm = major, index only = sus2, index+middle = sus4,
  index+middle+ring = dominant 7, thumb+pinky = major 7, all curled except
  thumb = diminished.
- **Strum trigger** — a fast motion of either hand fires the note-on (like a
  strum), rather than the chord sounding continuously while a shape is held.
- **Sustain/release** — the chord keeps sounding as long as the left-hand
  shape stays the same; changing the shape (or the hand leaving the frame)
  releases it.

All classifications are debounced (default: 4 consecutive stable frames) and
zone boundaries use hysteresis, so jitter near a boundary doesn't cause
flickery chord changes.

This first pass covers root note + quality + strum trigger. Wrist-rotation
inversion, thumb-splay extensions (9th/6th), and distance-based
velocity/volume are reserved for a later pass — see the `HandChordMapper`
module docstring in `hand_chord_mapper.py` for details.

The modules involved: `chord_table.py` (pure data — scales, chord intervals,
shape→quality lookup), `hand_geometry.py` (palm-relative finger-curl
classification), `zone_utils.py` (debounce + hysteresis), `midi_output.py`
(MIDI I/O via `mido`, falling back to console logging if no MIDI
backend/device is available), and `hand_chord_mapper.py` (the `HandChordMapper`
class tying it together).

**You won't hear anything by default** — this only *sends* MIDI events. To
hear sound, point a software synth or DAW at the "HandChordMapper" virtual
MIDI port (e.g. GarageBand/Logic on macOS see virtual ports natively; on
Windows, install [loopMIDI](https://www.tobias-erichsen.de/software/loopmidi.html)
first so a virtual port exists for `mido` to open).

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

Hand-to-MIDI chord mapper:

```bash
python hand_tracker.py --midi
python hand_tracker.py --midi --chromatic          # 12-zone chromatic root instead of diatonic
python hand_tracker.py --midi --debounce-frames 6  # require more stable frames before a change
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

## Running the tests

The chord-mapper modules (`chord_table.py`, `hand_geometry.py`, `zone_utils.py`,
`hand_chord_mapper.py`) have unit tests that run without a camera, MIDI
hardware, or a display:

```bash
pip install -r requirements-dev.txt
pytest tests/
```

## Troubleshooting

- **"Could not open camera index 0"** — another app may be using the camera,
  or it's at a different index. Try `--camera 1`, `--camera 2`, etc.
- **No window appears / runs on a remote machine** — this program needs a local
  display and a physical camera; it won't work over a headless SSH session or
  inside most containers.
- **macOS** — the first run will prompt for camera permission
  (System Settings → Privacy & Security → Camera).
