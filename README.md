# WebCamGaze

Hands-free control of a Windows PC with an ordinary webcam: gaze, dwell, zoom-click and an on-screen keyboard. The target setup is a 40-inch 3440x1440 monitor viewed from about 60 cm.

The project follows a phased plan. Each phase ends when its gates pass.

| Phase | Gates | Status |
|---|---|---|
| 0. Capture, benchmark, record and replay | W1: Face Landmarker at 30 fps or more on CPU. W2: a 10-minute session replays identically. | Code in this repo, waiting on a Windows run |
| 1. Per-user calibration | W3 accuracy, W4 jitter, W5 latency, W6 drift | Not started |
| 2. Control layer (modes, dwell, zoom-click) | W7 to W10 | Not started |
| 3. Head pose and glasses, appearance model | W11, W12 | Not started |
| 4. Windows integration | G1 to G13 | Not started |
| 5. Licensing and packaging | W13, W14 | Not started |

## Phase 0 on Windows

See [docs/phase0.md](docs/phase0.md) for the full steps. In short, from a PowerShell or Command Prompt window:

```
git clone https://github.com/rhinca2025/WebCamGaze.git
cd WebCamGaze
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m webcamgaze cameras
.venv\Scripts\python -m webcamgaze phase0 --camera 0
```

`phase0` takes about 20 minutes and ends with a short summary to send back.

## How it works

* `camera.py` reads the webcam on its own thread, so tracking never waits on the camera.
* `tracker.py` runs MediaPipe Face Landmarker (478 points with iris, plus a head-pose matrix) in VIDEO mode on CPU.
* `features.py` and `packet.py` turn each frame into a gaze packet: head yaw, pitch and roll, eye aspect ratio per eye, and iris position in pixels and within each eye. Screen `x` and `y` stay empty until Phase 1 adds calibration.
* `session.py` records every tracked frame with its timestamp and packet, then replays the session through the same tracker and checks that every frame, landmark and packet matches the live run bit for bit.
* `sources.py` is the seam the later control layer will poll: `receive()` returns the newest packet without blocking, live or from a replay.

Recordings, results and the downloaded model go under `%LOCALAPPDATA%\WebCamGaze` (set `WEBCAMGAZE_HOME` to move them), never into the repository. Recordings contain video of your face, so keep them local.

## Development

```
python -m pip install -e .[test]
python -m pytest
```

The tests use MediaPipe's own test portrait and a simulated camera, so they run without a webcam.

## Licensing

Only permissively licensed code and models are used, because the app may ship to others. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No code is copied from pupil-labs/gaze-control, which has no license; it is a design reference only.
