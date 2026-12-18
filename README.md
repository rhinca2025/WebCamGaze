# WebCamGaze

Hands-free control of a Windows PC with an ordinary webcam: gaze, dwell, zoom-click and an on-screen keyboard. The target setup is a 40-inch 3440x1440 monitor viewed from about 60 cm.

The project follows a phased plan. Each phase ends when its gates pass.

| Phase | Gates | Status |
|---|---|---|
| 0. Capture, benchmark, record and replay | W1: Face Landmarker at 30 fps or more on CPU. W2: a 10-minute session replays identically. | Passed on the target PC (14 Dec 2026) |
| 1. Per-user calibration | W3 accuracy, W4 jitter, W5 latency, W6 drift | Webcam stopped at the gate (Dec 2026); now testing Beam Eye Tracker as the gaze source, see [docs/beam.md](docs/beam.md) |
| 2. Control layer (modes, dwell, zoom-click) | W7 to W10 | Not started |
| 3. Head pose and glasses, appearance model | W11, W12 | Not started |
| 4. Windows integration | G1 to G13 | Not started |
| 5. Licensing and packaging | W13, W14 | Not started |

## Phase 0 on Windows

See [docs/phase0.md](docs/phase0.md) for the full steps. In short, from a PowerShell or Command Prompt window:

```
git clone https://github.com/rhinca2025/WebCamGaze.git
cd WebCamGaze
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m webcamgaze cameras
.venv\Scripts\python -m webcamgaze phase0 --camera 0
```

`phase0` takes about 20 minutes and ends with a short summary to send back.

## Phase 1 on Windows

See [docs/phase1.md](docs/phase1.md). In short, from the same folder:

```
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m webcamgaze phase1 --camera 0
```

It shows a gliding calibration dot on changing screen brightness (one round with the head free, four with it held turned), then 21 check dots, waits 15 minutes while you use the PC, checks again, and prints a summary to send back.

With a second webcam, add `--camera2 1`: each camera is calibrated on the same dots and their estimates are averaged, weighted by accuracy, which steadies the point. See [Two cameras](docs/phase1.md#two-cameras).

## Beam Eye Tracker (optional)

Our own webcam calibration didn't hold 3° once the head settled differently, so the plan's fallback is a commercial gaze source behind the same interface. `wcg beam` scores Beam Eye Tracker's gaze point on the same check dots. Beam and its SDK are Eyeware's proprietary software, installed by each user under Eyeware's licence and not included here; Beam is not a medical device. See [docs/beam.md](docs/beam.md).

`wcg gazepointer` scores the free GazePointer app on the same dots, through our own client for its local data feed. GazePointer is closed source, free for non-commercial use, and not included here. See [docs/gazepointer.md](docs/gazepointer.md).

## IR camera probe (optional)

The BRIO also has an infrared camera, the one Windows Hello uses, with its own IR lights. Under IR the pupil can stand out from the iris and the lights leave a small reflection on the eye, which is what dedicated eye trackers measure. `wcg ir-probe` records a few seconds from that camera and reports how many pixels your eye and iris cover, how often the IR lights are on, and whether the pupil and reflection show. It needs the optional `ir` extra (pywinrt, MIT). See [docs/irprobe.md](docs/irprobe.md).

## How it works

* `camera.py` reads the webcam on its own thread, so tracking never waits on the camera.
* `tracker.py` runs MediaPipe Face Landmarker (478 points with iris, plus a head-pose matrix) in VIDEO mode on CPU.
* `features.py` and `packet.py` turn each frame into a gaze packet: head yaw, pitch and roll, eye aspect ratio per eye, and iris position in pixels and within each eye.
* `screen.py` converts between screen pixels and degrees of visual angle for the monitor and seating distance.
* `targets.py` holds the calibration and check grids and the full-screen OpenCV window that shows them.
* `beam.py` reads Beam Eye Tracker's gaze point through Eyeware's SDK, when the user has installed it.
* `irprobe.py` reads the IR camera through Windows' frame-source API and measures the eyes in it, for `wcg ir-probe`.
* `run.py` tracks on its own thread while the window shows dots, and saves each run (dot times, frame timing, landmarks; no images).
* `gazemodel.py` fits the per-user calibration: ridge regression from eye and head features, or from an EyeTrax-style eye mesh, to gaze angles, chosen by leave-one-dot-out error. NumPy only.
* `captest.py` (`wcg capture-test`) times one or two cameras under rising load to find where frames are lost.
* `filters.py` is a One Euro filter on gaze angles and the hold that keeps blinks out of it. `evaluate.py` scores runs against gates W3 to W6, and `phase1.py` ties the flows together.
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
