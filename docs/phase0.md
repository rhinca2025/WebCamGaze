# Phase 0: run it on your Windows PC

Phase 0 answers two questions before any gaze or UI work starts.

* **W1:** Does MediaPipe Face Landmarker run at 30 fps or more on this PC's CPU with this webcam?
* **W2:** Does a 10-minute recorded session replay identically? Later phases test calibration, filters and the control layer against recordings, so replay has to be exact.

## Before you start

* **Python 3.11, 3.12 or 3.13** (64-bit). Check with `python --version`. If it shows another version, install one from python.org or with `winget install -e --id Python.Python.3.13`.
* **Git**, or download the repository as a zip from GitHub.
* **Camera free:** close Teams, Zoom, the Camera app and anything else that uses the webcam.
* **Camera permission:** Settings > Privacy & security > Camera > "Let desktop apps access your camera" must be on.
* **Light:** normal room light on your face. In dim light most webcams drop to 15 fps to expose longer, which fails W1 for a reason that is not the CPU.
* **Disk:** the 10-minute recording at 1280x720 takes about 5 GB, and the recorder wants 6 GB free under `%LOCALAPPDATA%\WebCamGaze` (use `--out D:\somewhere` to record elsewhere).
* **Time:** about 20 minutes, of which 11 need you in front of the camera.

## Steps

Open PowerShell or Command Prompt in a folder where you keep code, then:

```
git clone https://github.com/rhinca2025/WebCamGaze.git
cd WebCamGaze
git checkout phase-0
python -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -e .
```

(`git checkout phase-0` is only needed until the pull request is merged.)

**1. Find the camera.** This lists camera names and measures the frame rate each index really gives at 640x480, 1280x720 and 1920x1080:

```
.venv\Scripts\python -m webcamgaze cameras
```

Note the index of the MEE C11Z and whether 1280x720 reaches about 30 fps. If no camera opens, add `--backend dshow`.

**2. Run Phase 0.** Replace `0` with the index from step 1:

```
.venv\Scripts\python -m webcamgaze phase0 --camera 0
```

This runs, in order:

1. A 60-second benchmark (W1). Sit as you normally would and face the screen.
2. A 10-minute recording. Use the PC normally while facing the screen: read, look at different parts of the screen, glance away now and then, blink as usual. Leaving the frame for a few seconds is fine.
3. Two replays of that recording (W2). You can walk away for this part.

The model (3.8 MB) downloads on first use.

**3. Send back** the block printed between the `Phase 0 summary` lines. It holds numbers, the CPU and camera names, and no images. The full JSON is in `%LOCALAPPDATA%\WebCamGaze\results`. The recording stays on your PC; it contains video of your face, so don't send it.

## Running parts separately

```
.venv\Scripts\python -m webcamgaze bench --camera 0 --preview     # W1 only, with a preview window
.venv\Scripts\python -m webcamgaze bench --camera 0 --width 1920 --height 1080
.venv\Scripts\python -m webcamgaze record --camera 0 --minutes 10
.venv\Scripts\python -m webcamgaze verify latest                   # W2 on the newest recording
.venv\Scripts\python -m webcamgaze info
```

`--preview` costs a little speed, so leave it off for the numbers that count.

## What the checks mean

**W1** passes when all four hold over the 60 seconds:

| Check | Passes when | If it fails |
|---|---|---|
| cpu | tracker time per frame at p95 is 33.3 ms or less | The CPU is the limit. Try `--width 640 --height 480`. |
| camera | the webcam delivers 29.5 fps or more | Add light, or try another mode or `--backend dshow`. |
| pipeline | 29.5 or more distinct frames tracked per second | Usually follows from the two above. |
| face_in_view | a face is found in 95% of frames or more | Sit in frame, facing the screen. |

**W2** passes when the recording is at least 10 minutes long and, on both replays, every frame decodes to the same pixels, every landmark and packet is bit-identical to the live run, the two replays agree, and a 30 Hz poll of the replayed packets sees exactly what it would have seen live.

Recordings store each frame as JPEG at quality 95, and the tracker works on the decoded JPEG during recording too. That keeps a 10-minute 720p session to a few GB while making replay exact. `--codec png` stores frames losslessly against the camera instead, at about 8 times the size.
