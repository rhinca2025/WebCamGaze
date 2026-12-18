# GazePointer as a gaze source

GazePointer is a free webcam eye tracker for Windows (by the GazeFlow / GazeRecorder author). It worked well for Ron on 2026-12-17 on the same camera where our own tracker did not hold up live, so `wcg gazepointer` scores it with exactly the same 21 dots and gates as our tracker and Beam, to put numbers on the difference.

## What is and isn't in this repository

* GazePointer itself is **not** part of this project. It is closed source, free for **non-commercial** use (Creative Commons BY-NC 2.0 on its SourceForge page) and has not been updated since 2019. You install, calibrate and run it yourself.
* `src/webcamgaze/gazepointer.py` is our own small client for the data feed GazePointer serves on this PC (TCP on 127.0.0.1, port 43333), written from the feed's public description. No GazeFlow code is copied (its API repository has no licence). Standard library only; nothing is sent anywhere but 127.0.0.1.
* It connects with GazeFlow's documented test key, `AppKeyDemo`. `--app-key` takes another one if you register.

## What the feed gives, and what it doesn't

Each sample has the gaze point (GazeX, GazeY) and head position and angles. There are no timestamps, no confidence and **no blinks**, so W5 cannot be measured (we report the sample rate and how fast the point reaches a new dot instead), and blink clicks would have to come from our own camera.

GazeX/GazeY are screen pixels, but GazePointer may report them in Windows' scaled pixels (at 150% scaling, 2293 x 960 for the 3440 x 1440 screen) rather than the physical pixels we draw in. `--coords auto` (the default) works this out: GazePointer moves the mouse cursor to the gaze point, so the cursor shows which one it uses; if the cursor does not follow, the scale whose dots score better is used. The summary says which one was used and what the other scored. `--coords physical` or `--coords logical` forces one.

## Steps (PowerShell)

```powershell
cd $HOME\WebCamGaze
git pull
.venv\Scripts\python -m pip install -e .
```

1. Start GazePointer, calibrate it, and leave it running (it can sit in the background).
2. Check that we can hear it (5 seconds, no window, nothing recorded):
   ```powershell
   .venv\Scripts\python -m webcamgaze gazepointer --check
   ```
   It should show about 30 samples per second, the last raw gaze point and a `coords_guess`.
3. Optionally look at its gaze point in our window (Esc to stop, nothing recorded):
   ```powershell
   .venv\Scripts\python -m webcamgaze gazepointer --live
   ```
4. The dot test, a 15-minute wait, and the dot test again (W6):
   ```powershell
   .venv\Scripts\python -m webcamgaze gazepointer
   ```
   Add `--drift-minutes 0` to skip the second check. Send back the block between the `GazePointer summary` lines.

GazePointer and our tracker can't share a camera. Close our `try` window before this test.

## Reading the summary

Same lines as our tracker's: W3 centre and outer median error, W4 jitter, then what our own smoothing and our click correction would add on top of GazePointer. "Pixels" says which scale was used and how it was chosen.

## What is saved

Under `%LOCALAPPDATA%\WebCamGaze\calibrations\<time>-gazepointer-validation`: per sample, the time we received it, GazePointer's raw gaze point and head values, and the point in our window. No images. `wcg gazepointer-score <folders>` scores saved runs again.
