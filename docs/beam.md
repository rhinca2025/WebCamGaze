# Beam Eye Tracker as the gaze source

Phase 1 stopped at its gate: across four webcam sessions on two cameras, our own calibration reached 3° only right after calibrating, and 6 to 8° once the head settled differently a few minutes later. The plan's next step for that case is a commercial gaze source behind the same interface. This is that step, with Beam Eye Tracker by Eyeware.

Beam uses the same webcam. You install it, sign in and calibrate it in its own app. WebCamGaze reads Beam's gaze point through Eyeware's SDK and scores it with the same 21 check dots and gates as the webcam runs.

## What is and isn't in this repository

* **Beam and its SDK are not part of WebCamGaze.** They are Eyeware's proprietary software under Eyeware's own licence. Nothing from them is committed here; each user installs them and accepts Eyeware's terms themselves.
* WebCamGaze imports the SDK only when a `beam` command runs. Every other command works without it.
* **Beam is not a medical device** and is not a substitute for professional medical advice, diagnosis or treatment. Don't use WebCamGaze with Beam for medical purposes.
* WebCamGaze doesn't pass Beam's data to other programs.

## What `wcg beam` measures

| Gate | With Beam |
|---|---|
| **W3** accuracy | Same as the webcam: median error on the 21 dots, 3.0° or less in the centre third and 4.5° or less in the outer thirds, on Beam's gaze point as Beam gives it |
| **W4** precision | Same: jitter while looking at a dot, 1.0° RMS or less |
| **W5** latency | **Not measured.** Beam stamps samples on its own clock and doesn't say when the camera frame behind a sample was taken. Shown instead: Beam's update rate, how evenly samples arrive, and how long the gaze point takes to reach a new dot (your own eye's reaction of about 200 ms included; the webcam check now reports the same number, so the two can be compared) |
| **W6** drift | Same: the second check after 15 minutes of normal use, without recalibrating Beam |

Samples below Beam's **medium** confidence aren't scored (`--min-confidence low` or `high` changes that). The summary also shows what our own smoothing filter would do on top of Beam.

## Before you start

* Beam Eye Tracker 2.6.3 or newer installed, signed in, **calibrated**, and tracking. Beam needs the camera to itself, so close the Logitech app and anything else using it.
* Same seat (about 60 cm), same main display (the MAG401QR) and same light as the webcam runs.
* **Beam's SDK licence:** read it at https://beam.eyeware.tech/sdk-license.html. Install the SDK only if you accept it.

## Steps

In PowerShell, in your WebCamGaze folder:

```
git pull
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pip install beam-eye-tracker==2.3.0
.venv\Scripts\python -m webcamgaze beam --check
.venv\Scripts\python -m webcamgaze beam --live
.venv\Scripts\python -m webcamgaze beam
```

* `beam --check` connects to Beam and listens for 5 seconds. No window, nothing saved. It should report a steady stream of samples and a last confidence of 2 or 3.
* `beam --live` shows Beam's gaze point as a red dot with a 3° circle. Look around; Esc stops. Nothing saved.
* `beam` is the check itself: 21 dots that move on by themselves (no clicking), a 15-minute wait while you use the PC normally, then the same 21 dots again. About 17 minutes, of which 2 need you looking at dots. **Send back** the block between the `Beam summary` lines.

`--drift-minutes 0` skips the wait and W6.

## What is saved

Each check saves only after you press Space on a screen that says what is kept, and a red **REC Beam** mark shows in the top-left corner while it records. Esc before or during a check keeps nothing.

Under `%LOCALAPPDATA%\WebCamGaze`:

* `calibrations\<time>-beam-validation` holds the dot positions and times and, per Beam sample, the gaze point, Beam's timestamp and its confidence. No images and no face data.
* `results\beam-<time>.json` is the full result.

Delete either folder to remove it. Nothing is sent anywhere. `wcg beam-score <folder> [<later folder>]` scores saved runs again.
