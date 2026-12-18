# Phase 1: calibration and the go-or-stop accuracy check

Phase 1 decides whether a calibrated webcam is good enough to drive the PC. If W3 fails, the plan stops here and the next step is a commercial gaze source or an IR tracker behind the same interface, not more UI work.

| Gate | Passes when |
|---|---|
| **W3** accuracy | Median error on 21 held-out dots is 3.0° or less in the centre third of the screen (about 115 px at 60 cm) and 4.5° or less in the outer thirds |
| **W4** precision | Jitter while looking at a dot, after filtering, is 1.0° RMS or less (median over dots) |
| **W5** latency | Frame capture to gaze sample is 80 ms or less at p95 |
| **W6** drift | The median error grows by 1.0° or less after 15 minutes of normal use without recalibrating |

## How it works

1. **Calibration (about 2 minutes, since 0.2.17).** A red dot glides from place to place and rests at each stop for about 1 s; you follow it with your eyes. The first round has 16 stops on a 4 by 4 grid (columns at 3, 35, 65 and 97 % of the width, rows at 5, 35, 65 and 95 % of the height) on a mid-grey screen, with your head free. Then four head-move rounds of 9 stops (columns 19, 50 and 81 %, rows 20, 50 and 80 %) with the head held turned left, turned right, tilted up and tilted down, each on its own screen brightness: light, dark, near black, grey. With `--no-head-moves` the head-move rounds are replaced by two 9-stop rounds on light and dark. No clicking: the dot moves on by itself.

   Why the glide: the fit learns from your eyes both resting on a stop and following the dot between stops, so it sees many more gaze positions than 28 still dots give. Each frame of a glide is labelled with where the dot was 0.12 s earlier, the eyes' delay in following it, and the first 0.25 s of each glide, before the eyes start moving, is not used. The cross-validated error that picks the model is still measured on the resting frames only.

   Why the brightness changes: the pupils and the light on your face change with what the screen shows. A calibration made only on one grey sees one pupil size and one face lighting, and drifts when you open a white web page or a dark editor. Calibrating in each light teaches the fit what changes and what does not. Both ideas come from watching GazePointer calibrate; none of its code is used.

   `--dots click` brings back the 0.2.16 calibration: 28 dots on a 7 by 4 grid (columns at 3, 19, 35, 50, 65, 81 and 97 %, rows at 5, 35, 65 and 95 %), each waiting until you click or press Space while looking at it (frames from 0.8 s to 0.1 s before the click are used), then the head-move rounds as still dots. `--dots timed` is the same 28 dots on fixed timing (1 s settle, then 1 s of sampling).
2. **Fit.** Every tracked frame is turned into 14 hand-made features (iris position in each eye, iris height between the eyelids, eye openness, head yaw, pitch and roll, and head position) plus an eye-mesh block in the style of EyeTrax (MIT): 161 landmarks around the eyes, brows and face, placed in a head frame anchored on the outer eye corners and scaled by their distance, plus that frame's three angles. Five ridge-regression models map them to gaze angles (four on the hand-made features, one on the eye mesh), and the one with the lowest leave-one-dot-out error is kept. Blinks and glances away are dropped first. Head position is not used: it never repeats between sessions. Calibrations made before 0.2.1 have to be redone, because the features changed.

   Why the head-move rounds: during the first round the head turns a little toward each dot, so head pose moves together with gaze and the fit can use it as a stand-in for where you look. In the Dec 15 lit runs, a 1° change in head pitch between calibration and the check then moved every estimate about 5° down. Holding the head turned while the eyes do the work separates the two.
3. **Accuracy check (about 1 minute).** 21 different dots on a 7 by 3 grid, with the calibration running live and smoothed by a One Euro filter (min cutoff 0.3 Hz, beta 0.01 since 0.2.4) and, since 0.2.17, a fixation hold: while your gaze stays within 2° of where it rests, the point moves only 5 % of the way toward each new frame (faster for the first 8 frames after a jump, while it lands), so it stays still; two frames in a row further out move it at once. On the saved Dec 17 checks this cut the jitter by 25 to 40 % with accuracy within 0.1°, at up to 0.07 s more delay reaching a new dot. `try --fixation 0` turns it off to compare, and `--fixation 3` holds harder. The point is held through each blink and for 0.15 s after it, because the frames with the lids still opening read as looking well off the dot. This gives W3, W4 and W5. A 6-second screen switch between dark and light grey (under once a second) then times how long the camera takes to see a change, which W5's timing cannot include.
4. **Drift (`phase1` only).** You use the PC normally for 15 minutes, then a second check on the same 21 dots gives W6.

Errors are measured in degrees of visual angle, from your eyes at 60 cm in front of the screen centre. The screen size defaults to the MAG401QR (3440x1440, 93.7 x 39.2 cm).

## Before you start

* Phase 0 set-up still applies: same folder, same `.venv`, camera free, normal room light.
* **The MAG401QR is the main display.** The dots go on the primary screen.
* **Sit as you will use it**, about 60 cm (23 to 24 inches) from the screen, and keep that seat through the drift wait.
* **Webcam centred on the top bezel**, as in Phase 0.
* Glasses: wear them or not as you normally would, and keep the same for both checks.
* **Time:** about 20 minutes, of which 3 need you looking at dots (2 of calibration, 1 of checking).

## Steps

In PowerShell, in your WebCamGaze folder:

```
git fetch
git checkout phase-1
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m webcamgaze phase1 --camera 0
```

(`git checkout phase-1` is only needed until the pull request is merged.)

* Press **Space** when the window says "Face found". **Esc** stops at any time.
* **Calibration:** follow the red dot with your eyes as it glides, and keep looking at its centre while it rests. Between rounds the screen changes brightness, and the head-move rounds ask you to hold your head turned (press Space to start each one). For stops near the edges in the first round, turn your head the way you naturally would.
* **Accuracy checks:** the dots move on by themselves. Just look at the centre of each one.
* After the first check, the console counts down 15 minutes. Use the PC normally from your usual seat. Then a beep, the window opens again, and you press Space for the second check.

**Send back** the block printed between the `Phase 1 summary` lines. It holds numbers only.

If you only have a few minutes, `--drift-minutes 0` skips W6.

## Other commands

```
.venv\Scripts\python -m webcamgaze calibrate --camera 0      # calibration plus one check (W3, W4, W5)
.venv\Scripts\python -m webcamgaze validate --camera 0       # one check with the saved calibration
.venv\Scripts\python -m webcamgaze try --camera 0            # full-screen live gaze dot; Esc to stop
.venv\Scripts\python -m webcamgaze refit <calibration folder> <validation folder>   # rescore saved runs
.venv\Scripts\python -m webcamgaze drift-report <calibration folder> <validation folder>...   # what moved between calibration and each check
```

Useful options: `--distance-cm 70` if you sit further back, `--screen-px 3440x1440 --screen-cm 93.7x39.2` to state the screen, `--width 1920 --height 1080` for another camera mode, `--no-flash` to skip the screen switch, `--settle 1.5` if the dots move on before your eyes are there.

## Two cameras

With two webcams on the screen, `--camera2` adds the second one. Windows' camera list doesn't say which index is which camera, so first save a labelled picture from each:

```
.venv\Scripts\python -m webcamgaze cameras --modes 1920x1080 --snapshot
```

It prints each index's measured frame rate and the path of its picture (`camera-<index>.jpg`, under `results`). The pictures are the only images the app saves, and only with `--snapshot`. Then:

```
.venv\Scripts\python -m webcamgaze phase1 --camera 0 --camera2 1 --width 1920 --height 1080
```

Add `--size2 1280x720` if the second camera runs at a different size. Each camera gets its own tracker and its own calibration on the same dots. Live, the two estimates are averaged, weighted by how well each one cross-validated (inverse squared error), and then filtered, so independent noise from the two views partly cancels. When one camera loses your face or sees a blink, the other carries on alone. No stereo calibration is needed, and the cameras can sit anywhere that sees your eyes; above and below the screen gives the most different views.

The summary adds a "Camera 2" line (its model, cross-validated error, eye width, frame rate and the weights) and an "Alone" line with each camera's own centre, outer and jitter scores on the same check, so it shows whether the second camera helps. The second camera's frames are saved in a `camera2` folder inside each run, and `refit` rescores both. `validate` and `try` use the second camera automatically after a two-camera calibration.

Two trackers need roughly twice the CPU, and two 1080p streams may be more than one USB controller carries. `wcg capture-test --camera 1 --camera2 0 --width 1920 --height 1080` measures each camera's frame rate alone, both together, both with face tracking, with a still full-screen window, and with the calibration dots being drawn (about 55 s), and names each step that loses frames, worst first. Add `--backend msmf` to compare Media Foundation with the default DirectShow, and `--backend2` to give the second camera its own backend (it also works for `phase1`, `live` and the other two-camera commands); each line shows the format and backend each camera ended up with. A camera that is slow on its own at the size and format asked for is named first in the verdict. On the target PC DirectShow kept both cameras at 30 fps in MJPG through every step, where Media Foundation lost half the frames as soon as both ran, so DirectShow is the default on Windows from 0.2.9. The dots are redrawn at most 15 times a second while their ring shrinks, and not at all while they stand still, because each full-screen redraw cost camera frames on a 3440x1440 screen.

Two trackers need roughly twice the CPU. Put the cameras on separate USB ports, and check `fps` and `tracker p50` on both lines: if either falls well below 30 fps, try a smaller `--size2`.

## Comparing with GazePointer

`wcg gazepointer` scores the free GazePointer app's gaze on the same dots, to compare with our tracker. See [gazepointer.md](gazepointer.md).

## Click correction (follows small changes by itself)

Your runs on 2026-12-17 showed that what changes over 15 minutes is mostly a fixed offset: with head and light unchanged, the eye-mesh model read 7.4 deg low on both cameras. You look where you click, so each left click is a free calibration point. `try` (and anything built on the live estimator) keeps a running offset from your clicks and takes it off every gaze point:

* per axis the correction is a scale and a shift (corrected = scale x gaze + shift), fitted to your recent clicks, the newest counting most;
* clicks in one area teach the shift; clicks spread across the screen also teach the scale. Your live test on 2026-12-17 needed +5 deg on the right of the screen and -7.6 on the left, which is the gaze reaching too far on both sides, as when you sit closer than at calibration. A shift alone cannot fix that (0.2.14 and earlier);
* the scale is pulled toward 1 and kept between 0.6 and 1.6, so a few clicks cannot bend it far;
* a click more than 8 deg from where the correction expects (plus a quarter of how far out it is, since a wrong scale errs most at the edges) is taken as a click made without looking, and ignored;
* three such clicks in a row that agree with each other mean the setup really changed (new seat, new light), and the correction starts again from them.

On Windows every click anywhere on the screen counts, read by polling the mouse button (no hooks, no extra packages). The correction and the clicks behind it are saved in `click-offset.json` beside `calibration.json`, so the next session starts from it; a new calibration clears it. `try --no-adapt` turns it off.

The summaries add "with click correction" lines: each check's dots are treated as clicks in the order shown, each dot scored with what the dots before it taught (the first 3 only teach). "W6 with click correction" is the growth of that corrected error between the two checks. Real clicks are noisier than dots, so treat it as the best case for now.

## What is saved

Under `%LOCALAPPDATA%\WebCamGaze`:

* `calibration.json` is the active calibration, with the screen and camera mode it was made for (and the second camera's, after a two-camera calibration).
* `calibrations\<time>-calibration` and `<time>-validation` hold each run: dot positions and times, per-frame timing, and face landmarks (about 6 KB per frame, a few MB per run). **No images are stored.** These let `refit` try other models or filter settings on your real data without you sitting through it again.
* `results\phase1-<time>.json` is the full result.

## When the new camera arrives

Run `wcg cameras` to find its index and which modes reach 30 fps, then run `phase1` again with that camera, for example `--camera 1 --width 1920 --height 1080`. A calibration is tied to the camera mode, so `validate` and `try` refuse a mismatched one.

Each mode is probed in a separate process and reported as stalled after `--timeout` seconds (default 25), because some drivers open a mode and then never send a frame. With Media Foundation (`--backend msmf`, the default before 0.2.9) the Logitech BRIO stalled at 3840x2160; DirectShow usually delivers 4K over MJPG: `wcg cameras --modes 1920x1080,3840x2160`. A run that asks for a stalled mode stops after 20 s with the same advice instead of waiting.
