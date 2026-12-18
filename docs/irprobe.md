# IR camera probe

The Logitech BRIO has two sensors: the colour camera every app uses, and an infrared camera with its own IR lights that Windows Hello uses for face sign-in. OpenCV can only open the colour camera. Windows gives apps the IR camera through its frame-source API (`Windows.Media.Capture.Frames`), which Python reaches through the pywinrt packages (MIT).

Under IR light the iris turns light grey, so a dark pupil can stand out, and each IR light leaves a small bright reflection on the cornea. Pupil and reflection are what IR eye trackers measure, and both move with the eye far more cleanly than the iris outline the colour path uses. The question this probe answers is whether the BRIO's IR camera sees them at a desk distance of about 60 cm, with enough pixels to be useful.

It is a measurement only. Nothing here estimates gaze yet.

## Run it on Windows

In PowerShell, from the WebCamGaze folder:

```powershell
git pull
.venv\Scripts\python -m pip install -e ".[ir]"
.venv\Scripts\python -m webcamgaze ir-probe --list
.venv\Scripts\python -m webcamgaze ir-probe
```

* `--list` prints each IR camera Windows offers and the sizes and frame rates it can send. Nothing is recorded.
* `ir-probe` records 5 seconds. Sit as you do for calibration and look at the middle of the screen. Close other apps that use the camera first; if one holds it, the probe opens the camera shared and cannot choose its format.
* Options: `--seconds 10`, `--format 640x480` (a size from `--list`; the default is the largest), `--source 1` (another IR camera from `--list`), `--keep 0` (save no raw frames), `--out <folder>`.

It prints a summary block to send back, and saves into `%LOCALAPPDATA%\WebCamGaze\ir-probe\<time>` (or under `WEBCAMGAZE_HOME`):

* `summary.json`: the same numbers.
* `eyes.png`: enlarged close-ups of both eyes from up to six frames, IR-lit frames first.
* `frame-XX-light-on.png` / `-off` / `-unknown`: a few raw IR frames.

The images show your face. They stay on your PC unless you choose to share them.

## Reading the summary

| Line | What it means | What would be promising |
|---|---|---|
| format, fps | Size and measured frame rate of the IR stream | 30 fps or more |
| IR light on in … of frames | Windows Hello cameras often flash their lights on alternate frames | Any lit frames at all; half is normal |
| brightness on/off | Mean grey level of lit and unlit frames | A clear gap, so lit frames can be picked |
| Face found | Share of frames where MediaPipe found the face in the IR image | Most frames |
| Eye width, iris across | Pixels from corner to corner, and across the iris | Iris 15 px or more; under about 8 px the pupil is only a few pixels |
| Pupil contrast | Iris brightness minus pupil-centre brightness, divided by iris brightness, on lit frames | Above about 0.2 means a dark pupil shows |
| glint | Brightest pixel in the iris above the iris level, 0 to 1 | Above about 0.3 means the light's reflection shows |

These thresholds are rough guides, not gates. The close-ups in `eyes.png` are the best check.
