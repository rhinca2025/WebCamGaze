# Third-party notices

| Component | Use | License |
|---|---|---|
| MediaPipe (`mediapipe`) | Face Landmarker runtime | Apache-2.0 |
| Face Landmarker model (`face_landmarker.task`, float16 v1) | Downloaded at first run, pinned by SHA-256 | Apache-2.0 (MediaPipe model card) |
| OpenCV (`opencv-contrib-python`, installed by MediaPipe) | Camera capture, image encode and decode | Apache-2.0 |
| NumPy | Arrays | BSD-3-Clause |
| EyeTrax 0.4.0 (ck-zhang/eyetrax) | Eye-mesh landmark index lists copied into `features.py`; the feature method is reimplemented | MIT, Copyright (c) 2024 ck-zhang |
| pywinrt 4 (`winrt-runtime`, `winrt-Windows.*`), optional `ir` extra, Windows only | Opens the IR camera for `wcg ir-probe`; used as an installed package, no code copied | MIT, Copyright (c) Microsoft Corporation and David Lechner |

Test-only: MediaPipe's `portrait.jpg` test asset (Apache-2.0) is downloaded by the test suite and is not stored in this repository.

EyeTrax's MIT license, which must travel with the copied index lists:

```
MIT License

Copyright (c) 2024 ck-zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The model's training-data terms still need checking before shipping (plan gate W13).
