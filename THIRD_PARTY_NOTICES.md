# Third-party notices

| Component | Use | License |
|---|---|---|
| MediaPipe (`mediapipe`) | Face Landmarker runtime | Apache-2.0 |
| Face Landmarker model (`face_landmarker.task`, float16 v1) | Downloaded at first run, pinned by SHA-256 | Apache-2.0 (MediaPipe model card) |
| OpenCV (`opencv-contrib-python`, installed by MediaPipe) | Camera capture, image encode and decode | Apache-2.0 |
| NumPy | Arrays | BSD-3-Clause |

Test-only: MediaPipe's `portrait.jpg` test asset (Apache-2.0) is downloaded by the test suite and is not stored in this repository.

The model's training-data terms still need checking before shipping (plan gate W13).
