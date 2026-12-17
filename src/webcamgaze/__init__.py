"""Webcam eye-gaze control for Windows.

Phase 0: camera capture, MediaPipe Face Landmarker, per-frame gaze packets, a
30 fps benchmark (gate W1) and lossless record/replay (gate W2).
Phase 1: per-user calibration, One Euro filtering and the accuracy, jitter,
latency and drift checks (gates W3 to W6).
"""

__version__ = "0.2.10"
