"""Webcam eye-gaze control for Windows.

Phase 0: camera capture, MediaPipe Face Landmarker, per-frame gaze packets, a
30 fps benchmark (gate W1) and lossless record/replay (gate W2).
Phase 1: per-user calibration, One Euro filtering and the accuracy, jitter,
latency and drift checks (gates W3 to W6).
"""

import os as _os

__version__ = "0.2.16"

# Fitting does hundreds of small matrix solves. On a many-core PC, OpenBLAS's
# default of one thread per core made a 2-second fit take 30 seconds on Ron's
# Windows workstation (2026-12-17) while the camera threads ran too. Four
# threads is as fast as any count on small matrices. Set before numpy loads;
# OPENBLAS_NUM_THREADS in the environment still wins.
BLAS_THREADS_DEFAULT = min(4, _os.cpu_count() or 1)
_os.environ.setdefault("OPENBLAS_NUM_THREADS", str(BLAS_THREADS_DEFAULT))
