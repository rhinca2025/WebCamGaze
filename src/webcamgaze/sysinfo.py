"""Machine facts that go into every result file, so numbers stay comparable."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys


def _powershell(command: str) -> str:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_name() -> str:
    if sys.platform == "win32":
        name = _powershell("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
        if name:
            return name
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def camera_names() -> list[str]:
    """Names of camera devices as Windows lists them.

    Windows does not promise that this order matches OpenCV's camera index, so
    use it to identify the model, not to pick an index.
    """
    if sys.platform != "win32":
        return []
    out = _powershell(
        "Get-CimInstance Win32_PnPEntity | "
        "Where-Object { $_.PNPClass -in @('Camera','Image') -and $_.Status -eq 'OK' } | "
        "Select-Object -ExpandProperty Name | ConvertTo-Json"
    )
    if not out:
        return []
    try:
        names = json.loads(out)
    except json.JSONDecodeError:
        return []
    return [names] if isinstance(names, str) else list(names)


def collect() -> dict:
    import cv2
    import mediapipe
    import numpy

    from webcamgaze import __version__

    return {
        "webcamgaze": __version__,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "mediapipe": mediapipe.__version__,
        "opencv": cv2.__version__,
        "numpy": numpy.__version__,
        "cameras": camera_names(),
    }
