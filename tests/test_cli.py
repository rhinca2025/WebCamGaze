from webcamgaze.cli import build_parser, compact_summary


def test_parser_has_phase0_commands():
    p = build_parser()
    for cmd in ("info", "cameras", "bench", "record", "verify", "phase0"):
        assert p.parse_args([cmd] if cmd != "verify" else [cmd, "latest"]).cmd == cmd


def test_defaults_match_plan():
    a = build_parser().parse_args(["phase0"])
    assert (a.width, a.height, a.fps, a.minutes, a.seconds, a.runs) == (1280, 720, 30, 10, 60, 2)


def test_compact_summary_renders():
    w1 = {
        "pass": True,
        "camera": {"width": 1280, "height": 720, "fourcc": "MJPG", "backend": "msmf"},
        "camera_fps": 30.0,
        "pipeline_fps": 30.0,
        "pipeline_fps_per_second": {"min": 29},
        "tracker_ms": {"p50": 9.0, "p95": 12.0},
        "face_ratio": 1.0,
        "cpu": {"pct_of_machine": 5.0},
        "checks": {"cpu": True},
    }
    w2 = {
        "pass": True,
        "frames": 10,
        "seconds": 600,
        "recorded_fps": 30,
        "frames_dropped": 0,
        "frames_with_face": 10,
        "checks": {},
        "runs": [{"frames_identical": 10, "packets_identical": 10, "landmarks_identical": 10, "max_landmark_diff": 0.0, "first_mismatch_idx": None}],
    }
    sy = {"webcamgaze": "0", "os": "Windows", "python": "3.11", "mediapipe": "1", "opencv": "5", "cpu": "x", "logical_cpus": 8, "cameras": ["MEE C11Z"]}
    text = compact_summary({"system": sy, "w1": w1, "w2": w2})
    assert "W1 PASS" in text and "W2 PASS" in text and "MEE C11Z" in text
