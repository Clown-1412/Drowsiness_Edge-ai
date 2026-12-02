"""
Unit tests cho bộ đo độ trễ thực tế (ms) & FPS suy luận thuần 2 model AI.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

from src.config import (
    PERF_LOG_ENABLED,
    PERF_LOG_INTERVAL,
    PERF_WARMUP_STEPS,
    PERF_WINDOW_SIZE,
    SEQ_LEN,
)
from src.display.renderer import Renderer
from src.inference.engine import InferenceEngine, InferencePerfTracker
from src.payload.can_payload import CANPayload
from src.shared_state import SharedState


def test_config_perf_defaults():
    """Đảm bảo cấu hình mặc định đúng như kế hoạch đã duyệt."""
    assert PERF_WINDOW_SIZE == 15
    assert PERF_WARMUP_STEPS == 5
    assert PERF_LOG_ENABLED is False
    assert PERF_LOG_INTERVAL == 5.0


def test_perf_tracker_warmup_excluded_but_ui_stays_active():
    """
    Mẫu spike trong giai đoạn warm-up:
      - Vẫn trả inference_fps > 0 (để Demo UI không báo AI Engine inactive).
      - Bị loại bỏ khỏi thống kê cửa sổ trượt sau khi hết warm-up.
    """
    tracker = InferencePerfTracker(window_size=5, warmup_steps=3)

    # 3 bước warm-up rất chậm (spike 200ms)
    for _ in range(3):
        snap = tracker.record(extractor_ms=200.0, tcn_ms=None)
        assert snap.inference_fps == pytest.approx(5.0, rel=1e-3)
        assert snap.tcn_ms == 0.0

    # Bước thứ 4 (hết warm-up): chạy nhanh 10ms -> phải loại sạch 200ms trước đó
    snap = tracker.record(extractor_ms=10.0, tcn_ms=None)
    assert snap.extractor_ms == pytest.approx(10.0, rel=1e-3)
    assert snap.total_infer_ms == pytest.approx(10.0, rel=1e-3)
    assert snap.infer_p95_ms == pytest.approx(10.0, rel=1e-3)
    assert snap.inference_fps == pytest.approx(100.0, rel=1e-3)


def test_perf_tracker_buffering_does_not_pollute_ready_stats():
    """Giai đoạn buffering (tcn_ms=None) không làm sai lệch avg/P95 khi đủ 16 frame."""
    tracker = InferencePerfTracker(window_size=10, warmup_steps=2)

    # 15 bước buffering (Extractor = 12ms)
    for _ in range(15):
        snap = tracker.record(extractor_ms=12.0, tcn_ms=None)
    assert snap.extractor_ms == pytest.approx(12.0, rel=1e-3)
    assert snap.tcn_ms == 0.0
    assert snap.inference_fps == pytest.approx(1000.0 / 12.0, rel=1e-3)

    # 2 bước TCN warm-up (Extractor = 12ms, TCN = 30ms spike)
    for _ in range(2):
        snap = tracker.record(extractor_ms=12.0, tcn_ms=30.0)
        assert snap.total_infer_ms == pytest.approx(42.0, rel=1e-3)
        assert snap.inference_fps == pytest.approx(1000.0 / 42.0, rel=1e-3)

    # 5 bước steady-state: Extractor = 12ms, TCN = 3ms -> total = 15ms -> 66.67 FPS
    for _ in range(5):
        snap = tracker.record(extractor_ms=12.0, tcn_ms=3.0)

    assert snap.extractor_ms == pytest.approx(12.0, rel=1e-3)
    assert snap.tcn_ms == pytest.approx(3.0, rel=1e-3)
    assert snap.total_infer_ms == pytest.approx(15.0, rel=1e-3)
    assert snap.infer_p95_ms == pytest.approx(15.0, rel=1e-3)
    assert snap.inference_fps == pytest.approx(1000.0 / 15.0, rel=1e-3)


def test_perf_tracker_p95_and_zero_division_guard():
    """Kiểm tra tính P95 khi có spike và bảo vệ chia cho 0."""
    tracker = InferencePerfTracker(window_size=10, warmup_steps=0)

    # 9 mẫu 10ms + 1 mẫu spike 50ms -> P95 phải gần 50ms
    for _ in range(9):
        tracker.record(extractor_ms=8.0, tcn_ms=2.0)
    snap = tracker.record(extractor_ms=40.0, tcn_ms=10.0)
    assert snap.total_infer_ms == pytest.approx(14.0, rel=1e-3)
    assert snap.infer_p95_ms > 30.0
    assert snap.inference_fps == pytest.approx(1000.0 / 14.0, rel=1e-3)

    # Bảo vệ chia cho 0 khi latency = 0.0ms
    zero_tracker = InferencePerfTracker(window_size=5, warmup_steps=0)
    z = zero_tracker.record(extractor_ms=0.0, tcn_ms=0.0)
    assert z.inference_fps == pytest.approx(1_000_000.0, rel=1e-3)


def test_shared_state_telemetry_snapshot_backward_compatible():
    """Đảm bảo telemetry JSON giữ nguyên 100% key cũ của Demo UI và thêm key mới."""
    state = SharedState()
    state.inference_fps = 66.7
    state.extractor_ms = 12.1
    state.tcn_ms = 2.9
    state.total_infer_ms = 15.0
    state.infer_p95_ms = 17.2
    state.inference_backend = "RKNN_NPU"

    snap = state.get_telemetry_snapshot()
    tel = snap["telemetry"]

    # Toàn bộ 11 key cũ cho Demo UI
    for key in [
        "drowsy_prob", "raw_drowsy_prob", "mar", "region_weights",
        "level_id", "level_label", "face_detected", "buffer_ready",
        "is_yawning", "inference_fps", "camera_fps",
    ]:
        assert key in tel

    # Các key hiệu năng mới
    assert tel["inference_fps"] == pytest.approx(66.7)
    assert tel["extractor_ms"] == pytest.approx(12.1)
    assert tel["tcn_ms"] == pytest.approx(2.9)
    assert tel["total_infer_ms"] == pytest.approx(15.0)
    assert tel["infer_p95_ms"] == pytest.approx(17.2)
    assert tel["inference_backend"] == "RKNN_NPU"


def test_inference_engine_resets_metrics_when_no_face():
    """Khi không phát hiện khuôn mặt, inference_fps và latency phải reset về 0.0."""
    state = SharedState()
    state.face_detected = False
    state.inference_fps = 65.0
    state.extractor_ms = 12.0
    state.tcn_ms = 3.0
    state.total_infer_ms = 15.0
    state.infer_p95_ms = 18.0

    with patch.object(InferenceEngine, "_init_sessions", return_value=None):
        engine = InferenceEngine(state)

    # Dừng ngay sau 1 vòng lặp vượt SAMPLE_INTERVAL
    times = iter([10.0, 10.5])

    def fake_time():
        try:
            return next(times)
        except StopIteration:
            engine._stopped = True
            return 11.0

    with patch("src.inference.engine.time.time", side_effect=fake_time):
        engine.run()

    assert state.inference_fps == 0.0
    assert state.extractor_ms == 0.0
    assert state.tcn_ms == 0.0
    assert state.total_infer_ms == 0.0
    assert state.infer_p95_ms == 0.0


def test_inference_engine_measures_pure_two_model_latency():
    """
    Xác minh InferenceEngine đo thuần thời gian Extractor + TCN (không tính preprocess)
    và đẩy FPS thực tế (66.7 FPS) vào SharedState dù vòng lặp chạy nhịp 5 Hz.
    """
    state = SharedState()
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    state.face_crop = dummy_img
    state.eye_crop = dummy_img
    state.mouth_crop = dummy_img
    state.face_detected = True

    with patch.object(InferenceEngine, "_init_sessions", return_value=None):
        engine = InferenceEngine(state)

    engine._use_rknn = False
    engine._backend_name = "ONNX_CPU"
    engine._perf = InferencePerfTracker(window_size=5, warmup_steps=0)

    # Nạp sẵn SEQ_LEN - 1 phần tử để bước chạy tiếp theo kích hoạt luôn TCN
    for _ in range(SEQ_LEN - 1):
        engine.feature_buffer.append(np.zeros((256,), dtype=np.float32))

    mock_ext = MagicMock()
    mock_ext.run.return_value = (
        np.zeros((1, 256), dtype=np.float32),
        np.array([[0.4, 0.4, 0.2]], dtype=np.float32),
    )
    mock_cls = MagicMock()
    mock_cls.run.return_value = [np.array([[0.1, 0.9]], dtype=np.float32)]

    engine.session_extractor = mock_ext
    engine.session_classifier = mock_cls

    # Wall time: khởi tạo 100.0, bước 1 tại 100.25 (> SAMPLE_INTERVAL), sau đó dừng
    wall_times = iter([100.0, 100.25])

    def fake_time():
        try:
            return next(wall_times)
        except StopIteration:
            engine._stopped = True
            return 100.25

    # perf_counter: Extractor = 12ms (1.000 -> 1.012), TCN = 3ms (2.000 -> 2.003)
    perf_ticks = iter([1.000, 1.012, 2.000, 2.003])

    with patch("src.inference.engine.time.time", side_effect=fake_time), \
         patch("src.inference.engine.time.perf_counter", side_effect=lambda: next(perf_ticks)):
        engine.run()

    assert state.buffer_ready is True
    assert state.extractor_ms == pytest.approx(12.0, rel=1e-3)
    assert state.tcn_ms == pytest.approx(3.0, rel=1e-3)
    assert state.total_infer_ms == pytest.approx(15.0, rel=1e-3)
    assert state.infer_p95_ms == pytest.approx(15.0, rel=1e-3)
    assert state.inference_fps == pytest.approx(1000.0 / 15.0, rel=1e-3)


def test_renderer_draws_hud_with_ai_fps_and_latency():
    """Renderer hoạt động với cả chữ ký mới lẫn chữ ký mặc định."""
    renderer = Renderer()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    payload = CANPayload(driver_state=0, face_detected=True, buffer_ready=True)

    out = renderer.draw(
        frame=frame,
        label_text="LEVEL 1: ALERT (95.0%)",
        label_color=(0, 255, 0),
        smoothed_drowsy_prob=0.05,
        current_mar=0.25,
        region_weights=[0.4, 0.4, 0.2],
        camera_fps=30.0,
        payload=payload,
        face_detected=True,
        hud_overlay_enabled=True,
        face_bbox_enabled=True,
        face_bbox=(100, 100, 250, 250),
        inference_fps=66.7,
        total_infer_ms=15.0,
    )
    assert out.shape == (480, 640, 3)
    assert int(out.sum()) > 0
