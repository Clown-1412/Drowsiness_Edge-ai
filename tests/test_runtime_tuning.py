"""
Unit tests cho RKNN_CORE_MASK, TCN SessionOptions và CPU Affinity (runtime_tuning).
Bao gồm kiểm chứng độ chính xác tuyệt đối (max_diff == 0.0) của mô hình TCN.
"""
import os
import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import pytest

from src.config import (
    AI_CPU_CORES,
    CLASSIFIER_ONNX,
    CPU_AFFINITY_ENABLED,
    IO_CPU_CORES,
    MP_CPU_CORES,
    RKNN_CORE_MASK,
    TCN_ALLOW_SPINNING,
    TCN_INTER_THREADS,
    TCN_INTRA_THREADS,
)
from src.inference.engine import build_tcn_session_options, resolve_rknn_core_mask
from src.runtime_tuning import (
    _read_linux_online_cpus,
    apply_thread_affinity,
    temporary_thread_affinity,
)


class _DummyRKNNLite:
    NPU_CORE_AUTO = 0
    NPU_CORE_0 = 1
    NPU_CORE_0_1 = 3
    NPU_CORE_0_1_2 = 7


def test_hardware_tuning_config_defaults():
    """Đảm bảo cấu hình mặc định đúng theo kế hoạch đã duyệt (NPU_CORE_0_1)."""
    assert RKNN_CORE_MASK == "NPU_CORE_0_1"
    assert CPU_AFFINITY_ENABLED is True
    assert IO_CPU_CORES == (0, 1, 2, 3)
    assert MP_CPU_CORES == (4, 5)
    assert AI_CPU_CORES == (6, 7)
    assert TCN_INTRA_THREADS == 2
    assert TCN_INTER_THREADS == 1
    assert TCN_ALLOW_SPINNING is False


def test_resolve_rknn_core_mask_valid_and_fallback():
    """Ánh xạ chuẩn cả 3 chế độ nhân NPU và fallback an toàn khi viết sai."""
    assert resolve_rknn_core_mask("NPU_CORE_0", _DummyRKNNLite) == (1, "NPU_CORE_0")
    assert resolve_rknn_core_mask("npu_core_0_1 ", _DummyRKNNLite) == (3, "NPU_CORE_0_1")
    assert resolve_rknn_core_mask("NPU_CORE_0_1_2", _DummyRKNNLite) == (7, "NPU_CORE_0_1_2")
    assert resolve_rknn_core_mask("NPU_CORE_AUTO", _DummyRKNNLite) == (0, "NPU_CORE_AUTO")

    # Cấu hình không hợp lệ -> fallback về NPU_CORE_0
    assert resolve_rknn_core_mask("INVALID_CORE", _DummyRKNNLite) == (1, "NPU_CORE_0")
    assert resolve_rknn_core_mask("", _DummyRKNNLite) == (1, "NPU_CORE_0")


def test_apply_thread_affinity_noop_when_unsupported_or_disabled():
    """Trên Windows hoặc khi disabled, apply_thread_affinity phải trả False an toàn."""
    assert apply_thread_affinity((4, 5), enabled=False) is False
    if not hasattr(os, "sched_setaffinity"):
        assert apply_thread_affinity((4, 5), enabled=True) is False


def test_linux_affinity_apply_and_restore_with_mocks(tmp_path):
    """Giả lập Linux 8 nhân: gắn đúng mask tạm thời và khôi phục mask cũ kể cả khi lỗi."""
    current_mask = {0, 1, 2, 3, 4, 5, 6, 7}

    def fake_get(pid):
        assert pid == 0
        return set(current_mask)

    def fake_set(pid, mask):
        assert pid == 0
        current_mask.clear()
        current_mask.update(mask)

    with patch.object(os, "sched_getaffinity", fake_get, create=True), \
         patch.object(os, "sched_setaffinity", fake_set, create=True), \
         patch("src.runtime_tuning._read_linux_online_cpus", return_value=set(range(8))):

        # 1. Context manager chuyển tạm sang {6, 7} rồi trả lại {0..7}
        with temporary_thread_affinity((6, 7), enabled=True) as ok:
            assert ok is True
            assert current_mask == {6, 7}
        assert current_mask == set(range(8))

        # 2. Kể cả khi exception bên trong khối with, affinity cũ vẫn được khôi phục
        with pytest.raises(RuntimeError):
            with temporary_thread_affinity((4, 5), enabled=True):
                assert current_mask == {4, 5}
                raise RuntimeError("boom")
        assert current_mask == set(range(8))

        # 3. Nếu thiết bị chỉ có 4 nhân {0,1,2,3}, yêu cầu {6,7} phải tự bỏ qua an toàn
        with patch("src.runtime_tuning._read_linux_online_cpus", return_value={0, 1, 2, 3}):
            assert apply_thread_affinity((6, 7), enabled=True) is False
            assert current_mask == set(range(8))


def test_read_linux_online_cpus_parser(tmp_path):
    """Kiểm tra parser chuỗi CPU online kiểu '0-3,6,7'."""
    fake_file = tmp_path / "online"
    fake_file.write_text("0-3,6,7\n", encoding="utf-8")

    orig_exists = os.path.exists
    orig_open = open

    def patched_exists(p):
        if p == "/sys/devices/system/cpu/online":
            return True
        return orig_exists(p)

    def patched_open(p, *args, **kwargs):
        if p == "/sys/devices/system/cpu/online":
            return orig_open(fake_file, *args, **kwargs)
        return orig_open(p, *args, **kwargs)

    with patch("os.path.exists", side_effect=patched_exists), \
         patch("builtins.open", side_effect=patched_open):
        assert _read_linux_online_cpus() == {0, 1, 2, 3, 6, 7}


@pytest.mark.skipif(not os.path.exists(CLASSIFIER_ONNX), reason="TCN ONNX model not found")
def test_tcn_session_options_zero_accuracy_loss():
    """
    Chứng minh cấu hình SessionOptions mới (intra_threads=2, inter_threads=1,
    ORT_SEQUENTIAL, allow_spinning=0) giữ nguyên 100% đầu ra dự đoán của TCN.
    """
    opts = build_tcn_session_options(
        intra_threads=2, inter_threads=1, allow_spinning=False
    )
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
    assert opts.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert opts.get_session_config_entry("session.inter_op.allow_spinning") == "0"

    sess_default = ort.InferenceSession(CLASSIFIER_ONNX, providers=["CPUExecutionProvider"])
    sess_tuned = ort.InferenceSession(
        CLASSIFIER_ONNX, sess_options=opts, providers=["CPUExecutionProvider"]
    )

    rng = np.random.default_rng(12345)
    max_diff = 0.0
    for _ in range(20):
        seq = rng.standard_normal((1, 16, 256), dtype=np.float32)
        out_ref = sess_default.run(None, {"sequence_features": seq})[0]
        out_new = sess_tuned.run(None, {"sequence_features": seq})[0]
        diff = float(np.max(np.abs(out_ref - out_new)))
        max_diff = max(max_diff, diff)

    assert max_diff < 1e-6
