"""
Thread 3: AI Inference — Thuần RK3588 Edge:
  - Feature Extractor: dms_feature_extractor.rknn (RK3588 NPU — cấu hình qua RKNN_CORE_MASK)
  - TCN Classifier:    dms_tcn_classifier.onnx    (ARM CPU — ONNX Runtime tối ưu SessionOptions)

Chạy lấy mẫu ở tần suất TARGET_FPS (5 Hz = mỗi 200ms cho cửa sổ 3.2s của TCN),
đồng thời đo tách bạch độ trễ thực thi thuần (ms) của từng model và FPS suy luận thực tế.
"""
from collections import deque
from dataclasses import dataclass
import os
import threading
import time
from typing import Optional

import numpy as np
import onnxruntime as ort

from src.classifier.state_machine import DriverStateMachine
from src.config import (
    AI_CPU_CORES,
    ALPHA,
    CLASSIFIER_ONNX,
    CPU_AFFINITY_ENABLED,
    DROWSY_THRESHOLD,
    EXTRACTOR_RKNN,
    MAR_THRESHOLD,
    PERF_LOG_ENABLED,
    PERF_LOG_INTERVAL,
    PERF_WARMUP_STEPS,
    PERF_WINDOW_SIZE,
    RKNN_CORE_MASK,
    SAMPLE_INTERVAL,
    SEQ_LEN,
    TCN_ALLOW_SPINNING,
    TCN_INTER_THREADS,
    TCN_INTRA_THREADS,
    YAWN_COOLDOWN_SEC,
)
from src.inference.preprocessor import preprocess_crop_uint8
from src.shared_state import SharedState
from src.utils import (
    apply_thread_affinity,
    configure_win_console,
    read_soc_temp_c,
    restore_standard_logging,
    temporary_thread_affinity,
)

configure_win_console()

try:
    from rknnlite.api import RKNNLite
    restore_standard_logging()
except ImportError:
    RKNNLite = None


def resolve_rknn_core_mask(mask_name: str, rknn_cls=None):
    """
    Ánh xạ chuỗi cấu hình `RKNN_CORE_MASK` sang hằng số phần cứng của `RKNNLite`.
    Fallback an toàn về `NPU_CORE_0` nếu tên cấu hình không hợp lệ.
    """
    cls = rknn_cls if rknn_cls is not None else RKNNLite
    key = (mask_name or 'NPU_CORE_0').strip().upper()
    valid_names = ('NPU_CORE_0', 'NPU_CORE_0_1', 'NPU_CORE_0_1_2', 'NPU_CORE_AUTO')

    if cls is None:
        return (0, key if key in valid_names else 'NPU_CORE_0')

    mapping = {
        name: getattr(cls, name)
        for name in valid_names
        if hasattr(cls, name)
    }
    if key in mapping:
        return mapping[key], key

    fallback_name = 'NPU_CORE_0'
    print(f"⚠️  RKNN_CORE_MASK='{mask_name}' không hợp lệ — fallback về {fallback_name}")
    return getattr(cls, fallback_name, 0), fallback_name


def build_tcn_session_options(
    intra_threads: int = TCN_INTRA_THREADS,
    inter_threads: int = TCN_INTER_THREADS,
    allow_spinning: bool = TCN_ALLOW_SPINNING,
) -> ort.SessionOptions:
    """
    Tạo SessionOptions chống tranh chấp CPU cho dms_tcn_classifier.onnx:
      - Giới hạn luồng khớp cụm nhân AI_CPU_CORES (tránh tranh chấp với MediaPipe).
      - Tắt busy-wait spinning để nhân CPU về 0% trong khoảng nghỉ giữa nhịp 5Hz.
      - Giữ nguyên 100% độ chính xác dự đoán FP32.
    """
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if intra_threads and intra_threads > 0:
        opts.intra_op_num_threads = int(intra_threads)
    if inter_threads and inter_threads > 0:
        opts.inter_op_num_threads = int(inter_threads)
    if not allow_spinning:
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')
    return opts


@dataclass(frozen=True)
class PerfSnapshot:
    """Ảnh chụp hiệu năng suy luận thuần của dms_feature_extractor.rknn + dms_tcn_classifier.onnx."""
    extractor_ms: float
    tcn_ms: float
    total_infer_ms: float
    infer_p95_ms: float
    inference_fps: float


class InferencePerfTracker:
    """
    Theo dõi độ trễ thực tế (ms) và FPS suy luận thuần của 2 mô hình Edge:
      - dms_feature_extractor.rknn (RK3588 NPU)
      - dms_tcn_classifier.onnx    (ARM CPU)
    """

    def __init__(
        self,
        window_size: int = PERF_WINDOW_SIZE,
        warmup_steps: int = PERF_WARMUP_STEPS,
    ):
        self.window_size = max(1, int(window_size))
        self.warmup_steps = max(0, int(warmup_steps))
        self._ext_times: deque = deque(maxlen=self.window_size)
        self._tcn_times: deque = deque(maxlen=self.window_size)
        self._total_times: deque = deque(maxlen=self.window_size)
        self._ext_count: int = 0
        self._tcn_count: int = 0

    def record(
        self,
        extractor_ms: float,
        tcn_ms: Optional[float] = None,
    ) -> PerfSnapshot:
        """Ghi nhận độ trễ thuần (ms) cho 1 chu kỳ suy luận."""
        ext_ms = max(0.0, float(extractor_ms))
        self._ext_count += 1
        if self._ext_count > self.warmup_steps:
            self._ext_times.append(ext_ms)

        avg_ext = float(np.mean(self._ext_times)) if self._ext_times else ext_ms

        if tcn_ms is not None:
            t_ms = max(0.0, float(tcn_ms))
            total_ms = ext_ms + t_ms
            self._tcn_count += 1
            if self._tcn_count > self.warmup_steps:
                self._tcn_times.append(t_ms)
                self._total_times.append(total_ms)

            avg_tcn = float(np.mean(self._tcn_times)) if self._tcn_times else t_ms
            if self._total_times:
                avg_total = float(np.mean(self._total_times))
                p95_ms = float(np.percentile(self._total_times, 95))
            else:
                avg_total = avg_ext + avg_tcn
                p95_ms = total_ms
        else:
            avg_tcn = 0.0
            avg_total = avg_ext
            p95_ms = (
                float(np.percentile(self._ext_times, 95))
                if self._ext_times
                else ext_ms
            )

        ai_fps = 1000.0 / max(avg_total, 0.001)
        return PerfSnapshot(
            extractor_ms=avg_ext,
            tcn_ms=avg_tcn,
            total_infer_ms=avg_total,
            infer_p95_ms=p95_ms,
            inference_fps=ai_fps,
        )


class InferenceEngine(threading.Thread):
    """
    Thread chạy suy luận Edge-AI ở nhịp lấy mẫu 5 Hz:
      1. Đọc face_crop, eye_crop, mouth_crop từ SharedState
      2. Resize siêu nhẹ → (1, 224, 224, 3) uint8 NHWC
      3. dms_feature_extractor.rknn trên NPU → feature vector (256,) + attn_w (3,)
      4. Khi đủ 16 frames → dms_tcn_classifier.onnx trên CPU → probs (2,)
      5. EMA smoothing + 3-Level classification + cập nhật Latency / Real AI FPS
    """

    def __init__(self, shared_state: SharedState):
        super().__init__(daemon=True, name='InferenceThread')
        self.shared_state = shared_state
        self._stopped = False
        self.rknn = None

        self.feature_buffer = deque(maxlen=SEQ_LEN)
        self.state_machine = DriverStateMachine(
            drowsy_threshold=DROWSY_THRESHOLD,
            mar_threshold=MAR_THRESHOLD,
            alpha=ALPHA,
            yawn_cooldown_sec=YAWN_COOLDOWN_SEC,
        )
        self._perf = InferencePerfTracker(
            window_size=PERF_WINDOW_SIZE,
            warmup_steps=PERF_WARMUP_STEPS,
        )
        self._backend_name: str = 'INIT'

        with temporary_thread_affinity(AI_CPU_CORES, enabled=CPU_AFFINITY_ENABLED):
            self._init_sessions()

    def _init_sessions(self) -> None:
        """Khởi tạo phiên RKNN NPU cho Extractor và ONNX CPU cho TCN Classifier."""
        if RKNNLite is None:
            raise RuntimeError(
                '❌ Thư viện rknnlite không khả dụng — nhánh này yêu cầu RK3588 NPU '
                'để thực thi dms_feature_extractor.rknn.'
            )
        if not os.path.exists(EXTRACTOR_RKNN):
            raise FileNotFoundError(
                f'❌ Không tìm thấy mô hình RKNN: {EXTRACTOR_RKNN}'
            )
        if not os.path.exists(CLASSIFIER_ONNX):
            raise FileNotFoundError(
                f'❌ Không tìm thấy mô hình TCN ONNX: {CLASSIFIER_ONNX}'
            )

        core_mask_val, mask_label = resolve_rknn_core_mask(RKNN_CORE_MASK)
        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(EXTRACTOR_RKNN)
        if ret != 0:
            raise RuntimeError(f'load_rknn thất bại (code={ret})')
        ret = self.rknn.init_runtime(core_mask=core_mask_val)
        if ret != 0:
            raise RuntimeError(f'init_runtime thất bại (code={ret})')

        self._backend_name = f'RKNN_{mask_label}'
        print(f'🚀 Feature Extractor: RKNN NPU ({mask_label})')

        tcn_opts = build_tcn_session_options()
        self.session_classifier = ort.InferenceSession(
            CLASSIFIER_ONNX,
            sess_options=tcn_opts,
            providers=['CPUExecutionProvider'],
        )
        with self.shared_state.lock:
            self.shared_state.inference_backend = self._backend_name
        print(
            f'🧠 TCN Classifier: ONNX (CPUExecutionProvider, '
            f'threads={TCN_INTRA_THREADS}, spin={TCN_ALLOW_SPINNING})'
        )

    def run(self) -> None:
        """Vòng lặp suy luận chạy trên cụm nhân AI_CPU_CORES."""
        apply_thread_affinity(
            AI_CPU_CORES, enabled=CPU_AFFINITY_ENABLED, role='InferenceThread'
        )
        print('🧠 Inference thread started')
        last_inference_time = time.time()
        last_perf_log_time = last_inference_time

        while not self._stopped:
            current_time = time.time()
            if (current_time - last_inference_time) < SAMPLE_INTERVAL:
                time.sleep(0.01)
                continue

            last_inference_time = current_time

            with self.shared_state.lock:
                face      = self.shared_state.face_crop
                eye       = self.shared_state.eye_crop
                mouth     = self.shared_state.mouth_crop
                mar       = self.shared_state.current_mar
                detected  = self.shared_state.face_detected
                last_yawn = self.shared_state.last_yawn_time

            if not detected or face is None or eye is None or mouth is None:
                with self.shared_state.lock:
                    self.shared_state.inference_fps  = 0.0
                    self.shared_state.extractor_ms   = 0.0
                    self.shared_state.tcn_ms         = 0.0
                    self.shared_state.total_infer_ms = 0.0
                    self.shared_state.infer_p95_ms   = 0.0
                continue

            # 1. Tiền xử lý siêu nhẹ: resize uint8 NHWC (1, 224, 224, 3)
            f_uint8 = preprocess_crop_uint8(face)
            e_uint8 = preprocess_crop_uint8(eye)
            m_uint8 = preprocess_crop_uint8(mouth)

            # 2. Suy luận dms_feature_extractor.rknn trên NPU (đo thuần model)
            t_ext_start = time.perf_counter()
            outputs = self.rknn.inference(inputs=[f_uint8, e_uint8, m_uint8])
            extractor_ms = (time.perf_counter() - t_ext_start) * 1000.0

            frame_feature = outputs[0]    # [1, 256] float
            attn_w = outputs[1]           # [1, 3]   float
            region_weights = attn_w[0].tolist()
            self.feature_buffer.append(frame_feature[0])

            # 3. Suy luận dms_tcn_classifier.onnx trên CPU khi đủ chuỗi 16 frames
            if len(self.feature_buffer) == SEQ_LEN:
                feat_seq = np.stack(
                    list(self.feature_buffer), axis=0
                )[np.newaxis].astype(np.float32)

                t_tcn_start = time.perf_counter()
                probs = self.session_classifier.run(
                    None, {'sequence_features': feat_seq}
                )[0][0]
                tcn_ms = (time.perf_counter() - t_tcn_start) * 1000.0

                perf = self._perf.record(extractor_ms=extractor_ms, tcn_ms=tcn_ms)
                raw_drowsy_prob = float(probs[0])
                is_recently_yawning = (
                    (current_time - last_yawn) <= YAWN_COOLDOWN_SEC
                )
                state = self.state_machine.update(
                    raw_drowsy_prob, mar, is_recently_yawning
                )

                with self.shared_state.lock:
                    self.shared_state.level_id             = state.level_id
                    self.shared_state.smoothed_drowsy_prob = state.smoothed_drowsy_prob
                    self.shared_state.raw_drowsy_prob      = raw_drowsy_prob
                    self.shared_state.region_weights       = region_weights
                    self.shared_state.is_recently_yawning  = is_recently_yawning
                    self.shared_state.buffer_ready         = True
                    self.shared_state.label_text           = state.label_text
                    self.shared_state.label_color          = state.color
                    self.shared_state.inference_fps        = perf.inference_fps
                    self.shared_state.extractor_ms         = perf.extractor_ms
                    self.shared_state.tcn_ms               = perf.tcn_ms
                    self.shared_state.total_infer_ms       = perf.total_infer_ms
                    self.shared_state.infer_p95_ms         = perf.infer_p95_ms
            else:
                perf = self._perf.record(extractor_ms=extractor_ms, tcn_ms=None)
                with self.shared_state.lock:
                    self.shared_state.region_weights = region_weights
                    self.shared_state.inference_fps  = perf.inference_fps
                    self.shared_state.extractor_ms   = perf.extractor_ms
                    self.shared_state.tcn_ms         = perf.tcn_ms
                    self.shared_state.total_infer_ms = perf.total_infer_ms
                    self.shared_state.infer_p95_ms   = perf.infer_p95_ms

            if PERF_LOG_ENABLED and (current_time - last_perf_log_time) >= PERF_LOG_INTERVAL:
                last_perf_log_time = current_time
                budget_pct = (perf.total_infer_ms / (SAMPLE_INTERVAL * 1000.0)) * 100.0
                soc_temp = read_soc_temp_c()
                temp_str = f' | SoC: {soc_temp:.1f}°C' if soc_temp is not None else ''
                print(
                    f'[Perf][{self._backend_name}] '
                    f'AI: {perf.total_infer_ms:.1f}ms '
                    f'(RKNN: {perf.extractor_ms:.1f}ms | TCN: {perf.tcn_ms:.1f}ms | '
                    f'P95: {perf.infer_p95_ms:.1f}ms) | '
                    f'Real FPS: {perf.inference_fps:.1f} | '
                    f'Budget: {budget_pct:.1f}%{temp_str}'
                )

    def stop(self) -> None:
        """Dừng thread và giải phóng tài nguyên RKNN NPU."""
        self._stopped = True
        if self.rknn is not None:
            try:
                self.rknn.release()
                self.rknn = None
                print('🧹 RKNN runtime đã giải phóng')
            except Exception:
                pass
