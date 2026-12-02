"""
Thread 3: AI Inference — Feature Extractor (RKNN NPU / ONNX fallback) + TCN.
Chạy ở tần suất TARGET_FPS (5 Hz = mỗi 200ms).
Đọc detection results từ SharedState, chạy inference, cập nhật kết quả.

Feature Extractor: ưu tiên RKNN NPU (RK3588), fallback ONNX nếu không khả dụng.
TCN Classifier: luôn chạy trên ONNX CPUExecutionProvider.
Logic inference giữ nguyên 100% từ run_webcam_onnx.py L225-250.
"""
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

if sys.platform == 'win32':
    try:
        if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np

from src.config import (
    EXTRACTOR_ONNX, EXTRACTOR_RKNN, CLASSIFIER_ONNX,
    SEQ_LEN, SAMPLE_INTERVAL,
    DROWSY_THRESHOLD, MAR_THRESHOLD, ALPHA, YAWN_COOLDOWN_SEC,
    PERF_WINDOW_SIZE, PERF_WARMUP_STEPS, PERF_LOG_ENABLED, PERF_LOG_INTERVAL,
    RKNN_CORE_MASK, CPU_AFFINITY_ENABLED, AI_CPU_CORES,
    TCN_INTRA_THREADS, TCN_INTER_THREADS, TCN_ALLOW_SPINNING,
    setup_cuda_dlls,
)
from src.inference.preprocessor import preprocess_crop_uint8, to_onnx_input
from src.classifier.state_machine import DriverStateMachine
from src.runtime_tuning import apply_thread_affinity, temporary_thread_affinity
from src.shared_state import SharedState

# ── Detect RKNN availability (graceful fallback) ──
try:
    from rknnlite.api import RKNNLite
    RKNN_AVAILABLE = True
    # Khôi phục logging nếu rknnlite làm biến dạng logging._nameToLevel
    import logging
    for name, lvl in {'CRITICAL': 50, 'ERROR': 40, 'WARNING': 30, 'INFO': 20, 'DEBUG': 10, 'NOTSET': 0}.items():
        logging._nameToLevel[name] = lvl
        logging._levelToName[lvl] = name
except ImportError:
    RKNN_AVAILABLE = False

# ── Nạp DLL CUDA TRƯỚC khi import onnxruntime ──
setup_cuda_dlls()
import onnxruntime as ort


def _read_soc_temp_c() -> Optional[float]:
    """Đọc nhiệt độ SoC (°C) trên Linux/Orange Pi 5. Trả về None nếu không khả dụng."""
    if not sys.platform.startswith('linux'):
        return None
    try:
        with open('/sys/class/thermal/thermal_zone0/temp', 'r', encoding='utf-8') as f:
            raw = float(f.read().strip())
        return raw / 1000.0 if raw > 200.0 else raw
    except Exception:
        return None


def resolve_rknn_core_mask(mask_name: str, rknn_cls=None):
    """
    Ánh xạ chuỗi cấu hình `RKNN_CORE_MASK` sang hằng số phần cứng của `RKNNLite`.
    Fallback an toàn về `NPU_CORE_0` nếu tên cấu hình không hợp lệ.

    Returns:
        Tuple (core_mask_value, normalized_mask_name)
    """
    cls = rknn_cls if rknn_cls is not None else (RKNNLite if RKNN_AVAILABLE else None)
    key = (mask_name or "NPU_CORE_0").strip().upper()
    valid_names = ("NPU_CORE_0", "NPU_CORE_0_1", "NPU_CORE_0_1_2", "NPU_CORE_AUTO")

    if cls is None:
        return (0, key if key in valid_names else "NPU_CORE_0")

    mapping = {
        name: getattr(cls, name)
        for name in valid_names
        if hasattr(cls, name)
    }
    if key in mapping:
        return mapping[key], key

    fallback_name = "NPU_CORE_0"
    print(f"⚠️  RKNN_CORE_MASK='{mask_name}' không hợp lệ — fallback về {fallback_name}")
    return getattr(cls, fallback_name, 0), fallback_name


def build_tcn_session_options(
    intra_threads: int = TCN_INTRA_THREADS,
    inter_threads: int = TCN_INTER_THREADS,
    allow_spinning: bool = TCN_ALLOW_SPINNING,
) -> ort.SessionOptions:
    """
    Tạo SessionOptions tối ưu cho TCN Classifier trên CPU:
      - Giới hạn số luồng khớp cụm nhân riêng (tránh tạo 8 luồng gây tranh chấp với MediaPipe).
      - Tắt busy-wait spinning khi allow_spinning=False để CPU về 0% lúc chờ nhịp 5Hz.
      - Hoàn toàn không thay đổi độ chính xác toán học (FP32).
    """
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if intra_threads and intra_threads > 0:
        opts.intra_op_num_threads = int(intra_threads)
    if inter_threads and inter_threads > 0:
        opts.inter_op_num_threads = int(inter_threads)
    if not allow_spinning:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return opts


@dataclass(frozen=True)
class PerfSnapshot:
    """Ảnh chụp hiệu năng suy luận thuần của 2 mô hình AI (Extractor + TCN)."""
    extractor_ms: float
    tcn_ms: float
    total_infer_ms: float
    infer_p95_ms: float
    inference_fps: float


class InferencePerfTracker:
    """
    Theo dõi độ trễ thực tế (ms) và FPS suy luận thuần của 2 mô hình AI:
      - Feature Extractor (RKNN NPU / ONNX)
      - TCN Classifier (ONNX CPU)

    Cơ chế:
      - Bỏ qua `warmup_steps` mẫu đầu khỏi cửa sổ trượt (Avg/P95), nhưng vẫn trả
        giá trị tức thời để UI không báo 0 FPS / AI Engine inactive lúc khởi động.
      - Tách riêng giai đoạn buffering (< SEQ_LEN, chưa chạy TCN) để không trộn
        mẫu thiếu TCN vào cửa sổ `total_times`.
    """

    def __init__(self, window_size: int = PERF_WINDOW_SIZE,
                 warmup_steps: int = PERF_WARMUP_STEPS):
        self.window_size = max(1, int(window_size))
        self.warmup_steps = max(0, int(warmup_steps))
        self._ext_times: deque = deque(maxlen=self.window_size)
        self._tcn_times: deque = deque(maxlen=self.window_size)
        self._total_times: deque = deque(maxlen=self.window_size)
        self._ext_count: int = 0
        self._tcn_count: int = 0

    def record(self, extractor_ms: float, tcn_ms: Optional[float] = None) -> PerfSnapshot:
        """
        Ghi nhận thời gian suy luận thuần (ms) cho 1 bước.

        Args:
            extractor_ms: Độ trễ thuần của Feature Extractor (ms).
            tcn_ms:       Độ trễ thuần của TCN Classifier (ms),
                          hoặc None khi đang buffering (chưa đủ SEQ_LEN frame).
        """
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
            p95_ms = float(np.percentile(self._ext_times, 95)) if self._ext_times else ext_ms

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
    Thread chạy inference ONNX ở tần suất 5 FPS.

    Pipeline (clone 100% từ demo gốc):
      1. Đọc face_crop, eye_crop, mouth_crop từ SharedState
      2. Preprocess (numpy) → (1, 3, 224, 224)
      3. Feature Extractor ONNX → feature vector (256,)
      4. Thêm vào feature_buffer (deque maxlen=16)
      5. Khi đủ 16 frames → TCN Classifier → probs (2,)
      6. EMA smoothing + 3-Level classification
      7. Cập nhật kết quả vào SharedState
    """

    def __init__(self, shared_state: SharedState):
        super().__init__(daemon=True, name="InferenceThread")
        self.shared_state = shared_state
        self._stopped = False

        # Feature buffer — giống hệt demo gốc (deque maxlen=16)
        self.feature_buffer = deque(maxlen=SEQ_LEN)

        # State machine — dùng cùng ngưỡng với demo gốc
        self.state_machine = DriverStateMachine(
            drowsy_threshold=DROWSY_THRESHOLD,
            mar_threshold=MAR_THRESHOLD,
            alpha=ALPHA,
            yawn_cooldown_sec=YAWN_COOLDOWN_SEC,
        )

        # Bộ đo độ trễ thực tế & FPS suy luận thuần 2 model
        self._perf = InferencePerfTracker(
            window_size=PERF_WINDOW_SIZE,
            warmup_steps=PERF_WARMUP_STEPS,
        )
        self._backend_name: str = "INIT"

        # Khởi tạo ONNX / RKNN sessions trong phạm vi AI_CPU_CORES
        # để các worker thread nội bộ của ONNX Runtime thừa kế đúng cụm nhân riêng
        with temporary_thread_affinity(AI_CPU_CORES, enabled=CPU_AFFINITY_ENABLED):
            self._init_sessions()

    def _init_sessions(self):
        """
        Khởi tạo backend suy luận:
          - Feature Extractor: RKNN NPU (ưu tiên) → ONNX fallback
          - TCN Classifier: luôn ONNX CPUExecutionProvider (tối ưu SessionOptions)
        """
        self._use_rknn = False

        # ── Feature Extractor: thử RKNN NPU trước ──
        if RKNN_AVAILABLE and os.path.exists(EXTRACTOR_RKNN):
            try:
                core_mask_val, mask_label = resolve_rknn_core_mask(RKNN_CORE_MASK)
                self.rknn = RKNNLite()
                ret = self.rknn.load_rknn(EXTRACTOR_RKNN)
                if ret != 0:
                    raise RuntimeError(f"load_rknn failed (code={ret})")
                ret = self.rknn.init_runtime(core_mask=core_mask_val)
                if ret != 0:
                    raise RuntimeError(f"init_runtime failed (code={ret})")
                self._use_rknn = True
                self._backend_name = f"RKNN_{mask_label}"
                print(f"🚀 Feature Extractor: RKNN NPU ({mask_label})")
            except Exception as e:
                print(f"⚠️  RKNN init thất bại: {e} — fallback về ONNX")
                self._use_rknn = False

        # ── Feature Extractor: ONNX fallback ──
        if not self._use_rknn:
            if not os.path.exists(EXTRACTOR_ONNX):
                raise FileNotFoundError(
                    f"❌ Không tìm thấy file ONNX: {EXTRACTOR_ONNX}\n"
                    "Vui lòng chạy export_to_onnx.py trước để xuất mô hình."
                )
            available = ort.get_available_providers()
            if 'CUDAExecutionProvider' in available:
                ext_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            elif 'DmlExecutionProvider' in available:
                ext_providers = ['DmlExecutionProvider', 'CPUExecutionProvider']
            else:
                ext_providers = ['CPUExecutionProvider']
            self.session_extractor = ort.InferenceSession(
                EXTRACTOR_ONNX, providers=ext_providers
            )
            active_provider = self.session_extractor.get_providers()[0]
            provider_map = {
                'CUDAExecutionProvider': 'ONNX_CUDA',
                'DmlExecutionProvider': 'ONNX_DML',
                'CPUExecutionProvider': 'ONNX_CPU',
            }
            self._backend_name = provider_map.get(active_provider, f"ONNX_{active_provider}")
            print(f"🚀 Feature Extractor: ONNX ({active_provider})")

        # ── TCN Classifier: luôn ONNX CPU với SessionOptions chống tranh chấp ──
        if not os.path.exists(CLASSIFIER_ONNX):
            raise FileNotFoundError(
                f"❌ Không tìm thấy file ONNX: {CLASSIFIER_ONNX}\n"
                "Vui lòng chạy export_to_onnx.py trước để xuất mô hình."
            )
        tcn_opts = build_tcn_session_options()
        self.session_classifier = ort.InferenceSession(
            CLASSIFIER_ONNX,
            sess_options=tcn_opts,
            providers=['CPUExecutionProvider'],
        )
        with self.shared_state.lock:
            self.shared_state.inference_backend = self._backend_name
        print(
            f"🧠 TCN Classifier: ONNX (CPUExecutionProvider, "
            f"threads={TCN_INTRA_THREADS}, spin={TCN_ALLOW_SPINNING})"
        )

    def run(self):
        """Vòng lặp inference — chạy trên thread riêng."""
        apply_thread_affinity(
            AI_CPU_CORES, enabled=CPU_AFFINITY_ENABLED, role="InferenceThread"
        )
        print("🧠 Inference thread started")
        last_inference_time = time.time()
        last_perf_log_time = last_inference_time

        while not self._stopped:
            current_time = time.time()
            elapsed = current_time - last_inference_time

            # ── Đợi đủ SAMPLE_INTERVAL (200ms = 5Hz sampling rate cho TCN) ──
            if elapsed < SAMPLE_INTERVAL:
                time.sleep(0.01)  # Sleep ngắn tránh busy-wait
                continue

            last_inference_time = current_time

            # ── Đọc crops từ SharedState ──
            with self.shared_state.lock:
                face      = self.shared_state.face_crop
                eye       = self.shared_state.eye_crop
                mouth     = self.shared_state.mouth_crop
                mar       = self.shared_state.current_mar
                detected  = self.shared_state.face_detected
                last_yawn = self.shared_state.last_yawn_time

            # Bỏ qua nếu không có mặt
            if not detected or face is None or eye is None or mouth is None:
                with self.shared_state.lock:
                    self.shared_state.inference_fps  = 0.0
                    self.shared_state.extractor_ms   = 0.0
                    self.shared_state.tcn_ms         = 0.0
                    self.shared_state.total_infer_ms = 0.0
                    self.shared_state.infer_p95_ms   = 0.0
                continue

            # ── Tiền xử lý siêu nhẹ: chỉ resize ra uint8 NHWC (1, 224, 224, 3) ──
            f_uint8 = preprocess_crop_uint8(face)
            e_uint8 = preprocess_crop_uint8(eye)
            m_uint8 = preprocess_crop_uint8(mouth)

            # ── Feature Extraction — đo thuần thời gian suy luận model ──
            if self._use_rknn:
                # RKNN NPU nhận trực tiếp uint8 NHWC, tự động chuẩn hóa ImageNet ở phần cứng
                t_ext_start = time.perf_counter()
                outputs = self.rknn.inference(inputs=[f_uint8, e_uint8, m_uint8])
                extractor_ms = (time.perf_counter() - t_ext_start) * 1000.0
                frame_feature = outputs[0]    # [1, 256] float
                attn_w = outputs[1]           # [1, 3]  float
            else:
                # ONNX Fallback: chuẩn hóa ImageNet float32 NCHW trước khi bấm giờ model
                ext_inputs = {
                    'face_input': to_onnx_input(f_uint8),
                    'eye_input': to_onnx_input(e_uint8),
                    'mouth_input': to_onnx_input(m_uint8),
                }
                t_ext_start = time.perf_counter()
                frame_feature, attn_w = self.session_extractor.run(None, ext_inputs)
                extractor_ms = (time.perf_counter() - t_ext_start) * 1000.0

            region_weights = attn_w[0].tolist()
            self.feature_buffer.append(frame_feature[0])   # shape: (256,)

            # ── TCN Classification khi đủ 16 frames — clone 100% L242-250 ──
            if len(self.feature_buffer) == SEQ_LEN:
                # (1, 16, 256) — giống hệt feat_seq trong demo gốc
                feat_seq = np.stack(
                    list(self.feature_buffer), axis=0
                )[np.newaxis].astype(np.float32)

                t_tcn_start = time.perf_counter()
                probs = self.session_classifier.run(
                    None, {'sequence_features': feat_seq}
                )[0][0]   # shape: (2,) — [prob_drowsy, prob_alert]
                tcn_ms = (time.perf_counter() - t_tcn_start) * 1000.0

                perf = self._perf.record(extractor_ms=extractor_ms, tcn_ms=tcn_ms)
                raw_drowsy_prob = float(probs[0])

                # Tính is_recently_yawning — sử dụng last_yawn_time
                # từ SharedState (được main thread cập nhật mỗi frame)
                is_recently_yawning = (
                    (current_time - last_yawn) <= YAWN_COOLDOWN_SEC
                )

                # ── State machine: EMA + 3-Level classification ──
                state = self.state_machine.update(
                    raw_drowsy_prob, mar, is_recently_yawning
                )

                # ── Cập nhật SharedState ──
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
                # Chưa đủ buffer — chỉ cập nhật region weights & hiệu năng Extractor
                perf = self._perf.record(extractor_ms=extractor_ms, tcn_ms=None)
                with self.shared_state.lock:
                    self.shared_state.region_weights = region_weights
                    self.shared_state.inference_fps  = perf.inference_fps
                    self.shared_state.extractor_ms   = perf.extractor_ms
                    self.shared_state.tcn_ms         = perf.tcn_ms
                    self.shared_state.total_infer_ms = perf.total_infer_ms
                    self.shared_state.infer_p95_ms   = perf.infer_p95_ms

            # ── Log hiệu năng định kỳ (tùy chọn qua config.PERF_LOG_ENABLED) ──
            if PERF_LOG_ENABLED and (current_time - last_perf_log_time) >= PERF_LOG_INTERVAL:
                last_perf_log_time = current_time
                budget_pct = (perf.total_infer_ms / (SAMPLE_INTERVAL * 1000.0)) * 100.0
                soc_temp = _read_soc_temp_c()
                temp_str = f" | SoC: {soc_temp:.1f}°C" if soc_temp is not None else ""
                print(
                    f"[Perf][{self._backend_name}] "
                    f"AI: {perf.total_infer_ms:.1f}ms "
                    f"(Ext: {perf.extractor_ms:.1f}ms | TCN: {perf.tcn_ms:.1f}ms | "
                    f"P95: {perf.infer_p95_ms:.1f}ms) | "
                    f"Real FPS: {perf.inference_fps:.1f} | "
                    f"Budget: {budget_pct:.1f}%{temp_str}"
                )

    def stop(self):
        """Dừng thread và giải phóng tài nguyên NPU (nếu có)."""
        self._stopped = True
        if self._use_rknn and hasattr(self, 'rknn'):
            try:
                self.rknn.release()
                print("🧹 RKNN runtime đã giải phóng")
            except Exception:
                pass
