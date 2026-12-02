"""
SharedState — Đối tượng giao tiếp giữa các thread.
Sử dụng threading.Lock đơn giản.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class SharedState:
    """
    Thread-safe shared state cho giao tiếp giữa:
      - Camera Thread  →  Main Thread (Detection)
      - Main Thread    →  Inference Thread
      - Inference Thread → Main Thread (Display / Payload)
    """
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── Camera → Detection / Display ──
    latest_frame: Optional[np.ndarray] = None
    frame_timestamp: float = 0.0

    # ── Detection → Inference (cập nhật bởi main thread mỗi frame) ──
    face_crop:     Optional[np.ndarray] = None
    eye_crop:      Optional[np.ndarray] = None
    mouth_crop:    Optional[np.ndarray] = None
    current_mar:   float = 0.0
    face_detected: bool  = False
    last_yawn_time: float = 0.0     # Cập nhật mỗi frame khi MAR >= ngưỡng

    # ── Inference → Display / Payload (cập nhật bởi inference thread) ──
    level_id:             int   = 1            # 0=Ngủ gật, 1=Tỉnh, 2=Buồn ngủ
    smoothed_drowsy_prob: float = 0.0
    raw_drowsy_prob:      float = 0.0
    region_weights:       List[float] = field(default_factory=lambda: [0.33, 0.33, 0.33])
    is_recently_yawning:  bool  = False
    buffer_ready:         bool  = False        # True khi đủ 16 frames
    label_text:           str   = "Buffering (3.2s)..."
    label_color:          Tuple[int, int, int] = (255, 255, 255)

    # ── Hệ thống & Hiệu năng AI ──
    inference_fps:     float = 0.0        # FPS suy luận thực tế của AI (1000 / avg_total_infer_ms)
    extractor_ms:      float = 0.0        # Độ trễ Feature Extractor (NPU RKNN / ONNX) (ms)
    tcn_ms:            float = 0.0        # Độ trễ TCN Classifier (CPU ONNX) (ms)
    total_infer_ms:    float = 0.0        # Tổng độ trễ suy luận thuần 2 model (extractor_ms + tcn_ms) (ms)
    infer_p95_ms:      float = 0.0        # Độ trễ phân vị 95 (phát hiện spike / thermal throttling) (ms)
    inference_backend: str   = "INIT"     # Backend thực thi Extractor (RKNN_NPU / ONNX_CUDA / ...)
    camera_fps:        float = 0.0
    can_bus_ok:        bool  = False

    # ── ECU Alert Feedback (CAN 0x201 — từ ESP32 gửi về, DLC=3) ──
    alert_ecu_connected:   bool  = False  # True khi esp32_alive & echo_alive tiến triển trong watchdog
    alert_ecu_state:       int   = 0      # Trạng thái cảnh báo đang thực thi (0=IDLE, 1=DROWSY, 2=DOZING, 3=NO_FACE)
    alert_ecu_sd_ok:       bool  = False  # Trạng thái thật MicroSD trên ESP32
    alert_ecu_i2s_ok:      bool  = False  # Trạng thái thật I2S Audio DAC trên ESP32
    alert_ecu_echo_alive:  int   = 0      # Echo alive_counter từ 0x200
    alert_ecu_esp32_alive: int   = 0      # Rolling counter nội bộ ESP32
    last_feedback_time:    float = 0.0    # time.time() lần cuối nhận gói 0x201 hợp lệ

    def get_telemetry_snapshot(self) -> dict:
        """
        Sao chép nhanh toàn bộ telemetry + CAN + status vào dict thuần Python.
        Acquire lock cực ngắn (< 50µs) — chỉ copy primitive types, không copy numpy arrays.
        Bridge Worker gọi hàm này, KHÔNG trực tiếp đọc các field.
        """
        with self.lock:
            return {
                'timestamp': time.time(),
                'telemetry': {
                    'drowsy_prob': self.smoothed_drowsy_prob,
                    'raw_drowsy_prob': self.raw_drowsy_prob,
                    'mar': self.current_mar,
                    'region_weights': list(self.region_weights),
                    'level_id': self.level_id,
                    'level_label': self.label_text,
                    'face_detected': self.face_detected,
                    'buffer_ready': self.buffer_ready,
                    'is_yawning': self.is_recently_yawning,
                    'inference_fps': self.inference_fps,
                    'extractor_ms': self.extractor_ms,
                    'tcn_ms': self.tcn_ms,
                    'total_infer_ms': self.total_infer_ms,
                    'infer_p95_ms': self.infer_p95_ms,
                    'inference_backend': self.inference_backend,
                    'camera_fps': self.camera_fps,
                },
                'can_network': {
                    'rx_0x201': {
                        'connected': self.alert_ecu_connected,
                        'executing_state': self.alert_ecu_state,
                        'hw_health': {
                            'sd_card': self.alert_ecu_sd_ok,
                            'i2s_dac': self.alert_ecu_i2s_ok,
                            'buzzer': True,  # Compatibility adapter cho Demo UI (GPIO buzzer không có phản hồi phần cứng)
                        },
                        'echo_alive': self.alert_ecu_echo_alive,
                        'esp32_alive': self.alert_ecu_esp32_alive,
                        'error_code': 0,     # Compatibility adapter cho Demo UI
                    },
                },
                'system_health': {
                    'can_bus_ok': self.can_bus_ok,
                    'ecu_alert_online': self.alert_ecu_connected,
                    'camera_fps': self.camera_fps,
                },
            }
