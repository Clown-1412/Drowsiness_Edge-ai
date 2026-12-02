"""
Cấu hình tập trung cho DMS Edge-AI Pipeline (RK3588 NPU + ARM CPU).
Tối ưu chuyên biệt cho bộ 3 mô hình:
  - dms_feature_extractor.rknn (RK3588 NPU)
  - dms_tcn_classifier.onnx    (ARM CPU — ONNX Runtime)
  - face_landmarker.task       (ARM CPU — MediaPipe XNNPACK)
"""
import sys
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Đường dẫn Project & Models
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR    = PROJECT_ROOT / 'models'

EXTRACTOR_RKNN  = str(MODEL_DIR / 'dms_feature_extractor.rknn')
CLASSIFIER_ONNX = str(MODEL_DIR / 'dms_tcn_classifier.onnx')
LANDMARK_TASK   = str(MODEL_DIR / 'face_landmarker.task')
LANDMARK_URL    = (
    'https://storage.googleapis.com/mediapipe-models/'
    'face_landmarker/face_landmarker/float16/1/face_landmarker.task'
)

# ──────────────────────────────────────────────────────────────────────────────
# Tham số Model — KHÔNG ĐƯỢC THAY ĐỔI
# ──────────────────────────────────────────────────────────────────────────────
SEQ_LEN         = 16            # Số frame cho TCN sequence
IMG_SIZE        = 224           # Kích thước ảnh input NPU (224x224 uint8 NHWC)
TARGET_FPS      = 5             # Tần suất lấy mẫu inference (5 lần/giây)
SAMPLE_INTERVAL = 1.0 / TARGET_FPS   # 0.2 s / sample

# ──────────────────────────────────────────────────────────────────────────────
# Ngưỡng phân loại
# ──────────────────────────────────────────────────────────────────────────────
DROWSY_THRESHOLD  = 0.55        # Ngưỡng kích hoạt Drowsy
MAR_THRESHOLD     = 0.70        # Ngưỡng ngáp: MAR >= 0.70
ALPHA             = 0.60        # Hệ số EMA smoothing
YAWN_COOLDOWN_SEC = 4.0         # Cooldown sau khi ngáp (giây)

# ──────────────────────────────────────────────────────────────────────────────
# Camera
# ──────────────────────────────────────────────────────────────────────────────
CAMERA_INDEX  = 0
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480

# ──────────────────────────────────────────────────────────────────────────────
# MediaPipe
# ──────────────────────────────────────────────────────────────────────────────
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE       = 0.5

# ──────────────────────────────────────────────────────────────────────────────
# Cấu hình CAN Bus (RK3588 Native SocketCAN can0 / PC dev test)
# ──────────────────────────────────────────────────────────────────────────────
CAN_ENABLED          = False           # Bật/tắt CAN Bus (True khi chạy với phần cứng CAN)
CAN_INTERFACE        = 'socketcan' if sys.platform.startswith('linux') else 'virtual'
CAN_CHANNEL          = 'can0' if sys.platform.startswith('linux') else 'vcan0'
CAN_BAUDRATE         = 500000          # CAN bus baudrate (500 kbps)
CAN_ARBITRATION_ID   = 0x200           # CAN message ID (11-bit standard)
CAN_SEND_INTERVAL    = 0.2             # Chu kỳ gửi CAN (giây) — 5Hz đồng bộ với Inference
CAN_FEEDBACK_ID      = 0x201           # CAN message ID phản hồi từ ECU Alert ESP32
CAN_WATCHDOG_TIMEOUT = 1.5             # Thời gian tối đa (giây) chờ phản hồi trước khi coi ECU Alert offline

# ──────────────────────────────────────────────────────────────────────────────
# Cấu hình Hiển thị (HUD Overlay & Face Bounding Box)
# ──────────────────────────────────────────────────────────────────────────────
HUD_OVERLAY_ENABLED = True             # Bật/tắt toàn bộ bảng HUD Overlay dưới đáy màn hình
FACE_BBOX_ENABLED   = False            # Bật/tắt Bounding Box tracking khuôn mặt kèm nhãn trạng thái

# ──────────────────────────────────────────────────────────────────────────────
# Cấu hình Dashboard Bridge (Streaming Video & Telemetry lên Web Dashboard)
# ──────────────────────────────────────────────────────────────────────────────
BRIDGE_ENABLED      = True             # Bật/tắt Dashboard Bridge (False = không khởi động server)
BRIDGE_HOST         = '0.0.0.0'        # Bind address (0.0.0.0 = mọi interface mạng)
BRIDGE_PORT         = 8000             # Port FastAPI server
STREAM_TARGET_FPS   = 20               # FPS tối đa cho video stream (20 FPS, tiết kiệm CPU)
STREAM_JPEG_QUALITY = 70               # Chất lượng nén JPEG (0–100, 70 = cân bằng chất lượng/dung lượng)
SHM_VIDEO_NAME      = 'dms_video_shm'  # Tên POSIX Shared Memory cho video frames
TELEMETRY_PUSH_HZ   = 10               # Tần suất đẩy telemetry JSON (Hz)

# ──────────────────────────────────────────────────────────────────────────────
# Cấu hình Đo hiệu năng suy luận AI (Latency & Real AI FPS)
# ──────────────────────────────────────────────────────────────────────────────
PERF_WINDOW_SIZE  = 15       # Số mẫu cửa sổ trượt (15 mẫu @ 5Hz ≈ 3.0 giây)
PERF_WARMUP_STEPS = 5        # Bỏ qua 5 mẫu đầu tiên khỏi thống kê Avg/P95
PERF_LOG_ENABLED  = False    # Bật/tắt in log benchmark định kỳ ra console
PERF_LOG_INTERVAL = 5.0      # Chu kỳ in log hiệu năng (giây)

# ──────────────────────────────────────────────────────────────────────────────
# Cấu hình Tối ưu Phần cứng Edge (RK3588 NPU & Chống tranh chấp CPU big.LITTLE)
# ──────────────────────────────────────────────────────────────────────────────
# Chọn chế độ nhân NPU cho dms_feature_extractor.rknn:
#   'NPU_CORE_0'     : 1 nhân NPU (tiết kiệm điện nhất, chừa 2 nhân NPU cho tác vụ khác)
#   'NPU_CORE_0_1'   : 2 nhân NPU (cân bằng tốc độ / điện năng, chừa 1 nhân dự phòng)
#   'NPU_CORE_0_1_2' : Gộp cả 3 nhân NPU (tốc độ suy luận cao nhất, sai số = 0)
RKNN_CORE_MASK = 'NPU_CORE_0_1'

# Phân tách cụm nhân big.LITTLE chống tranh chấp CPU trên RK3588:
CPU_AFFINITY_ENABLED = True
IO_CPU_CORES         = (0, 1, 2, 3)   # 4x Cortex-A55: Camera I/O, CAN Bus, Web Bridge
MP_CPU_CORES         = (4, 5)         # 2x Cortex-A76: MediaPipe FaceLandmarker + Main
AI_CPU_CORES         = (6, 7)         # 2x Cortex-A76: TCN Classifier + RKNN Host

# Cấu hình luồng ONNX Runtime cho dms_tcn_classifier.onnx:
TCN_INTRA_THREADS  = 2       # Khớp số nhân AI_CPU_CORES, tránh tạo 8 thread gây nghẽn
TCN_INTER_THREADS  = 1       # TCN chạy tuần tự từng layer
TCN_ALLOW_SPINNING = False   # False = tắt spin-wait, giải phóng CPU về 0% khi chờ nhịp 5Hz
