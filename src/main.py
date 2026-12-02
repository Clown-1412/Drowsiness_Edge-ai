"""
DMS Pipeline v2 — Entry Point.
Kiến trúc đa luồng: Camera Thread + Inference Thread + Main Thread.

Main Thread chạy: Detection (MediaPipe) + Display + Payload.
MediaPipe FaceLandmarker không thread-safe → bắt buộc chạy trên main thread.

"""
import signal
import sys
import time
from pathlib import Path

# Đảm bảo project root luôn có trong sys.path:
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import apply_thread_affinity, configure_win_console

configure_win_console()

import cv2

from src.config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT,
    LANDMARK_TASK, LANDMARK_URL,
    MIN_FACE_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE,
    MAR_THRESHOLD,
    CAN_ENABLED, CAN_INTERFACE, CAN_CHANNEL,
    CAN_BAUDRATE, CAN_ARBITRATION_ID, CAN_SEND_INTERVAL,
    CAN_FEEDBACK_ID, CAN_WATCHDOG_TIMEOUT,
    HUD_OVERLAY_ENABLED, FACE_BBOX_ENABLED,
    BRIDGE_ENABLED, BRIDGE_HOST, BRIDGE_PORT, SHM_VIDEO_NAME,
    CPU_AFFINITY_ENABLED, MP_CPU_CORES,
)
from src.shared_state import SharedState
from src.camera.capture import ThreadedCapture
from src.detection.face_extractor import FaceRegionExtractor
from src.inference.engine import InferenceEngine
from src.payload.can_payload import build_can_payload
from src.can_bus.can_sender import CANSenderThread
from src.display.renderer import Renderer
from src.bridge.ipc_manager import IPCManager


def main():
    """Điều phối toàn bộ pipeline DMS."""

    print("=" * 60)
    print("  DMS Pipeline — Multi-Thread Architecture")
    print("=" * 60)

    # ── 1. Khởi tạo SharedState ──
    state = SharedState()

    # ── 2. Khởi tạo Camera Thread ──
    print(f"Đang kết nối camera (index {CAMERA_INDEX})...")
    camera = ThreadedCapture(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT)

    # ── 3. Khởi tạo Face Extractor (MediaPipe — chạy trên main thread) ──
    print("Khởi tạo MediaPipe FaceLandmarker...")
    face_extractor = FaceRegionExtractor(
        landmark_path=LANDMARK_TASK,
        landmark_url=LANDMARK_URL,
        min_detection_confidence=MIN_FACE_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    # ── 4. Khởi tạo Inference Thread (RKNN NPU + ONNX TCN) ──
    print("Khởi tạo Edge Inference Engine (RKNN + TCN)...")
    inference = InferenceEngine(state)

    # ── 5. Khởi tạo Renderer (Frame decorator cho Web Dashboard stream) ──
    renderer = Renderer()

    # ── 6. Khởi tạo CAN Bus Sender (Giao tiếp Ngoại vi Ô tô — Hai chiều) ──
    can_sender = CANSenderThread(
        interface=CAN_INTERFACE,
        channel=CAN_CHANNEL,
        can_id=CAN_ARBITRATION_ID,
        feedback_id=CAN_FEEDBACK_ID,
        baudrate=CAN_BAUDRATE,
        send_interval=CAN_SEND_INTERVAL,
        watchdog_timeout=CAN_WATCHDOG_TIMEOUT,
        enabled=CAN_ENABLED,
        shared_state=state,
    )

    # ── 7. Khởi tạo Bridge (Process 2: Web Server) ──
    ipc_manager = None
    if BRIDGE_ENABLED:
        print(f"Khởi tạo Bridge (SharedMemory + Server Process trên cổng {BRIDGE_PORT})...")
        ipc_manager = IPCManager(
            shm_name=SHM_VIDEO_NAME,
            frame_shape=(CAMERA_HEIGHT, CAMERA_WIDTH, 3),
        )
        ipc_manager.start_server_process(host=BRIDGE_HOST, port=BRIDGE_PORT)

    # ── 8. Thiết lập Graceful Shutdown (Headless Signal Handling) ──
    running = True

    def signal_handler(signum, frame_signal):
        nonlocal running
        print(f"\n[DMS] Nhận tín hiệu ngắt ({signum}). Đang dừng pipeline...")
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    if hasattr(signal, 'SIGTERM'):
        signal.signal(signal.SIGTERM, signal_handler)

    # ── 9. Start threads ──
    camera.start()
    inference.start()
    can_sender.start()
    apply_thread_affinity(
        MP_CPU_CORES, enabled=CPU_AFFINITY_ENABLED, role='MainThread'
    )

    print("\nTất cả threads đã khởi động thành công (Headless Mode)")
    print("   Truy cập Web Dashboard để xem video stream và telemetry")
    print("   Nhấn Ctrl+C để thoát\n")

    prev_time = time.time()

    try:
        while running:
            # ── Đọc frame từ Camera Thread ──
            ret, frame = camera.read()
            if not ret or frame is None:
                time.sleep(0.001)
                continue

            current_time = time.time()

            # ── Tính FPS camera (display) ──
            camera_fps = 1.0 / max(current_time - prev_time, 0.001)
            prev_time = current_time

            # ══════════════════════════════════════════════════════════
            # Detection: MediaPipe (chạy trên main thread vì không thread-safe)
            # ══════════════════════════════════════════════════════════
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_crop, eye_crop, mouth_crop, mar, face_bbox = face_extractor.extract(
                frame_rgb
            )
            face_detected = face_crop is not None

            # ══════════════════════════════════════════════════════════
            # Đồng bộ SharedState: Ghi Detection & Đọc Snapshot (1 Lock Atomic)
            # ══════════════════════════════════════════════════════════
            with state.lock:
                # 1. Ghi nhận dữ liệu Detection cho Inference Thread
                state.face_crop     = face_crop
                state.eye_crop      = eye_crop
                state.mouth_crop    = mouth_crop
                state.face_detected = face_detected
                state.camera_fps    = camera_fps

                if face_detected:
                    state.current_mar = mar
                    if mar >= MAR_THRESHOLD:
                        state.last_yawn_time = current_time

                # 2. Đọc nhanh snapshot trạng thái để Render & Gửi CAN
                label_text          = state.label_text
                label_color         = state.label_color
                smoothed_prob       = state.smoothed_drowsy_prob
                current_mar         = state.current_mar
                region_weights      = list(state.region_weights)
                level_id            = state.level_id
                buffer_ready        = state.buffer_ready
                alert_ecu_connected = state.alert_ecu_connected
                alert_ecu_state     = state.alert_ecu_state
                alert_ecu_sd_ok     = state.alert_ecu_sd_ok
                alert_ecu_i2s_ok    = state.alert_ecu_i2s_ok
                inference_fps       = state.inference_fps
                total_infer_ms      = state.total_infer_ms

            # ── Build Payload thuần (2-byte khi đóng gói kèm CRC-8) ──
            payload = build_can_payload(level_id, face_detected, buffer_ready)

            # ── Đẩy payload sang CAN Sender Thread (non-blocking) ──
            can_sender.post(payload)

            # ── Render Bounding Box + HUD Overlay lên frame (phục vụ stream Web Dashboard) ──
            renderer.draw(
                frame=frame,
                label_text=label_text,
                label_color=label_color,
                smoothed_drowsy_prob=smoothed_prob,
                current_mar=current_mar,
                region_weights=region_weights,
                camera_fps=camera_fps,
                payload=payload,
                face_detected=face_detected,
                alert_ecu_connected=alert_ecu_connected,
                alert_ecu_state=alert_ecu_state,
                alert_ecu_sd_ok=alert_ecu_sd_ok,
                alert_ecu_i2s_ok=alert_ecu_i2s_ok,
                hud_overlay_enabled=HUD_OVERLAY_ENABLED,
                face_bbox_enabled=FACE_BBOX_ENABLED,
                face_bbox=face_bbox,
                inference_fps=inference_fps,
                total_infer_ms=total_infer_ms,
            )

            # ── Đẩy video frame & telemetry sang Dashboard Bridge (non-blocking) ──
            if ipc_manager is not None:
                ipc_manager.write_video_frame(frame)
                ipc_manager.post_telemetry(state.get_telemetry_snapshot())

    except KeyboardInterrupt:
        print("\nDừng bởi người dùng (KeyboardInterrupt)")
    finally:
        print("Đang dọn dẹp tài nguyên...")
        if ipc_manager is not None:
            try:
                ipc_manager.cleanup()
            except Exception as e:
                print(f"[Cleanup] Lỗi đóng IPC Manager: {e}")
        try:
            camera.stop()
        except Exception as e:
            print(f"[Cleanup] Lỗi dừng Camera: {e}")
        try:
            can_sender.stop()
        except Exception as e:
            print(f"[Cleanup] Lỗi dừng CAN Sender: {e}")
        try:
            inference.stop()
        except Exception as e:
            print(f"[Cleanup] Lỗi dừng Inference Engine: {e}")
        print("Đã thoát sạch pipeline DMS")


if __name__ == '__main__':
    main()
