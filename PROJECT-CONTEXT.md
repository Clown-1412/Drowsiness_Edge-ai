# PROJECT-CONTEXT

- **Project Name & Purpose:** Drowsiness Edge-AI (`Drowsiness_Edge-ai`) — hệ thống phát hiện buồn ngủ tài xế thời gian thực (MediaPipe + CNN-TCN) trên RK3588/PC, xuất cảnh báo qua CAN/UART và stream Dashboard.
- **Tech Stack:** Python 3.10+, OpenCV, MediaPipe, ONNX Runtime / RKNN, `python-can`, `pyserial`, FastAPI + SharedMemory, `pytest`.
- **Current Phase:** Refactor CAN Bus payload 2 chiều với E2E CRC-8 và kiểm tra alive counter, bỏ các trường dư thừa.
- **Key Constraints:** `0x200` (AI→ESP32) 500 kbps, 5 Hz, `DLC=2` (`driver_state`, `face_detected`, `buffer_ready`, `alive_counter`, `crc8` `0x2F`); `0x201` (ESP32→AI) `DLC=3` (`executing_state`, `sd_ok`, `i2s_ok`, `echo_alive`, `esp32_alive`, `crc8`), watchdog 1500 ms; giữ fallback `buzzer`/`error_code` trong `SharedState` cho `Demo UI`.
- **What "Done" Looks Like:** Toàn bộ `pytest` pass trên virtual CAN (drop sai CRC, timeout kẹt `esp32_alive`/`echo_alive` ≤ 1.5s, wrap `15→0`, tương thích `Demo UI`), không còn trường dư thừa.
