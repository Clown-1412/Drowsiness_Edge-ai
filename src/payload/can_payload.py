"""
CAN Payload — Đóng gói và giải mã khung truyền CAN Bus E2E cho hệ thống DMS.

Thiết kế tối giản, không trường dư thừa, tích hợp CRC-8/AUTOSAR và Alive Counter:
  - Frame 0x200 (Edge-AI -> ESP32), DLC = 2 bytes:
      Byte 0: [1:0]=driver_state, [2]=face_detected, [3]=buffer_ready, [7:4]=alive_counter
      Byte 1: CRC-8/AUTOSAR (poly=0x2F, init=0xFF, xor=0xFF) trên [0x02, 0x00, Byte 0]
  - Frame 0x201 (ESP32 -> Edge-AI), DLC = 3 bytes:
      Byte 0: [1:0]=executing_state, [2]=sd_ok, [3]=i2s_ok, [7:4]=0
      Byte 1: [3:0]=echo_alive, [7:4]=esp32_alive
      Byte 2: CRC-8/AUTOSAR trên [0x02, 0x01, Byte 0, Byte 1]
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


CAN_ID_DMS_COMMAND = 0x200
CAN_ID_ALERT_FEEDBACK = 0x201
CAN_DLC_DMS_COMMAND = 2
CAN_DLC_ALERT_FEEDBACK = 3

# ── Mapping tên hiển thị ──
_STATE_NAMES = {0: "ALERT", 1: "DROWSY/YAWN", 2: "MICROSLEEP", 3: "INIT"}
_TRACKING_NAMES = {False: "NO_FACE", True: "FACE_OK"}
_BUFFER_NAMES = {False: "BUFFERING", True: "READY"}
ECU_STATE_NAMES = {0: "IDLE", 1: "DROWSY", 2: "DOZING", 3: "NO_FACE"}


def crc8_autosar(data: bytes) -> int:
    """
    Tính CRC-8/AUTOSAR (poly=0x2F, init=0xFF, xor_out=0xFF, no reflect).
    Khớp từng bit với cài đặt C++ trên firmware ESP32.
    """
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x2F) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc ^ 0xFF


@dataclass(frozen=True)
class CANPayload:
    """
    Trạng thái DMS thuần (immutable) trước khi đóng gói CAN Bus.
    Alive counter không lưu trên object dùng chung để tránh race condition đa luồng.
    """
    driver_state: int     # 0=ALERT, 1=DROWSY/YAWN, 2=MICROSLEEP, 3=INIT
    face_detected: bool   # True = Face OK, False = No Face
    buffer_ready: bool = True

    def to_bytes(self, alive_counter: int = 0, can_id: int = CAN_ID_DMS_COMMAND) -> bytes:
        """Đóng gói thành frame 2-byte kèm CRC-8/AUTOSAR."""
        return encode_can_command(self, alive_counter=alive_counter, can_id=can_id)

    def to_hex_string(self, alive_counter: int = 0, can_id: int = CAN_ID_DMS_COMMAND) -> str:
        """Biểu diễn chuỗi hex cách nhau bởi dấu cách: '0D 8A'."""
        return " ".join(
            f"{b:02X}" for b in self.to_bytes(alive_counter=alive_counter, can_id=can_id)
        )

    def to_binary_string(self, alive_counter: int = 0, can_id: int = CAN_ID_DMS_COMMAND) -> str:
        """Biểu diễn binary byte 0 để tương thích hiển thị."""
        return f"{self.to_bytes(alive_counter=alive_counter, can_id=can_id)[0]:08b}"

    def to_display_dict(self, alive_counter: int = 0) -> Dict[str, Any]:
        """Dict cho renderer hiển thị chi tiết trên HUD Overlay stream."""
        return {
            'state':        _STATE_NAMES.get(self.driver_state, "???"),
            'tracking':     _TRACKING_NAMES.get(bool(self.face_detected), "???"),
            'buffer':       _BUFFER_NAMES.get(bool(self.buffer_ready), "???"),
            'buffer_ready': self.buffer_ready,
            'hex':          self.to_hex_string(alive_counter=alive_counter),
            'binary':       self.to_binary_string(alive_counter=alive_counter),
        }


@dataclass(frozen=True)
class AlertFeedback:
    """Payload phản hồi 3-byte đã qua kiểm tra CRC-8 từ ECU Alert ESP32 (0x201)."""
    executing_state: int  # 0=IDLE, 1=DROWSY, 2=DOZING, 3=NO_FACE
    sd_ok: bool
    i2s_ok: bool
    echo_alive: int       # 0..15
    esp32_alive: int      # 0..15


def encode_can_command(
    payload: CANPayload,
    alive_counter: int = 0,
    can_id: int = CAN_ID_DMS_COMMAND,
) -> bytes:
    """Đóng gói CANPayload thành frame 0x200 chuẩn 2 bytes (packed Byte 0 + CRC-8)."""
    byte_0 = (
        (payload.driver_state & 0x03)
        | (0x04 if payload.face_detected else 0x00)
        | (0x08 if payload.buffer_ready else 0x00)
        | ((alive_counter & 0x0F) << 4)
    )
    id_prefix = bytes([(can_id >> 8) & 0xFF, can_id & 0xFF])
    crc = crc8_autosar(id_prefix + bytes([byte_0]))
    return bytes([byte_0, crc])


def decode_can_command(
    data: bytes,
    can_id: int = CAN_ID_DMS_COMMAND,
) -> Optional[Tuple[CANPayload, int]]:
    """Giải mã và xác thực CRC-8 cho frame 0x200 (2 bytes). Trả về (CANPayload, alive) hoặc None."""
    if len(data) != CAN_DLC_DMS_COMMAND:
        return None
    byte_0, rx_crc = data[0], data[1]
    id_prefix = bytes([(can_id >> 8) & 0xFF, can_id & 0xFF])
    if crc8_autosar(id_prefix + bytes([byte_0])) != rx_crc:
        return None
    payload = CANPayload(
        driver_state=byte_0 & 0x03,
        face_detected=bool(byte_0 & 0x04),
        buffer_ready=bool(byte_0 & 0x08),
    )
    alive_counter = (byte_0 >> 4) & 0x0F
    return payload, alive_counter


def encode_can_feedback(
    feedback: AlertFeedback,
    can_id: int = CAN_ID_ALERT_FEEDBACK,
) -> bytes:
    """Đóng gói AlertFeedback thành frame 0x201 chuẩn 3 bytes kèm CRC-8 (dùng cho test/sim)."""
    byte_0 = (
        (feedback.executing_state & 0x03)
        | (0x04 if feedback.sd_ok else 0x00)
        | (0x08 if feedback.i2s_ok else 0x00)
    )
    byte_1 = (feedback.echo_alive & 0x0F) | ((feedback.esp32_alive & 0x0F) << 4)
    id_prefix = bytes([(can_id >> 8) & 0xFF, can_id & 0xFF])
    crc = crc8_autosar(id_prefix + bytes([byte_0, byte_1]))
    return bytes([byte_0, byte_1, crc])


def decode_can_feedback(
    data: bytes,
    can_id: int = CAN_ID_ALERT_FEEDBACK,
) -> Optional[AlertFeedback]:
    """Giải mã và xác thực CRC-8 cho frame 0x201 (3 bytes). Trả về AlertFeedback hoặc None."""
    if len(data) != CAN_DLC_ALERT_FEEDBACK:
        return None
    byte_0, byte_1, rx_crc = data[0], data[1], data[2]
    id_prefix = bytes([(can_id >> 8) & 0xFF, can_id & 0xFF])
    if crc8_autosar(id_prefix + bytes([byte_0, byte_1])) != rx_crc:
        return None
    return AlertFeedback(
        executing_state=byte_0 & 0x03,
        sd_ok=bool(byte_0 & 0x04),
        i2s_ok=bool(byte_0 & 0x08),
        echo_alive=byte_1 & 0x0F,
        esp32_alive=(byte_1 >> 4) & 0x0F,
    )


def build_can_payload(
    level_id: int,
    face_detected: bool,
    buffer_ready: bool = True,
) -> CANPayload:
    """
    Chuyển đổi output của StateMachine thành CANPayload.

    Mapping level_id (pipeline) -> driver_state (payload):
        Level 1 (Alert)     -> 0 (ALERT)
        Level 2 (Buồn ngủ)  -> 1 (DROWSY/YAWN)
        Level 0 (Ngủ gật)   -> 2 (MICROSLEEP)
        Khác                -> 3 (INIT)

    Khi buffer_ready is False hoặc face_detected is False:
        Luôn trả về driver_state = 3 (INIT / NO_FACE).
    """
    if not buffer_ready or not face_detected:
        driver_state = 3   # INIT / NO_FACE
    else:
        state_map = {1: 0, 2: 1, 0: 2}
        driver_state = state_map.get(level_id, 3)

    return CANPayload(
        driver_state=driver_state,
        face_detected=bool(face_detected),
        buffer_ready=bool(buffer_ready),
    )
