"""
CAN Sender — Driver truyền phát CAN Bus chạy nền đa luồng.
Quản lý kết nối SocketCAN (RK3588) hoặc Virtual CAN (PC dev test).

Phiên bản 2.1: Giao tiếp 2 chiều gọn nhẹ có E2E CRC-8 & Alive Check
  - Phát frame 0x200 (DLC=2, DMS Command + Alive + CRC-8/AUTOSAR) theo chu kỳ 5Hz.
  - Nhận frame 0x201 (DLC=3, Alert Feedback + echo_alive + esp32_alive + CRC-8) từ ESP32.
  - Kiểm tra cả esp32_alive (sức sống firmware ESP32) và echo_alive (đường truyền 0x200 tới ESP32)
    gắn trực tiếp với watchdog_timeout (1.5s).
"""
import time
import threading
from collections import deque
from typing import Optional

from src.config import CPU_AFFINITY_ENABLED, IO_CPU_CORES
from src.payload.can_payload import (
    CAN_DLC_ALERT_FEEDBACK,
    CANPayload,
    decode_can_feedback,
    encode_can_command,
)
from src.runtime_tuning import apply_thread_affinity

# ── Import python-can an toàn ──
try:
    import can
    CAN_LIB_AVAILABLE = True
except ImportError:
    can = None
    CAN_LIB_AVAILABLE = False


def _safe_print(msg: str):
    """Print với fallback khi terminal không hỗ trợ Unicode emoji."""
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', errors='replace').decode('ascii'))


# ── Tên trạng thái ECU Alert (giải mã 0x201) ──
_ALERT_STATE_NAMES = {0: "IDLE", 1: "DROWSY", 2: "DOZING", 3: "NO_FACE"}


class CANSenderThread(threading.Thread):
    """
    Thread truyền phát CAN Bus nền, tối ưu hiệu năng song song và chống tranh bus.
    Hỗ trợ E2E CRC-8/AUTOSAR và kiểm tra alive counter hai chiều (0x200 <-> 0x201).
    """

    _RECONNECT_COOLDOWN = 5.0  # giây giữa các lần thử mở lại bus khi có lỗi

    def __init__(
        self,
        interface: str = "socketcan",
        channel: str = "can0",
        can_id: int = 0x200,
        feedback_id: int = 0x201,
        baudrate: int = 500000,
        send_interval: float = 0.2,
        watchdog_timeout: float = 1.5,
        enabled: bool = True,
        shared_state=None,
    ):
        super().__init__(daemon=True, name="CANSenderThread")
        self.interface = interface
        self.channel = channel
        self.can_id = can_id
        self.feedback_id = feedback_id
        self.baudrate = baudrate
        self.send_interval = send_interval
        self.watchdog_timeout = watchdog_timeout
        self.enabled = enabled
        self._shared_state = shared_state

        # Hàng đợi 1 phần tử non-blocking — luôn ghi đè trạng thái mới nhất
        self._payload_slot: deque = deque(maxlen=1)
        self._last_payload: Optional[CANPayload] = None

        # Alive Counter phát đi (0..15 rolling counter)
        self._alive_counter: int = 0
        self._has_sent_command: bool = False

        self._stopped: bool = False
        self._bus = None
        self._last_reconnect_attempt: float = 0.0

        # Trạng thái kiểm tra alive & watchdog từ ECU Alert (0x201)
        self._has_received_feedback: bool = False
        self._prev_esp32_alive: Optional[int] = None
        self._prev_echo_alive: Optional[int] = None
        self._last_esp32_alive_time: float = 0.0
        self._last_echo_alive_time: float = 0.0
        self._alert_ecu_connected: bool = False

        if self.enabled:
            self._connect()

    # ── Trạng thái kết nối ────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        """True nếu CAN Bus handle đang mở hợp lệ."""
        return self._bus is not None

    @property
    def alert_ecu_connected(self) -> bool:
        """True nếu ECU Alert ESP32 có cả esp32_alive và echo_alive tiến triển trong watchdog."""
        return self._alert_ecu_connected

    def _connect(self):
        """Mở kết nối tới CAN Bus. Không ném ngoại lệ làm crash app."""
        if not CAN_LIB_AVAILABLE:
            _safe_print("[CAN] Thu vien python-can chua duoc cai dat. CAN Bus bi vo hieu hoa.")
            self._bus = None
            if self._shared_state is not None:
                with self._shared_state.lock:
                    self._shared_state.can_bus_ok = False
            return

        try:
            kwargs = {}
            # Trên Linux SocketCAN, bitrate được cấu hình ở mức OS (ip link set can0).
            if self.baudrate > 0 and self.interface not in ("virtual", "socketcan"):
                kwargs["bitrate"] = self.baudrate

            self._bus = can.Bus(interface=self.interface, channel=self.channel, **kwargs)
            _safe_print(
                f"[CAN] Ket noi thanh cong toi {self.interface}:{self.channel} "
                f"(TX=0x{self.can_id:X}, RX=0x{self.feedback_id:X})"
            )
            if self._shared_state is not None:
                with self._shared_state.lock:
                    self._shared_state.can_bus_ok = True
        except Exception as e:
            _safe_print(f"[CAN] Khong the mo ket noi {self.interface}:{self.channel}: {e}")
            self._bus = None
            if self._shared_state is not None:
                with self._shared_state.lock:
                    self._shared_state.can_bus_ok = False

    def _try_reconnect(self) -> bool:
        """Thử kết nối lại nếu đã vượt qua khoảng cooldown."""
        now = time.time()
        if now - self._last_reconnect_attempt < self._RECONNECT_COOLDOWN:
            return False
        self._last_reconnect_attempt = now
        _safe_print(f"[CAN] Thu ket noi lai CAN {self.interface}:{self.channel}...")
        self._connect()
        return self.is_connected

    # ── Giao diện nhận dữ liệu (Non-blocking Producer) ─────────────────────────

    def post(self, payload: CANPayload):
        """
        Main Thread gọi hàm này để cập nhật payload mới nhất.
        Hoàn toàn non-blocking: chỉ ghi đè vào deque(maxlen=1).
        """
        self._payload_slot.append(payload)

    # ── Vòng lặp truyền phát (Consumer) ───────────────────────────────────────

    def run(self):
        """Vòng lặp gửi dữ liệu định kỳ trên thread riêng."""
        apply_thread_affinity(
            IO_CPU_CORES, enabled=CPU_AFFINITY_ENABLED, role="CANSenderThread"
        )
        _safe_print("[CAN] CAN Sender thread started (Bidirectional E2E mode)")

        while not self._stopped:
            start_time = time.time()

            if len(self._payload_slot) > 0:
                self._last_payload = self._payload_slot.pop()

            if self.enabled and self._last_payload is not None:
                self._send_frame(self._last_payload)

            if self.enabled:
                self._recv_feedback()

            self._update_watchdog()

            if self._shared_state is not None:
                with self._shared_state.lock:
                    self._shared_state.can_bus_ok = self.is_connected

            elapsed = time.time() - start_time
            sleep_time = self.send_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _send_frame(self, payload: CANPayload):
        """Đóng gói cục bộ (2 bytes + CRC-8) và gửi CAN frame 0x200."""
        if not self.is_connected and not self._try_reconnect():
            return

        data = encode_can_command(
            payload,
            alive_counter=self._alive_counter,
            can_id=self.can_id,
        )

        try:
            msg = can.Message(
                arbitration_id=self.can_id,
                data=data,
                is_extended_id=False,
            )
            self._bus.send(msg)
            self._alive_counter = (self._alive_counter + 1) & 0x0F
            if not self._has_sent_command:
                # Mở cửa sổ watchdog đầy đủ cho gói echo đầu tiên sau khi bắt đầu phát
                self._has_sent_command = True
                self._last_echo_alive_time = time.time()
        except Exception as e:
            _safe_print(f"[CAN] Loi truyen du lieu: {e}")
            self._close_handle()

    # ── Nhận phản hồi từ ECU Alert (CAN ID 0x201) ─────────────────────────────

    def _recv_feedback(self):
        """
        Drain toàn bộ RX FIFO không chặn để lấy các frame 0x201 hợp lệ từ ESP32.
        Chỉ làm mới timestamp watchdog khi CRC-8 khớp và alive counter tiến triển.
        """
        if not self.is_connected:
            return

        try:
            while True:
                msg = self._bus.recv(timeout=0)
                if msg is None:
                    break

                if msg.is_extended_id or msg.is_remote_frame:
                    continue
                if msg.arbitration_id != self.feedback_id:
                    continue
                if len(msg.data) != CAN_DLC_ALERT_FEEDBACK:
                    continue

                fb = decode_can_feedback(bytes(msg.data), can_id=self.feedback_id)
                if fb is None:
                    # Frame sai CRC-8 -> bỏ qua, không làm mới watchdog hay state
                    continue

                now = time.time()
                if not self._has_received_feedback:
                    self._has_received_feedback = True
                    self._prev_esp32_alive = fb.esp32_alive
                    self._prev_echo_alive = fb.echo_alive
                    self._last_esp32_alive_time = now
                    self._last_echo_alive_time = now
                else:
                    if fb.esp32_alive != self._prev_esp32_alive:
                        self._prev_esp32_alive = fb.esp32_alive
                        self._last_esp32_alive_time = now

                    if not self._has_sent_command:
                        self._prev_echo_alive = fb.echo_alive
                        self._last_echo_alive_time = now
                    elif fb.echo_alive != self._prev_echo_alive:
                        self._prev_echo_alive = fb.echo_alive
                        self._last_echo_alive_time = now

                if self._shared_state is not None:
                    with self._shared_state.lock:
                        self._shared_state.alert_ecu_state = fb.executing_state
                        self._shared_state.alert_ecu_sd_ok = fb.sd_ok
                        self._shared_state.alert_ecu_i2s_ok = fb.i2s_ok
                        self._shared_state.alert_ecu_echo_alive = fb.echo_alive
                        self._shared_state.alert_ecu_esp32_alive = fb.esp32_alive
                        self._shared_state.last_feedback_time = now
        except Exception:
            # Không để lỗi recv làm crash thread
            pass

    def _update_watchdog(self):
        """
        Cập nhật trạng thái watchdog: ECU Alert chỉ online khi cả esp32_alive và
        echo_alive đều tiến triển trong khoảng watchdog_timeout.
        """
        if not self._has_received_feedback:
            return

        now = time.time()
        was_connected = self._alert_ecu_connected

        esp32_ok = (now - self._last_esp32_alive_time) <= self.watchdog_timeout
        echo_ok = (
            (not self._has_sent_command)
            or ((now - self._last_echo_alive_time) <= self.watchdog_timeout)
        )
        is_online = esp32_ok and echo_ok

        self._alert_ecu_connected = is_online
        if was_connected and not is_online:
            reason = "esp32_alive" if not esp32_ok else "echo_alive"
            _safe_print(f"[CAN] ECU Alert OFFLINE — qua han watchdog ({reason})")

        if self._shared_state is not None:
            with self._shared_state.lock:
                self._shared_state.alert_ecu_connected = is_online

    # ── Dọn dẹp & Giải phóng ──────────────────────────────────────────────────

    def _close_handle(self):
        """Đóng an toàn bus handle hiện tại."""
        if self._bus is not None:
            try:
                self._bus.shutdown()
            except Exception:
                pass
            self._bus = None
        self._has_sent_command = False
        if self._shared_state is not None:
            with self._shared_state.lock:
                self._shared_state.can_bus_ok = False

    def stop(self):
        """Dừng thread và đóng bus kết nối."""
        self._stopped = True
        if self.enabled:
            self._close_handle()
            _safe_print("[CAN] Da dong ket noi CAN Bus.")
