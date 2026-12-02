"""
Utility functions dùng chung cho DMS Edge-AI Pipeline:
  - Chuẩn hóa console UTF-8 & khôi phục standard logging bị rknnlite ghi đè.
  - Đọc nhiệt độ SoC Linux (RK3588 thermal zone).
  - Phân tách cụm nhân big.LITTLE chống tranh chấp CPU giữa MediaPipe, TCN và I/O.
"""
from contextlib import contextmanager
import logging
import os
import sys
from typing import Iterable, Optional, Set


def configure_win_console() -> None:
    """
    Đảm bảo console Windows không bị lỗi UnicodeEncodeError khi print tiếng Việt / emoji.
    An toàn khi gọi nhiều lần.
    """
    if sys.platform == 'win32':
        for stream in (sys.stdout, sys.stderr):
            if stream and hasattr(stream, 'reconfigure'):
                try:
                    stream.reconfigure(encoding='utf-8', errors='replace')
                except Exception:
                    pass


def restore_standard_logging() -> None:
    """
    Khắc phục bug của rknnlite làm biến dạng logging._nameToLevel trong Python.
    Đảm bảo uvicorn và standard logging không bị lỗi 'Unknown level: INFO'.
    """
    standard_levels = {
        'CRITICAL': logging.CRITICAL,
        'ERROR': logging.ERROR,
        'WARNING': logging.WARNING,
        'INFO': logging.INFO,
        'DEBUG': logging.DEBUG,
        'NOTSET': logging.NOTSET,
    }
    for name, level in standard_levels.items():
        logging._nameToLevel[name] = level
        logging._levelToName[level] = name


def read_soc_temp_c() -> Optional[float]:
    """Đọc nhiệt độ SoC (°C) trên Linux/RK3588. Trả về None nếu không khả dụng."""
    if not sys.platform.startswith('linux'):
        return None
    try:
        with open('/sys/class/thermal/thermal_zone0/temp', 'r', encoding='utf-8') as f:
            raw = float(f.read().strip())
        return raw / 1000.0 if raw > 200.0 else raw
    except Exception:
        return None


def apply_thread_affinity(
    cores: Iterable[int],
    enabled: bool = True,
    role: str = "",
) -> bool:
    """
    Gắn luồng hệ điều hành hiện tại (TID=0) vào tập nhân `cores`.
    Trên Linux, các worker thread con do luồng này sinh ra về sau sẽ tự động
    thừa kế mặt nạ CPU này. Tự động no-op trên Windows hoặc máy không đủ nhân.
    """
    if not enabled or not hasattr(os, 'sched_setaffinity'):
        return False

    target_set = {int(c) for c in cores}
    if not target_set:
        return False

    try:
        online_cpus = _read_linux_online_cpus()
        if online_cpus is not None and not target_set.issubset(online_cpus):
            return False

        os.sched_setaffinity(0, target_set)
        return True
    except OSError:
        return False


@contextmanager
def temporary_thread_affinity(cores: Iterable[int], enabled: bool = True):
    """
    Context manager tạm thời chuyển CPU affinity của luồng hiện tại sang `cores`
    (dùng khi khởi tạo threadpool của MediaPipe XNNPACK hoặc ONNX Runtime),
    sau đó khôi phục lại đúng affinity ban đầu của luồng gọi.
    """
    if not enabled or not hasattr(os, 'sched_getaffinity') or not hasattr(os, 'sched_setaffinity'):
        yield False
        return

    prev_affinity: Optional[Set[int]] = None
    applied = False
    try:
        prev_affinity = set(os.sched_getaffinity(0))
        applied = apply_thread_affinity(cores, enabled=True)
    except OSError:
        applied = False

    try:
        yield applied
    finally:
        if applied and prev_affinity:
            try:
                os.sched_setaffinity(0, prev_affinity)
            except OSError:
                pass


def _read_linux_online_cpus() -> Optional[Set[int]]:
    """
    Đọc danh sách nhân CPU đang online từ `/sys/devices/system/cpu/online`
    (ví dụ '0-7' -> {0,1,2,3,4,5,6,7}). Trả về None nếu không đọc được.
    """
    sysfs_path = '/sys/devices/system/cpu/online'
    if not os.path.exists(sysfs_path):
        return None
    try:
        raw = open(sysfs_path, 'r', encoding='utf-8').read().strip()
        if not raw:
            return None
        cpus: Set[int] = set()
        for part in raw.split(','):
            part = part.strip()
            if '-' in part:
                start_s, end_s = part.split('-', 1)
                cpus.update(range(int(start_s), int(end_s) + 1))
            else:
                cpus.add(int(part))
        return cpus
    except Exception:
        return None
