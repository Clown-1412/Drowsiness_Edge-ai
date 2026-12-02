"""
Tiện ích tối ưu phần cứng thời gian thực (Edge Runtime Tuning).

Phân tách luồng xử lý lên các cụm nhân big.LITTLE trên RK3588 (Orange Pi 5)
để chống tranh chấp CPU giữa MediaPipe XNNPACK, ONNX Runtime (TCN) và các luồng I/O,
đồng thời giảm tải CPU và nhiệt độ chip.

An toàn đa nền tảng:
  - Trên Windows / macOS (không có os.sched_setaffinity): tự động no-op.
  - Trên Linux không đủ danh sách nhân yêu cầu (VD máy ảo 2-4 nhân): tự động bỏ qua.
"""
from contextlib import contextmanager
import os
from typing import Iterable, Optional, Set


def get_available_cpus() -> Optional[Set[int]]:
    """
    Trả về tập ID nhân CPU khả dụng của luồng hiện tại trên Linux,
    hoặc None nếu hệ điều hành không hỗ trợ sched_getaffinity.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        return set(os.sched_getaffinity(0))
    except OSError:
        return None


def apply_thread_affinity(
    cores: Iterable[int],
    enabled: bool = True,
    role: str = "",
) -> bool:
    """
    Gắn luồng hệ điều hành hiện tại (TID=0) vào tập nhân `cores`.
    Trên Linux, các worker thread con do luồng này sinh ra về sau sẽ tự động
    thừa kế mặt nạ CPU này.

    Returns:
        True nếu gắn nhân thành công, False nếu bỏ qua (no-op an toàn).
    """
    if not enabled or not hasattr(os, "sched_setaffinity"):
        return False

    target_set = {int(c) for c in cores}
    if not target_set:
        return False

    try:
        # Đọc danh sách nhân online toàn hệ thống để không bị kẹt bởi mask hẹp trước đó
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
    (ví dụ trong lúc khởi tạo threadpool của MediaPipe XNNPACK hoặc ONNX Runtime),
    sau đó khôi phục lại đúng affinity ban đầu của luồng gọi.
    """
    if not enabled or not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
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
    sysfs_path = "/sys/devices/system/cpu/online"
    if not os.path.exists(sysfs_path):
        return None
    try:
        raw = open(sysfs_path, "r", encoding="utf-8").read().strip()
        if not raw:
            return None
        cpus: Set[int] = set()
        for part in raw.split(","):
            part = part.strip()
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                cpus.update(range(int(start_s), int(end_s) + 1))
            else:
                cpus.add(int(part))
        return cpus
    except Exception:
        return None
