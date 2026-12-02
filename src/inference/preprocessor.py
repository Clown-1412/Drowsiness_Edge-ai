"""
Edge-optimized Preprocessing chuyên biệt cho RKNN NPU (RK3588).
Chỉ resize và thêm batch dimension -> (1, 224, 224, 3) uint8 (NHWC).
NPU RK3588 thực hiện chuẩn hóa ImageNet trực tiếp bằng phần cứng.
"""
import cv2
import numpy as np

from src.config import IMG_SIZE


def preprocess_crop_uint8(img_rgb: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Resize ảnh vùng crop RGB và thêm chiều batch cho RKNN NPU.
    Output shape: (1, 224, 224, 3) kiểu uint8 (NHWC chuẩn).
    Không tốn bất kỳ phép tính float32 nào trên CPU.
    """
    resized = cv2.resize(img_rgb, (img_size, img_size))
    return resized[np.newaxis]  # (1, 224, 224, 3) uint8
