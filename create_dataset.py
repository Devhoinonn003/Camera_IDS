import cv2
import numpy as np
import os
import random
import shutil
from pathlib import Path
from tqdm import tqdm

# --- CẤU HÌNH ---
# 1. Đường dẫn chứa ảnh gốc (ảnh sạch) của bạn
SOURCE_DIR = r"D:\project 1\data\video\UCF_Normal_Videos" 

# 2. Đường dẫn thư mục đầu ra (sẽ chứa train/val)
OUTPUT_DIR = r"D:\project 1\data\video\Generated_Attacks"

# 3. Tỷ lệ chia tập Train (0.8 = 80% Train, 20% Val)
TRAIN_RATIO = 0.8

# Các nhãn (Classes) sẽ tạo
CLASSES = ['normal', 'noise', 'blur', 'shake']

# --- PHẦN 1: CÁC HÀM TẠO HIỆU ỨNG ---

def apply_noise(image):
    """Tạo hiệu ứng Nhiễu hạt (Noise)"""
    row, col, ch = image.shape
    mean = 0
    # Sigma càng cao nhiễu càng nặng (30-80 là mức rõ rệt)
    sigma = random.uniform(30, 80)
    gauss = np.random.normal(mean, sigma, (row, col, ch))
    noisy = image + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def apply_blur(image):
    """Tạo hiệu ứng Mờ mất nét (Defocus Blur)"""
    # Kernel size phải là số lẻ: 15, 25, 35...
    k_size = random.choice([15, 25, 35])
    return cv2.GaussianBlur(image, (k_size, k_size), 0)

def apply_motion_blur(image):
    """
    Tạo hiệu ứng Rung lắc (Motion Blur).
    Mô phỏng việc camera di chuyển nhanh khi chụp.
    """
    # Kích thước kernel quyết định độ mạnh của cú rung
    size = random.randint(15, 30)
    
    # Tạo kernel Motion Blur
    kernel_motion_blur = np.zeros((size, size))
    
    # Chọn ngẫu nhiên hướng rung: Ngang, Dọc, hoặc Chéo
    direction = random.choice(['horizontal', 'vertical', 'diagonal'])
    
    if direction == 'horizontal':
        kernel_motion_blur[int((size-1)/2), :] = np.ones(size)
    elif direction == 'vertical':
        kernel_motion_blur[:, int((size-1)/2)] = np.ones(size)
    else: # Chéo
        np.fill_diagonal(kernel_motion_blur, 1)
        
    kernel_motion_blur = kernel_motion_blur / size

    # Áp dụng kernel lên ảnh
    return cv2.filter2D(image, -1, kernel_motion_blur)

# --- PHẦN 2: XỬ LÝ VÀ CHIA FILE ---

def create_folder_structure():
    """Tạo cây thư mục chuẩn cho YOLO Classification"""
    if os.path.exists(OUTPUT_DIR):
        print(f"Cảnh báo: Thư mục '{OUTPUT_DIR}' đã tồn tại. Đang xóa để tạo lại...")
        shutil.rmtree(OUTPUT_DIR)
    
    for split in ['train', 'val']:
        for cls in CLASSES:
            # Tạo đường dẫn: dataset/train/noise, dataset/val/blur ...
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

def process_batch():
    # Lấy danh sách ảnh gốc
    # Hỗ trợ jpg, png, jpeg. Thêm đuôi khác nếu cần.
    valid_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in valid_extensions:
        image_files.extend(list(Path(SOURCE_DIR).rglob(ext)))
    
    if not image_files:
        print("Lỗi: Không tìm thấy ảnh nào trong thư mục nguồn!")
        return

    print(f"Tìm thấy {len(image_files)} ảnh gốc. Đang xử lý...")
    
    # Xáo trộn danh sách để chia ngẫu nhiên
    random.shuffle(image_files)
    
    # Tính điểm cắt chia train/val
    split_point = int(len(image_files) * TRAIN_RATIO)
    train_files = image_files[:split_point]
    val_files = image_files[split_point:]
    
    datasets = [('train', train_files), ('val', val_files)]

    for split_name, files in datasets:
        print(f"\nĐang tạo tập {split_name.upper()} ({len(files)} ảnh gốc)...")
        
        for img_path in tqdm(files):
            try:
                # Đọc ảnh (xử lý đường dẫn Unicode nếu có)
                img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None: continue
                
                fname = img_path.stem # Tên file không đuôi
                
                # 1. Lưu ảnh GỐC vào folder 'normal'
                save_path = os.path.join(OUTPUT_DIR, split_name, 'normal', f"{fname}.jpg")
                cv2.imwrite(save_path, img)
                
                # 2. Tạo & Lưu ảnh NHIỄU vào folder 'noise'
                img_noise = apply_noise(img)
                save_path = os.path.join(OUTPUT_DIR, split_name, 'noise', f"{fname}_n.jpg")
                cv2.imwrite(save_path, img_noise)
                
                # 3. Tạo & Lưu ảnh MỜ vào folder 'blur'
                img_blur = apply_blur(img)
                save_path = os.path.join(OUTPUT_DIR, split_name, 'blur', f"{fname}_b.jpg")
                cv2.imwrite(save_path, img_blur)
                
                # 4. Tạo & Lưu ảnh RUNG vào folder 'shake'
                img_shake = apply_motion_blur(img)
                save_path = os.path.join(OUTPUT_DIR, split_name, 'shake', f"{fname}_s.jpg")
                cv2.imwrite(save_path, img_shake)
                
            except Exception as e:
                print(f"Lỗi file {img_path}: {e}")

if __name__ == "__main__":
    create_folder_structure()
    process_batch()
    print(f"\nHoàn tất! Dữ liệu đã sẵn sàng tại thư mục: {OUTPUT_DIR}")
    print(f"Cấu trúc: {OUTPUT_DIR}/train/ và {OUTPUT_DIR}/val/")