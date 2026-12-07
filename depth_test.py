
import cv2
import torch
import numpy as np

from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# ==================================
# 1. KONFIGURASI MODEL
# ==================================

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# Menghemat penggunaan CPU laptop
torch.set_num_threads(2)

print("Memuat Depth Anything V2 Metric Small...")
print("Mohon tunggu, model sedang dipersiapkan.")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)

model.eval()

print("Model berhasil dimuat!")

# ==================================
# 2. MEMBUKA WEBCAM
# ==================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak dapat diakses!")
    exit()

print("\nWebcam berhasil dibuka!")
print("Tekan SPACE untuk mengambil gambar.")
print("Tekan ESC untuk membatalkan.")

captured_frame = None

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal mengambil gambar!")
        break

    cv2.imshow("Smart Vision - Ambil Gambar", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:
        captured_frame = frame.copy()
        break

    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()

if captured_frame is None:
    print("Pengambilan gambar dibatalkan.")
    exit()

# ==================================
# 3. PREPROCESSING GAMBAR
# ==================================

cv2.imwrite("captured_image.jpg", captured_frame)

rgb_image = cv2.cvtColor(
    captured_frame,
    cv2.COLOR_BGR2RGB
)

image = Image.fromarray(rgb_image)

inputs = processor(
    images=image,
    return_tensors="pt"
)

# ==================================
# 4. DEPTH ESTIMATION
# ==================================

print("\nSedang menghitung estimasi kedalaman...")
print("Proses ini mungkin membutuhkan waktu.")

with torch.inference_mode():
    outputs = model(**inputs)

    predicted_depth = outputs.predicted_depth

    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=(image.height, image.width),
        mode="bicubic",
        align_corners=False
    )

depth_map = prediction.squeeze().cpu().numpy()

# ==================================
# 5. MENAMPILKAN HASIL
# ==================================

print("\nEstimasi kedalaman berhasil!")

print("Ukuran depth map:", depth_map.shape)
print("Kedalaman minimum:", round(float(np.min(depth_map)), 3), "m")
print("Kedalaman maksimum:", round(float(np.max(depth_map)), 3), "m")

# Mengambil nilai kedalaman piksel tengah
center_y = depth_map.shape[0] // 2
center_x = depth_map.shape[1] // 2

center_region = depth_map[
    center_y - 2:center_y + 3,
    center_x - 2:center_x + 3
]

center_depth = float(np.median(center_region))

print(
    "Estimasi kedalaman area tengah:",
    round(center_depth, 3),
    "m"
)

# ==================================
# 6. MENYIMPAN HASIL
# ==================================

np.save("depth_values.npy", depth_map)

# Normalisasi hanya untuk visualisasi
depth_min = np.min(depth_map)
depth_max = np.max(depth_map)

depth_visual = (
    (depth_map - depth_min) /
    (depth_max - depth_min + 1e-8) * 255
).astype(np.uint8)

depth_color = cv2.applyColorMap(
    depth_visual,
    cv2.COLORMAP_INFERNO
)

cv2.imwrite("depth_map_visualization.png", depth_color)

print("\nFile berhasil disimpan:")
print("- captured_image.jpg")
print("- depth_values.npy")
print("- depth_map_visualization.png")

cv2.imshow("Original Image", captured_frame)
cv2.imshow("Depth Map", depth_color)

print("\nTekan tombol apa saja pada jendela gambar untuk selesai.")

cv2.waitKey(0)
cv2.destroyAllWindows()
