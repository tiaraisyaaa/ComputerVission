
import cv2
from ultralytics import YOLO

# Membaca gambar
image = cv2.imread("captured_image.jpg")

if image is None:
    raise FileNotFoundError("Gambar tidak ditemukan!")

height, width = image.shape[:2]

# Memotong area tengah gambar
x1 = int(width * 0.25)
x2 = int(width * 0.85)
y1 = int(height * 0.00)
y2 = int(height * 0.95)

crop = image[y1:y2, x1:x2]

# Simpan gambar hasil cropping
cv2.imwrite("bottle_crop.jpg", crop)

# Memuat model YOLO
model = YOLO("yolo11n.pt")

# Mengambil ID kelas bottle dari model
bottle_id = next(
    (i for i, name in model.names.items()
     if name == "bottle"),
    None
)

if bottle_id is None:
    raise ValueError("Kelas bottle tidak ditemukan!")

# Deteksi khusus kelas bottle
results = model.predict(
    source=crop,
    imgsz=640,
    conf=0.05,
    classes=[bottle_id],
    device="cpu",
    verbose=False
)

result = results[0]

print("\n===== HASIL TES BOTOL =====")

if len(result.boxes) == 0:
    print("Botol belum berhasil dideteksi.")
else:
    for box in result.boxes:
        confidence = float(box.conf[0].item())
        print(
            f"Objek: bottle | "
            f"Confidence: {confidence:.3f}"
        )

# Simpan hasil deteksi
annotated = result.plot()

cv2.imwrite(
    "yolo_crop_result.jpg",
    annotated
)

print("\nGambar crop: bottle_crop.jpg")
print("Hasil deteksi: yolo_crop_result.jpg")
print("Pengujian selesai!")
