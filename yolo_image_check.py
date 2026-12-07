
from ultralytics import YOLO
import cv2

# Memuat model YOLO11n
model = YOLO("yolo11n.pt")

# Membaca gambar yang sudah diambil
image = cv2.imread("captured_image.jpg")

if image is None:
    print("Gambar tidak ditemukan!")
    exit()

# Pengujian YOLO saja, tanpa MDE
results = model.predict(
    source=image,
    imgsz=640,
    conf=0.10,
    device="cpu",
    verbose=False
)

result = results[0]

print("\n===== HASIL TES YOLO SAJA =====")

if len(result.boxes) == 0:
    print("Tidak ada objek terdeteksi.")

else:
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        name = model.names[class_id]

        print(
            f"Objek: {name} | "
            f"Confidence: {confidence:.3f}"
        )

# Simpan hasil visualisasi
annotated = result.plot()

cv2.imwrite(
    "yolo_image_check_result.jpg",
    annotated
)

print("\nHasil disimpan: yolo_image_check_result.jpg")
print("===== PENGUJIAN SELESAI =====")
