
from ultralytics import YOLO

# Memuat model YOLO11 Nano
print("Sedang memuat model YOLO11n...")

model = YOLO("yolo11n.pt")

print("Model berhasil dimuat!")
print("Membuka webcam...")

# Deteksi objek menggunakan webcam
model.predict(
    source=0,
    imgsz=320,
    conf=0.4,
    device="cpu",
    show=True,
    verbose=False
)

print("Pengujian YOLO selesai!")
