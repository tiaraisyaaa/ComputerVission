
import os
import asyncio
from pathlib import Path

# ==========================================
# 1. PENGATURAN DIREKTORI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEMP_DIR = BASE_DIR / "temp"
TEMP_DIR.mkdir(exist_ok=True)

MODEL_CACHE = BASE_DIR / "model_cache"
MODEL_CACHE.mkdir(exist_ok=True)

os.environ["HF_HOME"] = str(MODEL_CACHE)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)

# ==========================================
# 2. IMPORT LIBRARY
# ==========================================

import cv2
import torch
import numpy as np
import edge_tts
import pygame

from PIL import Image
from ultralytics import YOLO

from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)

# Pengaturan CPU
torch.set_num_threads(2)

# ==========================================
# 3. KONFIGURASI MODEL
# ==========================================

MODEL_ID = (
    "depth-anything/"
    "Depth-Anything-V2-Metric-Indoor-Small-hf"
)

IMAGE_PATH = BASE_DIR / "captured_image.jpg"
YOLO_PATH = BASE_DIR / "yolo11n.pt"

VOICE_ID = "id-ID-GadisNeural"

# ==========================================
# 4. TERJEMAHAN NAMA OBJEK
# ==========================================

CLASS_TRANSLATION = {
    "person": "orang",
    "bicycle": "sepeda",
    "car": "mobil",
    "motorcycle": "sepeda motor",
    "airplane": "pesawat",
    "bus": "bus",
    "train": "kereta",
    "truck": "truk",
    "boat": "perahu",
    "traffic light": "lampu lalu lintas",
    "fire hydrant": "hidran",
    "stop sign": "rambu berhenti",
    "bench": "bangku",
    "bird": "burung",
    "cat": "kucing",
    "dog": "anjing",
    "horse": "kuda",
    "sheep": "domba",
    "cow": "sapi",
    "elephant": "gajah",
    "bear": "beruang",
    "zebra": "zebra",
    "giraffe": "jerapah",
    "backpack": "tas ransel",
    "umbrella": "payung",
    "handbag": "tas tangan",
    "suitcase": "koper",
    "bottle": "botol",
    "wine glass": "gelas",
    "cup": "cangkir",
    "fork": "garpu",
    "knife": "pisau",
    "spoon": "sendok",
    "bowl": "mangkuk",
    "banana": "pisang",
    "apple": "apel",
    "orange": "jeruk",
    "sandwich": "roti lapis",
    "chair": "kursi",
    "couch": "sofa",
    "potted plant": "tanaman dalam pot",
    "bed": "tempat tidur",
    "dining table": "meja makan",
    "toilet": "toilet",
    "tv": "televisi",
    "laptop": "laptop",
    "mouse": "mouse",
    "keyboard": "keyboard",
    "cell phone": "ponsel",
    "microwave": "microwave",
    "oven": "oven",
    "sink": "wastafel",
    "refrigerator": "lemari es",
    "book": "buku",
    "clock": "jam",
    "vase": "vas bunga",
    "scissors": "gunting",
    "teddy bear": "boneka beruang",
    "toothbrush": "sikat gigi"
}

# ==========================================
# 5. FUNGSI VOICE ASSISTANT INDONESIA
# ==========================================

async def generate_voice(message):

    communicate = edge_tts.Communicate(
        text=message,
        voice=VOICE_ID
    )

    await communicate.save(str(TEMP_DIR / "voice_output.mp3"))


def speak_indonesian(message):

    print("\nMembuat suara bahasa Indonesia...")

    audio_path = TEMP_DIR / "voice_output.mp3"

    try:
        # Menghasilkan audio
        asyncio.run(generate_voice(message))

        # Memutar audio
        pygame.mixer.init()

        pygame.mixer.music.load(str(audio_path))
        pygame.mixer.music.play()

        clock = pygame.time.Clock()

        while pygame.mixer.music.get_busy():
            clock.tick(10)

        print("Suara berhasil diputar!")

    except Exception as error:

        print("Terjadi kesalahan pada Voice Assistant:", error)

    finally:

        pygame.mixer.quit()


# ==========================================
# 6. MEMERIKSA GAMBAR
# ==========================================

print("\n===================================")
print(" SMART VISION ASSISTANT")
print("===================================")

if not IMAGE_PATH.exists():

    raise FileNotFoundError(
        "captured_image.jpg tidak ditemukan. "
        "Jalankan depth_test.py terlebih dahulu."
    )

frame = cv2.imread(str(IMAGE_PATH))

if frame is None:

    raise ValueError("Gambar gagal dibaca!")

height, width = frame.shape[:2]

print("Gambar berhasil dimuat!")
print("Resolusi:", width, "x", height)


# ==========================================
# 7. MEMUAT MODEL YOLO
# ==========================================

print("\nMemuat model YOLO11n...")

yolo = YOLO(str(YOLO_PATH))

print("YOLO berhasil dimuat!")


# ==========================================
# 8. MEMUAT MODEL DEPTH ESTIMATION
# ==========================================

print("\nMemuat Depth Anything V2...")

processor = AutoImageProcessor.from_pretrained(
    MODEL_ID
)

depth_model = AutoModelForDepthEstimation.from_pretrained(
    MODEL_ID
)

depth_model.eval()

print("Depth Anything V2 berhasil dimuat!")


# ==========================================
# 9. DETEKSI OBJEK MENGGUNAKAN YOLO
# ==========================================

print("\nMenjalankan deteksi objek...")

results = yolo.predict(
    source=frame,
    imgsz=640,
    conf=0.25,
    device="cpu",
    verbose=False
)

result = results[0]

print("Deteksi objek selesai!")


# ==========================================
# 10. MONOCULAR DEPTH ESTIMATION
# ==========================================

print("\nMenjalankan Depth Estimation...")

rgb_image = cv2.cvtColor(
    frame,
    cv2.COLOR_BGR2RGB
)

pil_image = Image.fromarray(rgb_image)

inputs = processor(
    images=pil_image,
    return_tensors="pt"
)

with torch.inference_mode():

    outputs = depth_model(**inputs)

    predicted_depth = outputs.predicted_depth

    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=(height, width),
        mode="bicubic",
        align_corners=False
    )

depth_map = prediction.squeeze().cpu().numpy()

print("Depth Estimation berhasil!")


# ==========================================
# 11. INTEGRASI YOLO DAN DEPTH MAP
# ==========================================

annotated = result.plot(
    labels=False,
    conf=False
)

print("\n========== HASIL INTEGRASI ==========")

detection_count = 0

# Menyimpan hasil deteksi
announcements = []

for box in result.boxes:

    # Mengambil koordinat bounding box
    x1, y1, x2, y2 = map(
        int,
        box.xyxy[0].tolist()
    )

    # Membatasi koordinat gambar
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width <= 0 or box_height <= 0:
        continue

    # Mengambil area bagian dalam bounding box
    inner_x1 = x1 + int(box_width * 0.20)
    inner_x2 = x2 - int(box_width * 0.20)

    inner_y1 = y1 + int(box_height * 0.20)
    inner_y2 = y2 - int(box_height * 0.20)

    # Mengambil depth objek
    object_depth = depth_map[
        inner_y1:inner_y2,
        inner_x1:inner_x2
    ]

    if object_depth.size == 0:

        object_depth = depth_map[
            y1:y2,
            x1:x2
        ]

    # Mengambil nilai depth valid
    valid_depth = object_depth[
        np.isfinite(object_depth) &
        (object_depth > 0)
    ]

    if valid_depth.size == 0:
        continue

    # Menghitung median kedalaman
    distance = float(
        np.median(valid_depth)
    )

    # Informasi kelas YOLO
    class_id = int(box.cls[0].item())

    confidence = float(
        box.conf[0].item()
    )

    class_name = yolo.names[class_id]

    # Menerjemahkan nama objek
    indonesian_name = CLASS_TRANSLATION.get(
        class_name,
        class_name
    )

    detection_count += 1

    # Menyimpan objek dan jaraknya
    announcements.append(
        (distance, indonesian_name)
    )

    # Menampilkan hasil pada terminal
    print(
        f"{detection_count}. "
        f"{indonesian_name} | "
        f"Confidence: {confidence:.2f} | "
        f"Estimasi kedalaman: {distance:.3f} m"
    )

    # Label pada bounding box
    label = (
        f"{indonesian_name}: "
        f"{distance:.2f} m | "
        f"Conf: {confidence:.2f}"
    )

    cv2.putText(
        annotated,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )


print("=====================================")

print(
    "Jumlah objek terdeteksi:",
    detection_count
)


# ==========================================
# 12. VOICE ASSISTANT BAHASA INDONESIA
# ==========================================

if announcements:

    # Memilih objek dengan estimasi kedalaman terdekat
    nearest_distance, nearest_name = min(
        announcements,
        key=lambda item: item[0]
    )

    message = (
        f"Di depan terdapat {nearest_name}. "
        f"Perkiraan jarak "
        f"{nearest_distance:.1f} meter."
    )

else:

    message = (
        "Tidak ada objek yang terdeteksi "
        "pada gambar."
    )

print("\nPesan Voice Assistant:")
print(message)

# Memanggil suara bahasa Indonesia
speak_indonesian(message)


# ==========================================
# 13. MENYIMPAN HASIL
# ==========================================

np.save(
    str(BASE_DIR / "integrated_depth.npy"),
    depth_map
)

cv2.imwrite(
    str(BASE_DIR / "integrated_result.jpg"),
    annotated
)

# Normalisasi depth map untuk visualisasi
depth_visual = cv2.normalize(
    depth_map,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

depth_color = cv2.applyColorMap(
    depth_visual,
    cv2.COLORMAP_INFERNO
)

cv2.imwrite(
    str(BASE_DIR / "integrated_depth_map.png"),
    depth_color
)

print("\nHasil integrasi berhasil disimpan!")

print("- integrated_result.jpg")
print("- integrated_depth.npy")
print("- integrated_depth_map.png")


# ==========================================
# 14. MENAMPILKAN HASIL
# ==========================================

cv2.imshow(
    "Smart Vision Assistant - YOLO + MDE",
    annotated
)

cv2.imshow(
    "Monocular Depth Map",
    depth_color
)

print("\nTekan tombol apa saja pada jendela gambar untuk selesai.")

cv2.waitKey(0)

cv2.destroyAllWindows()

print("\nSmart Vision Assistant selesai dijalankan!")

