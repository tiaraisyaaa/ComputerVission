
import os
import time
import asyncio
import threading
import queue
from pathlib import Path

# ==================================================
# 1. PENGATURAN DIREKTORI
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

TEMP_DIR = BASE_DIR / "temp"
CACHE_DIR = BASE_DIR / "model_cache"

TEMP_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)

# ==================================================
# 2. IMPORT LIBRARY
# ==================================================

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

# Optimasi CPU
torch.set_num_threads(2)
cv2.setNumThreads(1)

# ==================================================
# 3. PILIH LINGKUNGAN
# ==================================================

print("\n==========================================")
print("       SMART VISION ASSISTANT")
print("==========================================")

print("Pilih lingkungan penggunaan:")
print("1. Indoor (rumah, kelas, kantor)")
print("2. Outdoor (jalan, trotoar, kendaraan)")

mode = input("\nMasukkan pilihan (1/2): ").strip()

MODEL_OPTIONS = {
    "1": {
        "name": "INDOOR",
        "model": (
            "depth-anything/"
            "Depth-Anything-V2-Metric-Indoor-Small-hf"
        )
    },

    "2": {
        "name": "OUTDOOR",
        "model": (
            "depth-anything/"
            "Depth-Anything-V2-Metric-Outdoor-Small-hf"
        )
    }
}

if mode not in MODEL_OPTIONS:
    print("Pilihan tidak valid. Menggunakan Indoor.")
    mode = "1"

selected_mode = MODEL_OPTIONS[mode]

MODEL_ID = selected_mode["model"]

print("\nLingkungan dipilih:", selected_mode["name"])

# ==================================================
# 4. KONFIGURASI SISTEM
# ==================================================

YOLO_PATH = BASE_DIR / "yolo11n.pt"

VOICE_ID = "id-ID-GadisNeural"

# Pengaturan YOLO
IMAGE_SIZE = 320
CONFIDENCE = 0.25

# MDE dijalankan setiap 5 frame
DEPTH_INTERVAL = 5

# Resolusi input MDE
DEPTH_WIDTH = 320
DEPTH_HEIGHT = 240

# Pengaturan peringatan
ALERT_DISTANCE_M = 3.0
VOICE_COOLDOWN = 6.0

# Terjemahan kelas COCO ke Bahasa Indonesia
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
    "chair": "kursi",
    "couch": "sofa",
    "potted plant": "tanaman",
    "bed": "tempat tidur",
    "dining table": "meja",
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

# ==================================================
# 5. VOICE ASSISTANT INDONESIA
# ==================================================

AUDIO_PATH = TEMP_DIR / "voice_realtime.mp3"

speech_queue = queue.Queue(maxsize=1)


async def generate_voice(message):

    communicate = edge_tts.Communicate(
        text=message,
        voice=VOICE_ID
    )

    await communicate.save(str(AUDIO_PATH))


def voice_worker():

    try:
        pygame.mixer.init()

        print("Voice Assistant siap!")

    except Exception as error:

        print("Audio gagal diinisialisasi:", error)
        return

    while True:

        message = speech_queue.get()

        try:

            if message is None:
                break

            asyncio.run(generate_voice(message))

            pygame.mixer.music.load(str(AUDIO_PATH))
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

            pygame.mixer.music.stop()
            pygame.mixer.music.unload()

        except Exception as error:

            print("Voice Assistant error:", error)

        finally:

            speech_queue.task_done()

    pygame.mixer.quit()


# ==================================================
# 6. MEMUAT MODEL YOLO
# ==================================================

print("\nMemuat YOLO11n...")

if not YOLO_PATH.exists():
    raise FileNotFoundError(
        "File yolo11n.pt tidak ditemukan!"
    )

yolo = YOLO(str(YOLO_PATH))

print("YOLO berhasil dimuat!")


# ==================================================
# 7. MEMUAT MODEL MONOCULAR DEPTH
# ==================================================

print("\nMemuat Depth Anything V2...")
print("Model:", selected_mode["name"])

processor = AutoImageProcessor.from_pretrained(
    MODEL_ID
)

depth_model = AutoModelForDepthEstimation.from_pretrained(
    MODEL_ID
)

depth_model.eval()

print("Depth Anything V2 berhasil dimuat!")


# ==================================================
# 8. FUNGSI DEPTH ESTIMATION
# ==================================================

def estimate_depth(frame):

    height, width = frame.shape[:2]

    # Memperkecil gambar
    small_frame = cv2.resize(
        frame,
        (DEPTH_WIDTH, DEPTH_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    rgb = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb)

    inputs = processor(
        images=image,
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

    return depth_map


# ==================================================
# 9. MEMBUKA WEBCAM
# ==================================================

print("\nMembuka webcam...")

cap = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Webcam tidak dapat diakses!"
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Webcam berhasil dibuka!")


# ==================================================
# 10. MENJALANKAN VOICE THREAD
# ==================================================

voice_thread = threading.Thread(
    target=voice_worker,
    daemon=True
)

voice_thread.start()

last_announcement = 0
last_voice_key = None

frame_count = 0
depth_map = None

fps_average = 0.0


# ==================================================
# 11. REAL-TIME DETECTION
# ==================================================

print("\n==========================================")
print("       SMART VISION ASSISTANT AKTIF")
print("==========================================")

print("Mode:", selected_mode["name"])
print("Tekan Q untuk menghentikan program.")

try:

    while True:

        start_time = time.perf_counter()

        # ------------------------------------------
        # A. MEMBACA FRAME WEBCAM
        # ------------------------------------------

        ret, frame = cap.read()

        if not ret:

            print("Gagal membaca kamera!")
            break

        height, width = frame.shape[:2]

        frame_count += 1

        # ------------------------------------------
        # B. YOLO OBJECT DETECTION
        # ------------------------------------------

        results = yolo.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

        result = results[0]

        annotated = result.plot(
            labels=False,
            conf=False
        )

        # ------------------------------------------
        # C. MONOCULAR DEPTH ESTIMATION
        # ------------------------------------------

        # Depth map diperbarui setiap 5 frame.
        # YOLO dan MDE menggunakan frame yang sama
        # pada saat depth map diperbarui.

        depth_updated = (
            depth_map is None
            or frame_count % DEPTH_INTERVAL == 0
        )

        if depth_updated:

            depth_map = estimate_depth(frame)

        # ------------------------------------------
        # D. INTEGRASI YOLO DAN DEPTH MAP
        # ------------------------------------------

        detections = []

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Membatasi koordinat
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width))

            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height))

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width <= 0 or box_height <= 0:
                continue

            # ----------------------------------
            # E. MENGAMBIL DEPTH OBJEK
            # ----------------------------------

            distance = None

            # Hanya menghitung jarak pada frame
            # yang juga diproses oleh MDE.

            if depth_updated:

                ix1 = x1 + int(box_width * 0.20)
                ix2 = x2 - int(box_width * 0.20)

                iy1 = y1 + int(box_height * 0.20)
                iy2 = y2 - int(box_height * 0.20)

                object_depth = depth_map[
                    iy1:iy2,
                    ix1:ix2
                ]

                if object_depth.size == 0:

                    object_depth = depth_map[
                        y1:y2,
                        x1:x2
                    ]

                valid_depth = object_depth[
                    np.isfinite(object_depth) &
                    (object_depth > 0)
                ]

                if valid_depth.size > 0:

                    distance = float(
                        np.median(valid_depth)
                    )

            # ----------------------------------
            # F. INFORMASI KELAS YOLO
            # ----------------------------------

            class_id = int(
                box.cls[0].item()
            )

            confidence = float(
                box.conf[0].item()
            )

            class_name = yolo.names[class_id]

            indo_name = CLASS_TRANSLATION.get(
                class_name,
                class_name
            )

            detections.append({
                "name": indo_name,
                "distance": distance,
                "confidence": confidence
            })

            # ----------------------------------
            # G. LABEL BOUNDING BOX
            # ----------------------------------

            if distance is not None:

                label = (
                    f"{indo_name}: "
                    f"{distance:.2f} m"
                )

            else:

                label = (
                    f"{indo_name}: "
                    f"{confidence:.2f}"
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

        # ------------------------------------------
        # H. MEMILIH OBJEK TERDEKAT
        # ------------------------------------------

        nearest = None

        valid_detections = [
            item for item in detections
            if item["distance"] is not None
        ]

        if valid_detections:

            nearest = min(
                valid_detections,
                key=lambda item: item["distance"]
            )

        # ------------------------------------------
        # I. VOICE ASSISTANT INDONESIA
        # ------------------------------------------

        current_time = time.time()

        # Suara hanya diperbarui ketika MDE
        # menghasilkan depth map terbaru.

        if depth_updated:

            if nearest is not None:

                distance = nearest["distance"]
                name = nearest["name"]

                if distance <= ALERT_DISTANCE_M:

                    distance_bucket = round(distance)

                    voice_key = (
                        name,
                        distance_bucket
                    )

                    if (
                        voice_key != last_voice_key
                        and current_time - last_announcement
                        >= VOICE_COOLDOWN
                        and speech_queue.empty()
                    ):

                        message = (
                            f"Terdapat {name} di depan. "
                            f"Perkiraan kedalaman "
                            f"{distance:.1f} meter."
                        )

                        try:

                            speech_queue.put_nowait(
                                message
                            )

                            last_announcement = current_time
                            last_voice_key = voice_key

                        except queue.Full:
                            pass

                else:

                    last_voice_key = None

            else:

                last_voice_key = None

        # ------------------------------------------
        # J. MENGHITUNG FPS
        # ------------------------------------------

        elapsed = (
            time.perf_counter() - start_time
        )

        current_fps = 1.0 / max(
            elapsed,
            0.001
        )

        if fps_average == 0:

            fps_average = current_fps

        else:

            fps_average = (
                0.8 * fps_average
                + 0.2 * current_fps
            )

        # ------------------------------------------
        # K. INFORMASI PADA LAYAR
        # ------------------------------------------

        cv2.putText(
            annotated,
            f"MODE: {selected_mode['name']}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"FPS: {fps_average:.2f}",
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            f"OBJECTS: {len(detections)}",
            (15, 79),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2
        )

        depth_status = (
            "MDE: UPDATED"
            if depth_updated
            else "MDE: WAITING"
        )

        cv2.putText(
            annotated,
            depth_status,
            (15, 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

        if nearest is not None:

            info = (
                f"Nearest: {nearest['name']} "
                f"{nearest['distance']:.2f} m"
            )

            cv2.putText(
                annotated,
                info,
                (15, 133),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        # ------------------------------------------
        # L. MENAMPILKAN HASIL
        # ------------------------------------------

        cv2.imshow(
            "SMART VISION ASSISTANT - REAL TIME",
            annotated
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:

            break

        # ------------------------------------------
        # M. INFORMASI FPS DI TERMINAL
        # ------------------------------------------

        if frame_count % 10 == 0:

            print(
                f"FPS: {fps_average:.2f} | "
                f"Objek: {len(detections)} | "
                f"MDE: {'Update' if depth_updated else 'Menunggu'}"
            )

finally:

    # ==========================================
    # 12. MENUTUP SEMUA PROSES
    # ==========================================

    print("\nMenghentikan Smart Vision Assistant...")

    cap.release()

    cv2.destroyAllWindows()

    # Mengosongkan antrean suara yang belum diputar
    try:

        while True:

            speech_queue.get_nowait()
            speech_queue.task_done()

    except queue.Empty:
        pass

    # Menghentikan voice thread
    try:

        speech_queue.put_nowait(None)

    except queue.Full:
        pass

    voice_thread.join(timeout=5)

    print("Smart Vision Assistant berhasil dihentikan!")
