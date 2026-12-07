
import os
import time
from pathlib import Path
from contextlib import asynccontextmanager

import edge_tts

from pydantic import BaseModel
from fastapi.responses import Response

# ==========================================
# 1. DIREKTORI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEMP_DIR = BASE_DIR / "temp"
CACHE_DIR = BASE_DIR / "model_cache"
STATIC_DIR = BASE_DIR / "static"

TEMP_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)

# ==========================================
# 2. IMPORT LIBRARY
# ==========================================

import cv2
import torch
import numpy as np

from PIL import Image

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ultralytics import YOLO

from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)

torch.set_num_threads(2)
cv2.setNumThreads(1)

# ==========================================
# 3. KONFIGURASI MODEL
# ==========================================

YOLO_PATH = BASE_DIR / "yolo11n.pt"

MODEL_ID = (
    "depth-anything/"
    "Depth-Anything-V2-Metric-Indoor-Small-hf"
)

CLASS_TRANSLATION = {
    "person": "orang",
    "bicycle": "sepeda",
    "car": "mobil",
    "motorcycle": "sepeda motor",
    "bus": "bus",
    "truck": "truk",
    "bottle": "botol",
    "chair": "kursi",
    "couch": "sofa",
    "bed": "tempat tidur",
    "dining table": "meja",
    "backpack": "tas",
    "suitcase": "koper",
    "traffic light": "lampu lalu lintas",
    "stop sign": "rambu berhenti",
    "bench": "bangku",
    "dog": "anjing",
    "cat": "kucing",
    "laptop": "laptop",
    "cell phone": "ponsel",
    "book": "buku",
    "refrigerator": "lemari es"
}

# ==========================================
# 4. MEMUAT MODEL SAAT SERVER DIMULAI
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nMemuat YOLO11n...")

    app.state.yolo = YOLO(str(YOLO_PATH))

    print("YOLO berhasil dimuat!")

    print("\nMemuat Depth Anything V2...")

    app.state.processor = (
        AutoImageProcessor.from_pretrained(
            MODEL_ID,
            cache_dir=str(CACHE_DIR)
        )
    )

    app.state.depth_model = (
        AutoModelForDepthEstimation.from_pretrained(
            MODEL_ID,
            cache_dir=str(CACHE_DIR)
        )
    )

    app.state.depth_model.eval()

    print("Depth Anything V2 berhasil dimuat!")
    print("Backend AI siap digunakan!")

    yield

    print("\nServer Smart Vision Assistant dihentikan.")


# ==========================================
# 5. MEMBUAT FASTAPI
# ==========================================

app = FastAPI(
    title="Smart Vision Assistant",
    description="AI Obstacle Detection and Depth Estimation",
    version="1.0.0",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

# ==========================================
# 6. HALAMAN WEBSITE
# ==========================================

@app.get("/")
async def home():

    return FileResponse(
        STATIC_DIR / "index.html"
    )


# ==========================================
# 7. HEALTH CHECK
# ==========================================

@app.get("/health")
async def health_check():

    return {
        "status": "success",
        "application": "Smart Vision Assistant",
        "message": "Backend aktif!"
    }


# ==========================================
# 8. API DETEKSI OBJEK DAN KEDALAMAN
# ==========================================

@app.post("/api/detect")
def detect_objects(file: UploadFile = File(...)):

    start_time = time.perf_counter()

    # Memastikan file gambar
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File harus berupa gambar."
        )

    # Membaca gambar
    image_bytes = file.file.read()

    if len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Ukuran gambar maksimal 5 MB."
        )

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak dapat dibaca."
        )

    height, width = frame.shape[:2]

    # ======================================
    # A. YOLO DETECTION
    # ======================================

    yolo = app.state.yolo

    results = yolo.predict(
        source=frame,
        imgsz=320,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # ======================================
    # B. DEPTH ESTIMATION
    # ======================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb)

    processor = app.state.processor
    depth_model = app.state.depth_model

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

    # ======================================
    # C. INTEGRASI YOLO + DEPTH MAP
    # ======================================

    detections = []

    for box in result.boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))

        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 0 or box_height <= 0:
            continue

        # Mengambil bagian dalam bounding box
        ix1 = x1 + int(box_width * 0.20)
        ix2 = x2 - int(box_width * 0.20)

        iy1 = y1 + int(box_height * 0.20)
        iy2 = y2 - int(box_height * 0.20)

        object_depth = depth_map[
            iy1:iy2,
            ix1:ix2
        ]

        if object_depth.size == 0:
            continue

        valid_depth = object_depth[
            np.isfinite(object_depth) &
            (object_depth > 0)
        ]

        if valid_depth.size == 0:
            continue

        distance = float(
            np.median(valid_depth)
        )

        class_id = int(box.cls[0].item())

        confidence = float(box.conf[0].item())

        class_name = yolo.names[class_id]

        indo_name = CLASS_TRANSLATION.get(
            class_name,
            class_name
        )

        detections.append({

            "name": indo_name,

            "class_name": class_name,

            "confidence": round(confidence, 3),

            "distance": round(distance, 3),

            "bbox": [
                x1,
                y1,
                x2,
                y2
            ]

        })

    # ======================================
    # D. HASIL API
    # ======================================

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    print(
        f"Objek: {len(detections)} | "
        f"Waktu: {processing_time:.0f} ms"
    )

    return {

        "status": "success",

        "environment_model": "indoor",

        "image_width": width,

        "image_height": height,

        "object_count": len(detections),

        "processing_time_ms": round(
            processing_time,
            2
        ),

        "detections": detections

    }


# ==========================================
# VOICE ASSISTANT BAHASA INDONESIA
# ==========================================

class SpeechRequest(BaseModel):
    text: str


@app.post("/api/speak")
async def speak_indonesian(request: SpeechRequest):

    message = request.text.strip()

    if not message or len(message) > 250:
        raise HTTPException(
            status_code=400,
            detail="Teks kosong atau terlalu panjang."
        )

    # Menggunakan suara Indonesia Gadis Neural
    communicate = edge_tts.Communicate(
        text=message,
        voice="id-ID-GadisNeural"
    )

    # Menghasilkan audio
    audio_chunks = []

    async for chunk in communicate.stream():

        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])

    if not audio_chunks:
        raise HTTPException(
            status_code=502,
            detail="Gagal menghasilkan suara."
        )

    # Mengirim audio MP3 ke browser HP
    audio_data = b"".join(audio_chunks)

    return Response(
        content=audio_data,
        media_type="audio/mpeg"
    )

