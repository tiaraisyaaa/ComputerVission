
import asyncio
from pathlib import Path
import edge_tts
import pygame

# Lokasi penyimpanan audio
BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
TEMP_DIR.mkdir(exist_ok=True)

AUDIO_FILE = TEMP_DIR / "suara_indonesia.mp3"

# Pesan yang akan diucapkan
TEXT = (
    "Halo, Smart Vision Assistant aktif. "
    "Terdapat botol di depan dengan "
    "perkiraan jarak satu meter."
)

# Suara bahasa Indonesia perempuan
VOICE = "id-ID-GadisNeural"

async def generate_voice():
    communicate = edge_tts.Communicate(
        TEXT,
        VOICE
    )

    await communicate.save(str(AUDIO_FILE))

# Membuat audio
print("Sedang membuat suara bahasa Indonesia...")

asyncio.run(generate_voice())

print("Audio berhasil dibuat!")

# Memutar audio
pygame.mixer.init()
pygame.mixer.music.load(str(AUDIO_FILE))
pygame.mixer.music.play()

print("Memutar suara Indonesia...")

clock = pygame.time.Clock()

while pygame.mixer.music.get_busy():
    clock.tick(10)

pygame.mixer.quit()

print("Pengujian suara selesai!")
