
import pyttsx3

# Inisialisasi suara
engine = pyttsx3.init()

# Pengaturan kecepatan bicara
engine.setProperty("rate", 150)

# Pengaturan volume
engine.setProperty("volume", 1.0)

# Pesan pengujian
message = (
    "Halo, Smart Vision Assistant aktif. "
    "Terdapat objek di depan dengan "
    "estimasi jarak satu meter."
)

print("Menjalankan pengujian suara...")

engine.say(message)
engine.runAndWait()

print("Pengujian suara selesai!")
