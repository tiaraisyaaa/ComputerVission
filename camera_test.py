
import cv2

# Membuka webcam laptop
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak dapat diakses!")
    exit()

print("Webcam berhasil dibuka!")
print("Tekan tombol Q untuk keluar.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal mengambil gambar!")
        break

    cv2.imshow("Smart Vision Assistant - Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
 