# Hand-Tracking
Hand Tracking
import argparse
import math
import os
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_YOLU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


BAGLANTILAR = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # basparmak
    (0, 5), (5, 6), (6, 7), (7, 8),          # isaret
    (5, 9), (9, 10), (10, 11), (11, 12),     # orta
    (9, 13), (13, 14), (14, 15), (15, 16),   # yuzuk
    (13, 17), (17, 18), (18, 19), (19, 20),  # serce
    (0, 17),
]

PARMAK_ADLARI = ["Bas", "Isaret", "Orta", "Yuzuk", "Serce"]
PARMAK_UCLARI = [4, 8, 12, 16, 20]
PARMAK_RENKLERI = [  # BGR
    (0, 165, 255), (0, 255, 0), (255, 255, 0), (255, 0, 255), (0, 255, 255)
]


def model_indir():
    """Model dosyasi yoksa bir kez indirir."""
    if not os.path.exists(MODEL_YOLU):
        print("El modeli indiriliyor (yaklasik 8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_YOLU)
        print("Model indirildi:", MODEL_YOLU)


def mesafe(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])



ACMA_ESIGI = 1.18
KAPAMA_ESIGI = 1.02


def parmak_oranlari(noktalar):

    bilek, serce_kok = noktalar[0], noktalar[17]
    oranlar = [mesafe(noktalar[4], serce_kok) / max(mesafe(noktalar[3], serce_kok), 1e-6)]
    for uc, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        oranlar.append(mesafe(noktalar[uc], bilek) / max(mesafe(noktalar[pip], bilek), 1e-6))
    return oranlar


def acik_parmaklar(noktalar, onceki=None):

    oranlar = parmak_oranlari(noktalar)
    if onceki is None:
        esik = (ACMA_ESIGI + KAPAMA_ESIGI) / 2
        return [o > esik for o in oranlar]
    return [o > KAPAMA_ESIGI if acikti else o > ACMA_ESIGI
            for o, acikti in zip(oranlar, onceki)]


def el_durumu(acik_sayisi):
    if acik_sayisi >= 4:
        return "ACIK", (0, 220, 0)
    if acik_sayisi <= 1:
        return "KAPALI (Yumruk)", (0, 0, 255)
    return "YARI ACIK", (0, 200, 255)


class DurumYumusatici:
 

    def __init__(self, n=8, oran=0.7):
        self.gecmis = deque(maxlen=n)
        self.oran = oran
        self.mevcut = None

    def guncelle(self, deger):
        self.gecmis.append(deger)
        if self.mevcut is None:
            self.mevcut = deger
        aday = max(set(self.gecmis), key=self.gecmis.count)
        if aday != self.mevcut and self.gecmis.count(aday) >= self.oran * self.gecmis.maxlen:
            self.mevcut = aday
        return self.mevcut

    def sifirla(self):
        self.gecmis.clear()
        self.mevcut = None


def main():
    ap = argparse.ArgumentParser(description="Kamera ile el ve parmak takibi")
    ap.add_argument("--kamera", type=int, default=0, help="Kamera numarasi")
    ap.add_argument("--el-sayisi", type=int, default=2, help="En fazla el sayisi")
    args = ap.parse_args()

    model_indir()

    secenekler = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_YOLU),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=args.el_sayisi,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    algilayici = vision.HandLandmarker.create_from_options(secenekler)

    kamera = cv2.VideoCapture(args.kamera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not kamera.isOpened():
        kamera = cv2.VideoCapture(args.kamera)
    if not kamera.isOpened():
        print("Kamera acilamadi! --kamera ile baska bir numara deneyin.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    iz_acik = True
    izler = {"Sol": deque(maxlen=64), "Sag": deque(maxlen=64)}
    yumusaticilar = {"Sol": DurumYumusatici(), "Sag": DurumYumusatici()}
    onceki_durum = {}
    onceki_parmaklar = {}  # el -> son parmak durumlari (histerezis icin)
    baslangic = time.time()
    son_zaman_ms = -1
    fps, onceki_t = 0.0, time.time()

    print("Calisiyor... Cikmak icin 'q' veya ESC.")
    while True:
        ok, kare = kamera.read()
        if not ok:
            print("Kameradan goruntu alinamadi.")
            break

        kare = cv2.flip(kare, 1)  # ayna goruntusu (selfie gorunumu)
        h, w = kare.shape[:2]
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        mp_kare = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        zaman_ms = int((time.time() - baslangic) * 1000)
        if zaman_ms <= son_zaman_ms:
            zaman_ms = son_zaman_ms + 1
        son_zaman_ms = zaman_ms
        sonuc = algilayici.detect_for_video(mp_kare, zaman_ms)

        gorulen_eller = set()
        for i, el_noktalari in enumerate(sonuc.hand_landmarks):
            taraf_en = sonuc.handedness[i][0].category_name  # "Left" / "Right"
            taraf = "Sol" if taraf_en == "Left" else "Sag"
            gorulen_eller.add(taraf)

            noktalar = [(int(n.x * w), int(n.y * h)) for n in el_noktalari]

            # Iskelet
            for a, b in BAGLANTILAR:
                cv2.line(kare, noktalar[a], noktalar[b], (230, 230, 230), 2)
            for j, p in enumerate(noktalar):
                cv2.circle(kare, p, 4, (60, 60, 60), -1)

           
            durum = acik_parmaklar(noktalar, onceki_parmaklar.get(taraf))
            onceki_parmaklar[taraf] = durum
            for k, uc in enumerate(PARMAK_UCLARI):
                renk = PARMAK_RENKLERI[k] if durum[k] else (90, 90, 90)
                cv2.circle(kare, noktalar[uc], 10 if durum[k] else 6, renk, -1)

            acik_sayisi = sum(durum)
            etiket, renk = el_durumu(acik_sayisi)
            etiket = yumusaticilar[taraf].guncelle(etiket)
            _, renk = {"ACIK": el_durumu(5), "YARI ACIK": el_durumu(2),
                       "KAPALI (Yumruk)": el_durumu(0)}[etiket]

           
            if onceki_durum.get(taraf) != etiket:
                if taraf in onceki_durum:
                    print(f"{taraf} el: {onceki_durum[taraf]} -> {etiket}")
                onceki_durum[taraf] = etiket

            # Kutu ve etiket
            xs = [p[0] for p in noktalar]
            ys = [p[1] for p in noktalar]
            x1, y1 = max(min(xs) - 20, 0), max(min(ys) - 20, 0)
            x2, y2 = min(max(xs) + 20, w), min(max(ys) + 20, h)
            cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
            yazi = f"{taraf} el: {etiket} | Parmak: {acik_sayisi}"
            (tw, th), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(kare, (x1, max(y1 - th - 14, 0)), (x1 + tw + 10, y1), renk, -1)
            cv2.putText(kare, yazi, (x1 + 5, max(y1 - 8, th)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

            # Acik parmak isimleri
            acik_isimler = ", ".join(a for a, d in zip(PARMAK_ADLARI, durum) if d) or "-"
            cv2.putText(kare, acik_isimler, (x1, min(y2 + 22, h - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2)

            # Isaret parmagi izi
            izler[taraf].append(noktalar[8])


        for taraf in izler:
            if taraf not in gorulen_eller:
                izler[taraf].clear()
                yumusaticilar[taraf].sifirla()
                onceki_parmaklar.pop(taraf, None)

        if iz_acik:
            for taraf, iz in izler.items():
                renk = (0, 255, 0) if taraf == "Sag" else (255, 128, 0)
                for k in range(1, len(iz)):
                    kalinlik = int(1 + 5 * k / len(iz))
                    cv2.line(kare, iz[k - 1], iz[k], renk, kalinlik)

        
        simdi = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(simdi - onceki_t, 1e-6))
        onceki_t = simdi
        cv2.putText(kare, f"FPS: {fps:.0f}  El: {len(sonuc.hand_landmarks)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(kare, "q: cikis  t: iz ac/kapa  c: izi temizle", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("El ve Parmak Takibi", kare)
        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), 27):
            break
        if tus == ord("t"):
            iz_acik = not iz_acik
        if tus == ord("c"):
            for iz in izler.values():
                iz.clear()

    kamera.release()
    algilayici.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
