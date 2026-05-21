import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    import ultralytics
    from packaging.version import Version
    if Version(ultralytics.__version__) < Version("8.4.0"):
        print(f"[PERINGATAN] ultralytics {ultralytics.__version__} < 8.4.0. "
              "Jalankan: pip install ultralytics --upgrade")
except ImportError:
    print("[ERROR] Jalankan: pip install ultralytics --upgrade")
    sys.exit(1)

from ultralytics import YOLO

# Konstanta warna per kelas (auto-generate dari HSV)
def get_class_colors(num_classes: int) -> list:
    """Generate warna unik untuk setiap kelas."""
    colors = []
    for i in range(num_classes):
        hue   = int(180 * i / max(num_classes, 1))
        color = cv2.cvtColor(
            np.array([[[hue, 220, 220]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
        )[0][0].tolist()
        colors.append(color)
    return colors

# Overlay informasi pada frame
def draw_info_overlay(
    frame: np.ndarray,
    fps: float,
    frame_count: int,
    obj_count: int,
    paused: bool,
    model_names: dict,
    class_counts: dict,
) -> np.ndarray:
    """Gambar HUD (heads-up display) di pojok kiri atas frame."""
    h, w = frame.shape[:2]

    # Background semi-transparan untuk teks
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (280, 30 + 22 * (3 + len(class_counts))),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    font      = cv2.FONT_HERSHEY_SIMPLEX
    y         = 20
    line_h    = 22

    # Info utama
    status = "PAUSE" if paused else "LIVE"
    color_status = (0, 165, 255) if paused else (0, 255, 80)
    cv2.putText(frame, f"YOLO26  [{status}]", (8, y), font, 0.55, color_status, 1)
    y += line_h
    cv2.putText(frame, f"FPS  : {fps:5.1f}", (8, y), font, 0.48, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, f"Frame: {frame_count}", (8, y), font, 0.48, (200, 200, 200), 1)
    y += line_h
    cv2.putText(frame, f"Obj  : {obj_count}", (8, y), font, 0.48, (200, 200, 200), 1)
    y += line_h

    # Hitungan per kelas
    for cid, count in sorted(class_counts.items()):
        name = model_names.get(cid, f"ID-{cid}")
        cv2.putText(frame, f"  {name[:16]:<16}: {count}",
                    (8, y), font, 0.42, (180, 220, 255), 1)
        y += line_h

    # Petunjuk kontrol di pojok kanan bawah
    hints = ["[Q/ESC] Keluar", "[P] Pause"]
    for i, hint in enumerate(reversed(hints)):
        cy = h - 15 - i * 18
        cv2.putText(frame, hint, (w - 155, cy), font, 0.38, (140, 140, 140), 1)

    return frame

# Gambar bounding box + mask dengan warna per kelas
def draw_predictions(
    frame: np.ndarray,
    result,
    model_names: dict,
    colors: list,
    alpha_mask: float = 0.35,
) -> tuple[np.ndarray, dict, int]:
    """
    Gambar bounding box, label, dan segmentation mask di atas frame.

    Return
    ------
    (frame_annotated, class_counts, total_obj)
    """
    class_counts = {}
    total        = 0
    overlay      = frame.copy()

    boxes = result.boxes
    masks = result.masks
    font  = cv2.FONT_HERSHEY_SIMPLEX

    if boxes is None or len(boxes) == 0:
        return frame, {}, 0

    total = len(boxes)

    # Gambar mask dulu (di bawah box)
    if masks is not None:
        for i, mask in enumerate(masks):
            cid   = int(boxes[i].cls.item())
            color = colors[cid % len(colors)]
            # mask.data: Tensor [1, H, W] → numpy binary
            mask_arr = mask.data[0].cpu().numpy().astype(np.uint8)
            # Resize mask ke ukuran frame asli
            mask_resized = cv2.resize(
                mask_arr, (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )
            # Terapkan warna ke area mask
            colored = np.zeros_like(frame)
            colored[mask_resized == 1] = color
            cv2.addWeighted(colored, alpha_mask, overlay, 1 - alpha_mask, 0, overlay)

    # Gambar bounding box + label
    for box in boxes:
        cid  = int(box.cls.item())
        conf = float(box.conf.item())
        name = model_names.get(cid, f"ID-{cid}")
        color = colors[cid % len(colors)]

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Kotak
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Label background
        label     = f"{name} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
        label_y   = max(y1 - 5, th + 5)
        cv2.rectangle(overlay, (x1, label_y - th - 4), (x1 + tw + 4, label_y + 2),
                      color, -1)
        cv2.putText(overlay, label, (x1 + 2, label_y - 1),
                    font, 0.5, (0, 0, 0), 1)

        # Hitung per kelas
        class_counts[cid] = class_counts.get(cid, 0) + 1

    return overlay, class_counts, total

# Loop webcam utama
def run_webcam(
    weights: str,
    cam_index: int,
    output_dir: str,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    end2end: bool,
    alpha_mask: float,
) -> None:
    wpt = Path(weights)
    if not wpt.exists():
        print(f"[ERROR] Weight tidak ditemukan: {wpt.resolve()}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("  YOLO26 — MODE: WEBCAM REAL-TIME")
    print(f"{'='*60}")
    print(f"  Weight  : {wpt.resolve()}")
    print(f"  Kamera  : index {cam_index}")
    print(f"  Conf    : {conf}  |  IoU : {iou}  |  Imgsz : {imgsz}")
    print(f"  End2end : {end2end}  |  Device : {device or 'auto'}")
    print(f"{'='*60}\n")

    # Muat model
    model  = YOLO(str(wpt))
    names  = model.names
    colors = get_class_colors(len(names))
    print(f"  Task    : {model.task}")
    print(f"  Classes : {names}\n")

    # Buka webcam
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka webcam index {cam_index}.")
        print("  Coba ganti --cam dengan index lain (0, 1, 2, ...)")
        sys.exit(1)

    # Resolusi webcam
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"  Resolusi webcam: {frame_w}x{frame_h} @ {cam_fps:.0f} FPS\n")

    # State
    frame_count = 0
    fps         = 0.0
    paused      = False
    t_prev      = time.time()

    cv2.namedWindow("YOLO26 — Webcam  (Q/ESC: Keluar | P: Pause)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("YOLO26 — Webcam  (Q/ESC: Keluar | P: Pause)", 1280, 960)

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Gagal membaca frame dari webcam.")
                break

            frame_count += 1

            # Hitung FPS (rolling average ringan)
            t_now = time.time()
            fps   = 0.9 * fps + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
            t_prev = t_now

            # Inferensi YOLO26
            results = model.predict(
                source   = frame,
                conf     = conf,
                iou      = iou,
                imgsz    = imgsz,
                device   = device or None,
                end2end  = end2end,
                verbose  = False,
                stream   = True,
            )
            for result in results:
                # Gambar prediksi
                annotated, class_counts, obj_count = draw_predictions(
                    frame, result, names, colors, alpha_mask
                )

                # Gambar HUD
                annotated = draw_info_overlay(
                    annotated, fps, frame_count, obj_count, paused, names, class_counts
                )

        # Tampilkan frame
        display = cv2.resize(annotated, (1280, 960))
        cv2.imshow("YOLO26 — Webcam  (Q/ESC: Keluar | P: Pause)", display)

        # Handle keyboard
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):          # Q atau ESC → keluar
            break
        elif key == ord("p"):              # P → pause/resume
            paused = not paused
            print(f"[INFO] {'PAUSED' if paused else 'RESUMED'}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"[SELESAI] Total frame diproses: {frame_count}")

# CLI
def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO26 — Inferensi Webcam Real-time",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python yolo26_webcam.py
  python yolo26_webcam.py --cam 1 --weights best.pt
  python yolo26_webcam.py --conf 0.4 --save
  python yolo26_webcam.py --no-end2end --alpha 0.5
        """,
    )
    p.add_argument("--weights",    default="yolo.pt",          help="Path ke file .pt")
    p.add_argument("--cam",        type=int, default=0,         help="Index webcam (default: 0)")
    p.add_argument("--output",     default="hasil_webcam",      help="Direktori output")
    p.add_argument("--conf",       type=float, default=0.25,    help="Confidence threshold")
    p.add_argument("--iou",        type=float, default=0.45,    help="IoU threshold")
    p.add_argument("--imgsz",      type=int,   default=640,     help="Ukuran inferensi (px)")
    p.add_argument("--device",     default="",                  help="Device: '', 'cpu', '0'")
    p.add_argument("--no-end2end", action="store_true",         help="Aktifkan NMS")
    return p.parse_args()


def main():
    args = parse_args()
    run_webcam(
        weights    = "yolo.pt",
        cam_index  = 2,
        output_dir = "",
        conf       = 0.25,
        iou        = 0.45,
        imgsz      = 640,
        device     = "",
        end2end    = True,
        alpha_mask = 0.35,
    )


if __name__ == "__main__":
    main()