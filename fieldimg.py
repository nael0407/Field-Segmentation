import argparse
import sys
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


# ---------------------------------------------------------------------------
# Guard: cegah user salah pakai file ini untuk webcam
# ---------------------------------------------------------------------------
def validate_source(source: str) -> Path:
    if source.strip().isdigit():
        print("[ERROR] Source berupa angka = webcam index.")
        print("        Gunakan script khusus webcam: yolo26_webcam.py")
        sys.exit(1)
    path = Path(source)
    if not path.exists():
        print(f"[ERROR] Source tidak ditemukan: {path.resolve()}")
        sys.exit(1)
    return path


# ---------------------------------------------------------------------------
# Inferensi
# ---------------------------------------------------------------------------
def run(weights, source, output_dir, conf, iou, imgsz, save_txt, device, end2end):
    src  = validate_source(source)
    wpt  = Path(weights)
    if not wpt.exists():
        print(f"[ERROR] Weight tidak ditemukan: {wpt.resolve()}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("  YOLO26 — MODE: GAMBAR / VIDEO / FOLDER")
    print(f"{'='*60}")
    print(f"  Weight  : {wpt.resolve()}")
    print(f"  Source  : {src.resolve()}")
    print(f"  Conf    : {conf}  |  IoU : {iou}  |  Imgsz : {imgsz}")
    print(f"  End2end : {end2end}  |  Device : {device or 'auto'}")
    print(f"{'='*60}\n")

    model = YOLO(str(wpt))
    print(f"  Task    : {model.task}")
    print(f"  Classes : {model.names}\n")

    results = model.predict(
        source   = str(src),
        conf     = conf,
        iou      = iou,
        imgsz    = imgsz,
        show     = False,
        save     = False,
        save_txt = False,
        device   = device or None,
        end2end  = end2end,
        verbose  = False,
        stream   = True,
    )

    cv2.namedWindow("YOLO26 — Hasil", cv2.WINDOW_NORMAL)
    for result in results:
        img = result.plot()   # frame dengan anotasi bounding box + mask
        h, w = img.shape[:2]
        cv2.resizeWindow("YOLO26 — Hasil", min(w, 1280), min(h, 960))
        cv2.imshow("YOLO26 — Hasil", img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
    return results, model.names


# ---------------------------------------------------------------------------
# Parse & tampilkan hasil secara programatik
# ---------------------------------------------------------------------------
def parse_results(results, model_names):
    print("\n" + "="*60)
    print("  DETAIL HASIL PREDIKSI")
    print("="*60)

    for idx, result in enumerate(results):
        print(f"\n[#{idx+1}] {Path(result.path).name}  (ukuran: {result.orig_shape})")

        # Bounding Box
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            print(f"  Objek terdeteksi: {len(boxes)}")
            print(f"  {'No':>4}  {'Kelas':<20} {'Conf':>6}  BBox [x1, y1, x2, y2]")
            print(f"  {'-'*56}")
            for i, box in enumerate(boxes):
                cid  = int(box.cls.item())
                name = model_names.get(cid, f"ID-{cid}")
                conf = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Akses alternatif:
                # box.xywh   → [cx, cy, w, h]
                # box.xywhn  → normalized [cx, cy, w, h]
                print(f"  {i+1:>4}  {name:<20} {conf:>6.1%}  "
                      f"[{x1:6.1f}, {y1:6.1f}, {x2:6.1f}, {y2:6.1f}]")
        else:
            print("  Tidak ada objek terdeteksi.")

        # Segmentation Mask
        masks = result.masks
        if masks is not None:
            print(f"\n  Segmentation Masks: {len(masks)} objek")
            for i, mask in enumerate(masks):
                arr         = mask.data[0].cpu().numpy()   # binary [H, W]
                pixel_count = int(arr.sum())
                contours    = mask.xy[0].astype(np.int32)  # [[x, y], ...]
                h_m, w_m    = arr.shape
                print(f"    Mask #{i+1}: {w_m}x{h_m}, piksel aktif={pixel_count:,}", end="")
                if len(contours) > 0:
                    print(f", x=[{contours[:,0].min()}–{contours[:,0].max()}]"
                          f", y=[{contours[:,1].min()}–{contours[:,1].max()}]", end="")
                print()

    print(f"\n  Total diproses: {len(results)} frame/gambar\n")


# ---------------------------------------------------------------------------
# Tampilkan gambar hasil tersimpan (opsional)
# ---------------------------------------------------------------------------
def display_saved(output_dir, max_show=5):
    run_dir = Path(output_dir) / "run"
    images  = sorted(run_dir.glob("*.jpg")) + sorted(run_dir.glob("*.png"))
    if not images:
        print("[INFO] Tidak ada gambar hasil ditemukan.")
        return
    for img_path in images[:max_show]:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > 1280:
            img = cv2.resize(img, (1280, int(h * 1280 / w)))
        cv2.imshow(f"Hasil — {img_path.name}", img)
        cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO26 — Inferensi Gambar / Video / Folder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  python yolo26_image.py --source foto.jpg
  python yolo26_image.py --source ./images/test/ --weights best.pt
  python yolo26_image.py --source video.mp4 --show --conf 0.4
  python yolo26_image.py --source foto.jpg --no-end2end
        """,
    )
    p.add_argument("--weights",          default="yolo.pt",        help="Path ke file .pt")
    p.add_argument("--source",           required=True,            help="Gambar / folder / video")
    p.add_argument("--conf",             type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou",              type=float, default=0.45, help="IoU threshold")
    p.add_argument("--imgsz",            type=int,   default=640,  help="Ukuran gambar (px)")
    p.add_argument("--device",           default="",               help="Device: '', 'cpu', '0'")
    p.add_argument("--show",             action="store_true",      help="Tampilkan real-time")
    p.add_argument("--no-end2end",       action="store_true",      help="Aktifkan NMS")
    return p.parse_args()


def main():
    results, names = run(
        weights  = "yolo.pt",
        source   = "sample3.mp4",
        output_dir = "",
        conf     = 0.25,
        iou      = 0.45,
        imgsz    = 640,
        save_txt = False,
        device   = "",
        end2end  = True,
    )
    parse_results(results, names)

if __name__ == "__main__":
    main()