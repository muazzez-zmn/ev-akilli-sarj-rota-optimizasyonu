"""Gerçek RDD2022 doğrulama dashcam karelerinden (Japan/Czech/India) tarayıcıda doğrudan oynatılabilir
gerçek sürüş demo videosu (`web/assets/demo/rdd2022_real_dashcam.webm`) üretir.

Her gerçek dashcam karesi, aracın yola doğru yaklaşmasını taklit eden yumuşak ileri-yakınlaştırma
(forward perspective zoom) ile 24 FPS video akışına dönüştürülür; böylece `ONNXRoadDetector`
(`YOLOv8_Small_RDD`) gerçek yol hasarlarını (D40 Çukur, D20 Timsah Çatlağı, D10/D00) ardışık
karelerde tespit ederek N-of-M takipçiyi, Türkçe sesli uyarıyı ve kitle haritasını canlı tetikler.
"""
from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.road_vision import ONNXRoadDetector  # noqa: E402

CACHE_DIR = Path.home() / ".cache" / "yolenerji_rdd2022_val60"
OUT_DIR = ROOT / "web" / "assets" / "demo"


def build_demo_video(
    out_path: Path = OUT_DIR / "rdd2022_real_dashcam.webm",
    width: int = 640,
    height: int = 380,
    fps: int = 20,
    frames_per_scene: int = 44,
    max_scenes: int = 10,
) -> Path:
    if not CACHE_DIR.exists():
        raise FileNotFoundError(f"RDD2022 önbelleği bulunamadı: {CACHE_DIR}")

    det = ONNXRoadDetector()
    all_imgs = sorted(list(CACHE_DIR.rglob("*.jpg")) + list(CACHE_DIR.rglob("*.png")))
    scored: list[tuple[float, int, list[str], Path]] = []
    clean_imgs: list[Path] = []

    for img_path in all_imgs:
        res = det.inspect_image_bytes(img_path.read_bytes(), annotate=False)
        codes = [d.code for d in res.detections if d.kind == "damage"]
        if not codes:
            clean_imgs.append(img_path)
            continue
        has_d40 = 1 if "D40" in codes else 0
        has_d20 = 1 if "D20" in codes else 0
        score = res.rdi + 0.6 * has_d40 + 0.3 * has_d20
        scored.append((score, has_d40, codes, img_path))

    scored.sort(key=lambda x: x[0], reverse=True)
    # Gerçekçi akış: temiz yol -> ağır çukur (D40) -> çatlaklar (D20/D10) -> temiz yol -> ağır çukur ...
    selected: list[Path] = []
    top_damaged = [x[3] for x in scored[: max_scenes - 2]]
    if clean_imgs:
        selected.append(clean_imgs[0])
    for idx, p in enumerate(top_damaged):
        selected.append(p)
        if idx == 3 and len(clean_imgs) > 1:
            selected.append(clean_imgs[1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"VP80")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        # VP80 desteklenmiyorsa MP4 (avc1/mp4v) yedeği
        out_path = out_path.with_suffix(".mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter açılamadı (VP80/mp4v desteklenmiyor).")

    total_written = 0
    for s_idx, img_path in enumerate(selected):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        # Yumuşak ileri yaklaşma (1.00x -> 1.18x zoom, alt-orta yol bölgesine odaklı)
        for f in range(frames_per_scene):
            t = f / max(1, frames_per_scene - 1)
            zoom = 1.0 + 0.18 * t
            crop_w = int(iw / zoom)
            crop_h = int(ih / zoom)
            x0 = max(0, (iw - crop_w) // 2)
            # Alt yol bölgesine doğru hafif kaydırma
            y0 = max(0, min(ih - crop_h, int((ih - crop_h) * (0.35 + 0.30 * t))))
            crop = bgr[y0: y0 + crop_h, x0: x0 + crop_w]
            frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(frame)
            total_written += 1

    writer.release()
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Gerçek RDD2022 dashcam videosu üretildi: {out_path} ({len(selected)} sahne, {total_written} kare, {size_mb:.2f} MB)")
    for s_idx, p in enumerate(selected, 1):
        res = det.inspect_image_bytes(p.read_bytes(), annotate=False)
        print(f"  Sahne {s_idx:02d}: {p.name} -> RDI={res.rdi:.2f} | {[d.code for d in res.detections]}")
    return out_path


if __name__ == "__main__":
    build_demo_video()
