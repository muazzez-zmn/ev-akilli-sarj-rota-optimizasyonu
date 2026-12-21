"""YOLOv8s-RDD modelini tarayıcı (ONNX Runtime Web) ve sunucu (ONNX Runtime CPU) için ONNX formatına dışa aktarır.

Issue #46:
  * `dronefreak/rdd2022-yolov8s` (best.pt) ağırlığını Hugging Face'ten alır (veya yerel `.pt` yolunu kullanır).
  * `web/assets/models/yolov8s_rdd.onnx` (FP32/FP16) ve isteğe bağlı dinamik INT8 (`yolov8s_rdd_int8.onnx`) üretir.
  * `onnxruntime` ile çıktı şeklini ve örnek çıkarım gecikmesini (ms) doğrular.

Kullanım:
  python scripts/export_onnx.py --imgsz 416 --quantize-int8
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "web" / "assets" / "models"


def export_yolov8_to_onnx(
    weights: str | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    imgsz: int = 416,
    half: bool = False,
    quantize_int8: bool = False,
) -> Path:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit("ONNX dışa aktarımı için 'ultralytics' kurulu olmalıdır: pip install -r requirements-ai.txt") from exc

    if weights is None:
        from huggingface_hub import hf_hub_download  # type: ignore
        weights = hf_hub_download("dronefreak/rdd2022-yolov8s", "best.pt")

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    exported = Path(model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True, half=half))
    target = out_dir / "yolov8s_rdd.onnx"
    target.write_bytes(exported.read_bytes())
    print(f"[OK] ONNX modeli kaydedildi: {target} ({target.stat().st_size / 1e6:.2f} MB)")

    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore
            int8_path = out_dir / "yolov8s_rdd_int8.onnx"
            quantize_dynamic(str(target), str(int8_path), weight_type=QuantType.QUInt8)
            print(f"[OK] INT8 quantized ONNX kaydedildi: {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)")
            target = int8_path
        except ImportError:
            print("[UYARI] onnxruntime.quantization bulunamadı; INT8 adımı atlandı.")

    # Hızlı onnxruntime doğrulaması
    import onnxruntime as ort  # type: ignore

    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    sess.run(None, {inp_name: dummy})  # warm-up
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        out = sess.run(None, {inp_name: dummy})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
    print(f"[DOĞRULANDI] Çıktı şekli: {out.shape} | Ort. CPU gecikmesi: {np.mean(times):.1f} ms ({1000.0 / np.mean(times):.1f} FPS)")
    return target


def main() -> None:
    p = argparse.ArgumentParser(description="YOLOv8s-RDD ONNX dışa aktarım betiği (Issue #46)")
    p.add_argument("--weights", default=None, help="Yerel .pt ağırlık dosyası (boşsa HF dronefreak/rdd2022-yolov8s)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--imgsz", type=int, default=416, help="Giriş boyutu (416 veya 640)")
    p.add_argument("--half", action="store_true", help="FP16 dışa aktarım")
    p.add_argument("--quantize-int8", action="store_true", help="Dinamik INT8 quantization uygula")
    args = p.parse_args()
    export_yolov8_to_onnx(args.weights, args.out_dir, args.imgsz, args.half, args.quantize_int8)


if __name__ == "__main__":
    main()
