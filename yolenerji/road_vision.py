"""Dashcam görüntülerinden YOLOv8 ile yol hasarı (RDD2022) ve trafik işareti tespiti (v4 #25).

Açık kaynak model desteği:
  * Yol hasarı (RDD2022): `dronefreak/rdd2022-yolov8m` (Ultralytics YOLOv8 + Hugging Face)
    - D00: Boyuna çatlak (ağırlık 0,35)
    - D10: Enine çatlak  (ağırlık 0,45)
    - D20: Timsah çatlağı (ağırlık 0,70)
    - D40: Çukur / derin bozulma (ağırlık 1,00)
  * Trafik işaretleri (TTVS / YOLOv8): `nezahatkorkmaz/traffic-sign-detection`
    - Hız sınırı (50 / 70 / 80 / 90 / 110 / 120 km/s) ve yol uyarı levhaları.

Çift arka uç mimarisi:
  1. `YOLORoadDetector` (`ultralytics` + `huggingface_hub` kuruluysa): gerçek YOLOv8 çıkarımı.
  2. `HeuristicRoadDetector`: `ultralytics`/GPU olmayan ortamlar, canlı demo ve CI testleri için
     görüntü dokusu/kontrast analizi (veya hazır koridor test sahneleri) üzerinden aynı veri
     sözleşmesiyle tespit kutuları, RDI ve işaretli (annotated) PNG üretir.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import math
import re
from typing import Any

import numpy as np

# RDD2022 standart yol hasarı sınıfları ve şiddet ağırlıkları
DAMAGE_CLASSES: dict[str, dict[str, Any]] = {
    "D00": {"label_tr": "Boyuna Çatlak", "severity": 0.35, "color": "#f59e0b"},
    "D10": {"label_tr": "Enine Çatlak", "severity": 0.45, "color": "#f97316"},
    "D20": {"label_tr": "Timsah Çatlağı", "severity": 0.70, "color": "#ea580c"},
    "D40": {"label_tr": "Çukur (Pothole)", "severity": 1.00, "color": "#dc2626"},
}

TRAFFIC_SIGN_LABELS_TR: dict[str, str] = {
    "speed_50": "Azami Hız 50 km/s",
    "speed_70": "Azami Hız 70 km/s",
    "speed_80": "Azami Hız 80 km/s",
    "speed_90": "Azami Hız 90 km/s",
    "speed_110": "Azami Hız 110 km/s",
    "speed_120": "Azami Hız 120 km/s",
    "bumpy_road": "Bozuk Yol Uyarısı",
    "road_work": "Yol Çalışması",
    "slippery": "Kaygan Yol",
    "sharp_turn": "Keskin Viraj",
}

SPEED_SIGN_RE = re.compile(r"(?:speed[_\-\s]*|hiz[_\-\s]*|limit[_\-\s]*)(\d{2,3})", re.IGNORECASE)

# Hızlı canlı demo ve deterministik testler için 3 gerçekçi Türkiye koridor sahnesi
SAMPLE_SCENES: dict[str, dict[str, Any]] = {
    "clean_highway": {
        "id": "clean_highway",
        "title": "TEM Otoyolu — Bakımlı Asfalt (120 km/s)",
        "corridor": "istanbul-ankara",
        "description": "Düzgün asfalt yüzeyi, hasar yok, otoyol hız sınırı levhası.",
        "sky": (175, 208, 232),
        "road": (76, 82, 88),
        "detections": [
            {"kind": "sign", "code": "speed_120", "label_tr": "Azami Hız 120 km/s", "confidence": 0.94, "bbox": [0.76, 0.24, 0.87, 0.41]},
        ],
    },
    "bolu_cracks": {
        "id": "bolu_cracks",
        "title": "Bolu Dağı Geçidi — Çatlaklar & 80 km/s Levhası",
        "corridor": "istanbul-ankara",
        "description": "Kış sonrası enine ve timsah çatlakları + geçit hız sınırı levhası.",
        "sky": (152, 174, 186),
        "road": (68, 72, 76),
        "detections": [
            {"kind": "damage", "code": "D10", "label_tr": "Enine Çatlak", "confidence": 0.87, "bbox": [0.22, 0.66, 0.56, 0.74]},
            {"kind": "damage", "code": "D20", "label_tr": "Timsah Çatlağı", "confidence": 0.83, "bbox": [0.48, 0.74, 0.78, 0.90]},
            {"kind": "sign", "code": "speed_80", "label_tr": "Azami Hız 80 km/s", "confidence": 0.92, "bbox": [0.78, 0.23, 0.89, 0.40]},
            {"kind": "sign", "code": "slippery", "label_tr": "Kaygan Yol", "confidence": 0.81, "bbox": [0.10, 0.26, 0.21, 0.42]},
        ],
    },
    "toros_potholes": {
        "id": "toros_potholes",
        "title": "Toroslar / Çubukbeli — Ağır Çukurlu Kesim (70 km/s)",
        "corridor": "ankara-antalya",
        "description": "Birden fazla derin çukur (D40), timsah çatlağı (D20) ve yol çalışması levhası.",
        "sky": (188, 200, 212),
        "road": (62, 65, 68),
        "detections": [
            {"kind": "damage", "code": "D40", "label_tr": "Çukur (Pothole)", "confidence": 0.93, "bbox": [0.26, 0.72, 0.46, 0.87]},
            {"kind": "damage", "code": "D40", "label_tr": "Çukur (Pothole)", "confidence": 0.89, "bbox": [0.55, 0.65, 0.72, 0.78]},
            {"kind": "damage", "code": "D20", "label_tr": "Timsah Çatlağı", "confidence": 0.84, "bbox": [0.14, 0.81, 0.42, 0.95]},
            {"kind": "damage", "code": "D00", "label_tr": "Boyuna Çatlak", "confidence": 0.78, "bbox": [0.68, 0.76, 0.79, 0.94]},
            {"kind": "sign", "code": "speed_70", "label_tr": "Azami Hız 70 km/s", "confidence": 0.91, "bbox": [0.79, 0.22, 0.90, 0.39]},
            {"kind": "sign", "code": "road_work", "label_tr": "Yol Çalışması", "confidence": 0.86, "bbox": [0.09, 0.25, 0.21, 0.43]},
        ],
    },
}


@dataclass(frozen=True)
class Detection:
    kind: str          # "damage" | "sign"
    code: str          # D00/D10/D20/D40 veya speed_80/road_work vb.
    label_tr: str
    confidence: float
    bbox: tuple[float, float, float, float]  # normalize [x1, y1, x2, y2] ∈ [0, 1]

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "code": self.code,
            "label_tr": self.label_tr,
            "confidence": round(float(self.confidence), 3),
            "bbox": [round(float(x), 4) for x in self.bbox],
        }


@dataclass(frozen=True)
class RoadInspection:
    detections: tuple[Detection, ...]
    rdi: float                              # Yol Hasar İndeksi ∈ [0.0, 1.0]
    risk_level: str                         # "düşük" | "orta" | "yüksek"
    detected_speed_limit_kmh: float | None
    warnings: tuple[str, ...]
    backend: str
    annotated_png_b64: str | None = None
    scene_title: str | None = None

    def to_dict(self) -> dict:
        damage_counts: dict[str, int] = {}
        for d in self.detections:
            if d.kind == "damage":
                damage_counts[d.code] = damage_counts.get(d.code, 0) + 1
        return {
            "rdi": round(self.rdi, 3),
            "rdi_pct": int(round(self.rdi * 100)),
            "risk_level": self.risk_level,
            "detected_speed_limit_kmh": self.detected_speed_limit_kmh,
            "warnings": list(self.warnings),
            "damage_counts": damage_counts,
            "damage_total": sum(damage_counts.values()),
            "sign_total": sum(1 for d in self.detections if d.kind == "sign"),
            "detections": [d.to_dict() for d in self.detections],
            "backend": self.backend,
            "scene_title": self.scene_title,
            "annotated_image": f"data:image/png;base64,{self.annotated_png_b64}" if self.annotated_png_b64 else None,
        }


def compute_rdi(detections: list[Detection] | tuple[Detection, ...]) -> float:
    """Tespit edilen yol hasarlarından [0, 1] aralığında şiddet ağırlıklı Yol Hasar İndeksi (RDI).

    Her hasarın katkısı = sınıf şiddeti × güven × alan çarpanı. Doyum fonksiyonu `1 - exp(-s / 1.8)`
    sayesinde tek bir küçük çatlak düşük RDI (~0,15), çoklu derin çukurlar yüksek RDI (~0,75–0,95) üretir.
    """
    score = 0.0
    for det in detections:
        if det.kind != "damage":
            continue
        meta = DAMAGE_CLASSES.get(det.code, {"severity": 0.4})
        x1, y1, x2, y2 = det.bbox
        area = max(0.005, abs(x2 - x1) * abs(y2 - y1))
        area_factor = min(1.5, 0.7 + 4.5 * area)
        score += float(meta["severity"]) * float(det.confidence) * area_factor
    if score <= 0.0:
        return 0.0
    return float(min(1.0, 1.0 - math.exp(-score / 1.6)))


def risk_level_from_rdi(rdi: float) -> str:
    if rdi < 0.22:
        return "düşük"
    if rdi < 0.52:
        return "orta"
    return "yüksek"


def extract_speed_limit(detections: list[Detection] | tuple[Detection, ...]) -> float | None:
    """Tespit edilen trafik işaretlerinden en düşük (en kısıtlayıcı) hız sınırını çıkarır."""
    limits = []
    for det in detections:
        if det.kind != "sign":
            continue
        m = SPEED_SIGN_RE.search(det.code) or SPEED_SIGN_RE.search(det.label_tr)
        if m:
            val = float(m.group(1))
            if 20.0 <= val <= 140.0:
                limits.append(val)
    return min(limits) if limits else None


def extract_warnings(detections: list[Detection] | tuple[Detection, ...], rdi: float) -> tuple[str, ...]:
    msgs = []
    for det in detections:
        if det.kind == "sign" and det.code in ("bumpy_road", "road_work", "slippery", "sharp_turn"):
            msgs.append(det.label_tr)
    if rdi >= 0.52:
        msgs.append("Yüksek yol hasarı: yuvarlanma direnci artar, hız düşürülmeli")
    elif rdi >= 0.22:
        msgs.append("Orta düzey asfalt bozulması tespit edildi")
    return tuple(dict.fromkeys(msgs))


def _render_scene_image(scene_cfg: dict[str, Any], width: int = 640, height: int = 380):
    """Demo sahnesi için temiz sentetik dashcam yol perspektif görüntüsü üretir (Pillow varsa)."""
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except ImportError:
        return None
    img = Image.new("RGB", (width, height), scene_cfg["sky"])
    draw = ImageDraw.Draw(img)
    horizon = int(height * 0.44)
    # Zemin / kenar şerit
    draw.rectangle([0, horizon, width, height], fill=(116, 136, 102))
    # Perspektif asfalt yol
    road_poly = [
        (int(width * 0.41), horizon),
        (int(width * 0.59), horizon),
        (int(width * 0.96), height),
        (int(width * 0.04), height),
    ]
    draw.polygon(road_poly, fill=scene_cfg["road"])
    # Yol şerit çizgileri
    draw.line([(int(width * 0.42), horizon), (int(width * 0.08), height)], fill=(235, 238, 240), width=3)
    draw.line([(int(width * 0.58), horizon), (int(width * 0.92), height)], fill=(235, 238, 240), width=3)
    for step in range(4):
        y0 = horizon + 20 + step * 48
        y1 = min(height - 8, y0 + 24)
        draw.line([(width // 2, y0), (width // 2, y1)], fill=(246, 224, 94), width=4)

    # Sahnedeki hasar ve levhaların basit görsel ipuçları
    for d in scene_cfg["detections"]:
        x1, y1, x2, y2 = d["bbox"]
        px1, py1, px2, py2 = int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)
        if d["kind"] == "damage":
            if d["code"] == "D40":
                draw.ellipse([px1 + 6, py1 + 6, px2 - 6, py2 - 6], fill=(32, 34, 38), outline=(92, 88, 84), width=2)
            else:
                draw.line([(px1 + 6, (py1 + py2) // 2), (px2 - 6, (py1 + py2) // 2 + 5)], fill=(26, 28, 30), width=3)
                draw.line([((px1 + px2) // 2, py1 + 6), ((px1 + px2) // 2 + 8, py2 - 6)], fill=(30, 32, 34), width=2)
        else:
            cx, cy = (px1 + px2) // 2, (py1 + py2) // 2
            rad = max(14, min(px2 - px1, py2 - py1) // 2 - 4)
            draw.line([(cx, py2), (cx, min(height - 10, py2 + 45))], fill=(140, 148, 152), width=3)
            if d["code"].startswith("speed_"):
                draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(250, 250, 250), outline=(210, 38, 38), width=5)
                num = d["code"].split("_")[-1]
                draw.text((cx - 10, cy - 6), num, fill=(20, 20, 20))
            else:
                tri = [(cx, cy - rad), (cx - rad, cy + rad), (cx + rad, cy + rad)]
                draw.polygon(tri, fill=(252, 232, 131), outline=(210, 38, 38))
    return img


def draw_detections_png_b64(img, detections: tuple[Detection, ...]) -> str | None:
    """Tespit kutularını ve Türkçe etiketlerini görüntü üzerine çizip base64 PNG döndürür."""
    if img is None:
        return None
    try:
        from PIL import ImageDraw  # type: ignore
    except ImportError:
        return None
    canvas = img.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        box = [int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)]
        color = DAMAGE_CLASSES.get(det.code, {}).get("color", "#2563eb") if det.kind == "damage" else "#0f766e"
        draw.rectangle(box, outline=color, width=3)
        tag = f"{det.code}: {det.label_tr} ({int(round(det.confidence * 100))}%)"
        ty = max(4, box[1] - 18)
        tx = max(4, min(w - 220, box[0]))
        draw.rectangle([tx, ty, min(w - 2, tx + len(tag) * 6 + 10), ty + 17], fill=color)
        draw.text((tx + 5, ty + 3), tag, fill="#ffffff")
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class HeuristicRoadDetector:
    """Ultralytics/GPU olmadan çalışan hafif görsel doku + demo sahnesi algılayıcısı.

    Gerçek bir fotoğraf yüklendiğinde yol bölgesindeki (alt %55) yüksek kontrastlı karanlık
    çukur/çatlak kümelerini tespit ederek bounding box ve RDI üretir; örnek sahnelerde ise
    hazır RDD2022/TTVS doğrulama senaryolarını çizer.
    """

    name = "heuristic-cv-fallback"

    def inspect_sample(self, sample_id: str) -> RoadInspection:
        if sample_id not in SAMPLE_SCENES:
            raise ValueError(f"Geçersiz sahne kimliği: {sample_id!r}; seçenekler: {list(SAMPLE_SCENES)}")
        cfg = SAMPLE_SCENES[sample_id]
        dets = tuple(
            Detection(d["kind"], d["code"], d["label_tr"], float(d["confidence"]), tuple(d["bbox"]))
            for d in cfg["detections"]
        )
        rdi = compute_rdi(dets)
        img = _render_scene_image(cfg)
        b64 = draw_detections_png_b64(img, dets)
        return RoadInspection(
            detections=dets,
            rdi=rdi,
            risk_level=risk_level_from_rdi(rdi),
            detected_speed_limit_kmh=extract_speed_limit(dets),
            warnings=extract_warnings(dets, rdi),
            backend=f"{self.name} (RDD2022/TTVS sahne)",
            annotated_png_b64=b64,
            scene_title=cfg["title"],
        )

    def inspect_image_bytes(self, image_bytes: bytes) -> RoadInspection:
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise ImportError("Görüntü analizi için Pillow kurulu olmalıdır: pip install Pillow") from exc
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        gray = np.asarray(img.resize((320, 200)).convert("L"), dtype=float)
        # Yol bölgesi: görüntünün alt %52'si, yatayda orta %80
        h, w = gray.shape
        y0, x0, x1 = int(h * 0.48), int(w * 0.10), int(w * 0.90)
        roi = gray[y0:, x0:x1]
        gx = np.abs(np.diff(roi, axis=1))
        gy = np.abs(np.diff(roi, axis=0))
        grad = gx[:-1, :] + gy[:, :-1]
        mean_i = float(np.mean(roi))

        # 3×2 ızgarada yüksek kenar yoğunluklu (çatlak/çukur adayı) hücreleri tara
        gh, gw = grad.shape
        dets: list[Detection] = []
        for r in range(2):
            for c in range(3):
                cy0, cy1 = r * gh // 2, (r + 1) * gh // 2
                cx0, cx1 = c * gw // 3, (c + 1) * gw // 3
                patch_g = grad[cy0:cy1, cx0:cx1]
                patch_i = roi[cy0:cy1, cx0:cx1]
                edge_energy = float(np.mean(patch_g))
                dark_ratio = float(np.mean(patch_i < mean_i * 0.65))
                if edge_energy > 22.0 or dark_ratio > 0.18:
                    if dark_ratio > 0.22 and edge_energy > 28.0:
                        code = "D40"
                    elif edge_energy > 34.0:
                        code = "D20"
                    elif float(np.mean(gx[cy0:cy1, cx0:cx1])) > float(np.mean(gy[cy0:cy1, cx0:cx1])):
                        code = "D00"
                    else:
                        code = "D10"
                    conf = min(0.92, 0.55 + (edge_energy / 80.0) + dark_ratio * 0.5)
                    bx1 = (x0 + cx0) / w
                    by1 = (y0 + cy0) / h
                    bx2 = (x0 + cx1) / w
                    by2 = (y0 + cy1) / h
                    dets.append(Detection("damage", code, DAMAGE_CLASSES[code]["label_tr"], conf, (bx1, by1, bx2, by2)))

        dets_t = tuple(dets[:6])
        rdi = compute_rdi(dets_t)
        b64 = draw_detections_png_b64(img, dets_t)
        return RoadInspection(
            detections=dets_t,
            rdi=rdi,
            risk_level=risk_level_from_rdi(rdi),
            detected_speed_limit_kmh=extract_speed_limit(dets_t),
            warnings=extract_warnings(dets_t, rdi),
            backend=self.name,
            annotated_png_b64=b64,
            scene_title="Yüklenen Dashcam Görüntüsü",
        )


class YOLORoadDetector:
    """Ultralytics YOLOv8 + Hugging Face ağırlıklarıyla gerçek yol hasarı ve trafik işareti tespiti."""

    RDD_REPO = "dronefreak/rdd2022-yolov8m"
    RDD_FILE = "yolov8m_rdd2022.pt"

    def __init__(self, damage_weights: str | None = None, sign_weights: str | None = None, conf: float = 0.25):
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "YOLORoadDetector için 'ultralytics' kurulu olmalıdır: pip install -r requirements-ai.txt"
            ) from exc
        if damage_weights is None:
            from huggingface_hub import hf_hub_download  # type: ignore
            damage_weights = hf_hub_download(self.RDD_REPO, self.RDD_FILE)
        self._damage_model = YOLO(damage_weights)
        self._sign_model = YOLO(sign_weights) if sign_weights else None
        self.conf = float(conf)
        self.name = f"yolov8:{damage_weights}"

    def _run_model(self, model, img, kind: str) -> list[Detection]:
        w, h = img.size
        results = model.predict(img, conf=self.conf, verbose=False)
        out: list[Detection] = []
        for res in results:
            names = res.names or {}
            for box in res.boxes:
                cls_id = int(box.cls[0])
                raw = str(names.get(cls_id, f"CLS_{cls_id}"))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                norm = (x1 / w, y1 / h, x2 / w, y2 / h)
                if kind == "damage":
                    code = raw if raw in DAMAGE_CLASSES else ("D40" if "pothole" in raw.lower() else "D00")
                    label = DAMAGE_CLASSES[code]["label_tr"]
                else:
                    code = raw
                    label = TRAFFIC_SIGN_LABELS_TR.get(raw, raw)
                out.append(Detection(kind, code, label, conf, norm))
        return out

    def inspect_image_bytes(self, image_bytes: bytes) -> RoadInspection:
        from PIL import Image  # type: ignore

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        dets = self._run_model(self._damage_model, img, "damage")
        if self._sign_model is not None:
            dets.extend(self._run_model(self._sign_model, img, "sign"))
        dets_t = tuple(dets)
        rdi = compute_rdi(dets_t)
        return RoadInspection(
            detections=dets_t,
            rdi=rdi,
            risk_level=risk_level_from_rdi(rdi),
            detected_speed_limit_kmh=extract_speed_limit(dets_t),
            warnings=extract_warnings(dets_t, rdi),
            backend=self.name,
            annotated_png_b64=draw_detections_png_b64(img, dets_t),
            scene_title="YOLOv8 Dashcam Analizi",
        )

    def inspect_sample(self, sample_id: str) -> RoadInspection:
        # Hazır örnek sahneler için görüntüyü üretip gerçek YOLO modelinden geçirir
        cfg = SAMPLE_SCENES[sample_id]
        img = _render_scene_image(cfg)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return self.inspect_image_bytes(buf.getvalue())


def get_road_detector(backend: str = "heuristic", damage_weights: str | None = None, sign_weights: str | None = None):
    """Yol algılama motoru döndürür: `'heuristic'` | `'yolo'` | `'auto'`."""
    if backend == "heuristic":
        return HeuristicRoadDetector()
    if backend == "yolo":
        return YOLORoadDetector(damage_weights=damage_weights, sign_weights=sign_weights)
    if backend == "auto":
        try:
            return YOLORoadDetector(damage_weights=damage_weights, sign_weights=sign_weights)
        except Exception:  # noqa: BLE001
            return HeuristicRoadDetector()
    raise ValueError(f"Geçersiz görüntü arka ucu: {backend!r}")
