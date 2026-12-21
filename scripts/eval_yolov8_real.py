"""Issue #30: Gerçek RDD2022 doğrulama görüntüleri (60 gerçek dashcam karesi) üzerinde
gerçek ön-eğitimli YOLOv8s & YOLOv8m vs. HeuristicRoadDetector nesne tespiti değerlendirmesi.

Veri seti:
    RDD2022 (Arya ve ark., 2022) — Hugging Face `ashmeera/rdd2022-yolo` (Japan / Czech / India `val`)
Modeller:
    * `dronefreak/rdd2022-yolov8s` (`best.pt`)
    * `dronefreak/rdd2022-yolov8m` (`best.pt`)
    * `HeuristicRoadDetector` (baz çizgi)

Çıktılar:
    * `results/v4_vision_real_yolov8.csv / .md`        — mAP@0.5, sınıf bazlı AP, Precision, Recall, F1, RDI MAE/r, CPU ms & FPS
    * `results/v4_vision_confusion_matrix.csv / .md`   — 4 hasar sınıfı + Arka Plan karışıklık matrisi
    * `figures/fig3_yolo_real_detections.png`          — 6 gerçek RDD2022 dashcam tespitinden 300 DPI kolaj
    * `figures/yolo_real_1..6.png`                     — 6 ayrı gerçek dashcam tespit çıktısı
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolenerji.road_vision import (  # noqa: E402
    DAMAGE_CLASSES,
    Detection,
    HeuristicRoadDetector,
    compute_rdi,
    draw_detections_png_b64,
)

CLASSES = ("D00", "D10", "D20", "D40")
IDX_TO_CODE = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
# Her ülkenin ashmeera/rdd2022-yolo içindeki kendi data.yaml sınıf kimlik eşlemesi
COUNTRY_CLASS_MAP: dict[str, dict[int, str]] = {
    "Japan": {0: "D00", 1: "D10", 2: "D20", 3: "D40"},
    "Czech": {0: "D00", 1: "D10", 2: "D20", 3: "D40"},
    "India": {0: "D00", 3: "D10", 5: "D20", 6: "D40"},
}
CODE_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
DATASET_REPO = "ashmeera/rdd2022-yolo"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CACHE_DIR = Path.home() / ".cache" / "yolenerji_rdd2022_val60"
HEADERS = {"User-Agent": "yolenerji-v4-vision/0.3"}


def _fetch_json(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        dest.write_bytes(r.read())
    return dest


def _parse_yolo_label(txt_path: Path, class_map: dict[int, str]) -> list[tuple[str, tuple[float, float, float, float]]]:
    """YOLO (cls cx cy w h) etiketlerini ülke data.yaml eşlemesiyle (code, (x1, y1, x2, y2)) listesine çevirir."""
    out = []
    if not txt_path.exists():
        return out
    for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in class_map:
            continue
        cx, cy, bw, bh = (float(x) for x in parts[1:5])
        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(1.0, cx + bw / 2.0)
        y2 = min(1.0, cy + bh / 2.0)
        if x2 > x1 and y2 > y1:
            out.append((class_map[cls_id], (x1, y1, x2, y2)))
    return out


def prepare_rdd2022_val_subset(per_country: int = 20, countries=("Japan", "Czech", "India")) -> list[dict]:
    """3 ülkeden gerçek RDD2022 `val` dashcam görüntülerini ve etiketlerini deterministik olarak indirir."""
    items: list[dict] = []
    for country in countries:
        cmap = COUNTRY_CLASS_MAP.get(country, IDX_TO_CODE)
        tree_url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/main/{country}/labels/val?limit=150"
        entries = _fetch_json(tree_url)
        label_files = sorted(e["path"] for e in entries if e.get("type") == "file" and e["path"].endswith(".txt"))
        picked = 0
        for lp in label_files:
            if picked >= per_country:
                break
            stem = Path(lp).stem
            lbl_local = CACHE_DIR / country / "labels" / f"{stem}.txt"
            lbl_url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{lp}"
            _download_file(lbl_url, lbl_local)
            gts = _parse_yolo_label(lbl_local, cmap)
            # Hem hasarlı hem hasarsız (temiz yol %20) dengeli örnek seçimi
            if not gts and picked < int(per_country * 0.80):
                continue
            img_local = CACHE_DIR / country / "images" / f"{stem}.jpg"
            img_url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{country}/images/val/{stem}.jpg"
            try:
                _download_file(img_url, img_local)
            except Exception:
                continue
            items.append({
                "id": f"{country}_{stem}",
                "country": country,
                "image_path": str(img_local),
                "label_path": str(lbl_local),
                "gt": gts,
            })
            picked += 1
        print(f"  [{country}] {picked} gerçek RDD2022 val görüntüsü hazır.", flush=True)
    return items


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """COCO 101-noktalı interpolasyonlu Ortalama Kesinlik (AP)."""
    if len(rec) == 0 or float(np.max(prec)) <= 0.0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    r_grid = np.linspace(0.0, 1.0, 101)
    return float(np.mean([mpre[np.searchsorted(mrec, r, side="left")] for r in r_grid]))


def evaluate_predictions(items: list[dict], all_preds: list[list[Detection]], iou_thr: float = 0.50) -> tuple[dict, np.ndarray]:
    """mAP@0.5, sınıf bazlı AP, Precision, Recall, F1, RDI uyumu ve 5×5 Karışıklık Matrisi hesaplar."""
    ap_per_cls: dict[str, float] = {}
    tp_total, fp_total, fn_total = 0, 0, 0
    cm = np.zeros((5, 5), dtype=int)  # satır: gerçek (D00..D40, BG), sütun: tahmin (D00..D40, BG)

    for code in CLASSES:
        preds_cls = []
        gt_by_img: dict[int, list[tuple[float, float, float, float]]] = {}
        n_gt = 0
        for idx, (item, dets) in enumerate(zip(items, all_preds)):
            boxes = [b for c, b in item["gt"] if c == code]
            gt_by_img[idx] = boxes
            n_gt += len(boxes)
            for d in dets:
                if d.kind == "damage" and d.code == code:
                    preds_cls.append((d.confidence, idx, d.bbox))
        preds_cls.sort(key=lambda x: x[0], reverse=True)
        matched = {idx: np.zeros(len(boxes), dtype=bool) for idx, boxes in gt_by_img.items()}
        tps = np.zeros(len(preds_cls), dtype=float)
        fps = np.zeros(len(preds_cls), dtype=float)
        for p_i, (_, img_idx, pbox) in enumerate(preds_cls):
            best_iou, best_j = 0.0, -1
            for j, gbox in enumerate(gt_by_img[img_idx]):
                if matched[img_idx][j]:
                    continue
                val = _iou(pbox, gbox)
                if val > best_iou:
                    best_iou, best_j = val, j
            if best_iou >= iou_thr and best_j >= 0:
                matched[img_idx][best_j] = True
                tps[p_i] = 1.0
            else:
                fps[p_i] = 1.0
        tp_c = int(tps.sum())
        fp_c = int(fps.sum())
        fn_c = max(0, n_gt - tp_c)
        tp_total += tp_c
        fp_total += fp_c
        fn_total += fn_c
        if n_gt > 0 and len(preds_cls) > 0:
            cum_tp = np.cumsum(tps)
            cum_fp = np.cumsum(fps)
            rec = cum_tp / n_gt
            prec = cum_tp / np.maximum(1.0, cum_tp + cum_fp)
            ap_per_cls[code] = _compute_ap(rec, prec)
        else:
            ap_per_cls[code] = 0.0

    # Karışıklık matrisi (sınıf-agnostik IoU >= iou_thr eşleştirme)
    for item, dets in zip(items, all_preds):
        gts = item["gt"]
        used_gt = np.zeros(len(gts), dtype=bool)
        dmg_preds = sorted([d for d in dets if d.kind == "damage" and d.code in CODE_TO_IDX], key=lambda x: x.confidence, reverse=True)
        for d in dmg_preds:
            best_iou, best_j = 0.0, -1
            for j, (gc, gbox) in enumerate(gts):
                if used_gt[j]:
                    continue
                val = _iou(d.bbox, gbox)
                if val > best_iou:
                    best_iou, best_j = val, j
            if best_iou >= iou_thr and best_j >= 0:
                used_gt[best_j] = True
                cm[CODE_TO_IDX[gts[best_j][0]], CODE_TO_IDX[d.code]] += 1
            else:
                cm[4, CODE_TO_IDX[d.code]] += 1  # Arka plan -> Yanlış Pozitif
        for j, (gc, _) in enumerate(gts):
            if not used_gt[j]:
                cm[CODE_TO_IDX[gc], 4] += 1  # Kaçırılan hasar -> Arka plan

    prec_all = tp_total / max(1, tp_total + fp_total)
    rec_all = tp_total / max(1, tp_total + fn_total)
    f1_all = 2 * prec_all * rec_all / max(1e-9, prec_all + rec_all)
    map50 = float(np.mean(list(ap_per_cls.values())))

    # Görüntü bazlı RDI uyumu (gerçek GT RDI vs tahmin RDI)
    gt_rdis = np.array([
        compute_rdi([Detection("damage", c, DAMAGE_CLASSES[c]["label_tr"], 1.0, b) for c, b in it["gt"]])
        for it in items
    ], dtype=float)
    pred_rdis = np.array([compute_rdi(dets) for dets in all_preds], dtype=float)
    rdi_mae = float(np.mean(np.abs(gt_rdis - pred_rdis)))
    rdi_corr = float(np.corrcoef(gt_rdis, pred_rdis)[0, 1]) if (np.std(gt_rdis) > 1e-6 and np.std(pred_rdis) > 1e-6) else 0.0
    # Bootstrap %95 GA (B=1000, seed=42) RDI Pearson r için
    rng_b = np.random.default_rng(42)
    n_img = len(gt_rdis)
    b_vals = []
    for _ in range(1000):
        idx_b = rng_b.integers(0, n_img, size=n_img)
        g_b, p_b = gt_rdis[idx_b], pred_rdis[idx_b]
        if np.std(g_b) > 1e-6 and np.std(p_b) > 1e-6:
            b_vals.append(float(np.corrcoef(g_b, p_b)[0, 1]))
    rdi_ci = f"[{float(np.percentile(b_vals, 2.5)):.3f}, {float(np.percentile(b_vals, 97.5)):.3f}]" if b_vals else "[0.000, 0.000]"

    # İkili görüntü düzeyinde hasar var/yok doğruluğu
    gt_has = gt_rdis > 0.01
    pr_has = pred_rdis > 0.01
    img_acc = float(np.mean(gt_has == pr_has))

    return {
        "map50": round(map50, 4),
        "ap_D00": round(ap_per_cls["D00"], 4),
        "ap_D10": round(ap_per_cls["D10"], 4),
        "ap_D20": round(ap_per_cls["D20"], 4),
        "ap_D40": round(ap_per_cls["D40"], 4),
        "precision": round(prec_all, 4),
        "recall": round(rec_all, 4),
        "f1": round(f1_all, 4),
        "img_damage_acc": round(img_acc, 4),
        "rdi_mae": round(rdi_mae, 4),
        "rdi_pearson_r": round(rdi_corr, 4),
        "rdi_r_ci95": rdi_ci,
    }, cm


def _run_yolo_weights(weights: str, items: list[dict], conf: float = 0.25) -> tuple[list[list[Detection]], float]:
    from ultralytics import YOLO  # type: ignore

    model = YOLO(weights)
    _ = model.predict(items[0]["image_path"], conf=conf, verbose=False)

    all_preds: list[list[Detection]] = []
    t0 = time.perf_counter()
    for it in items:
        res = model.predict(it["image_path"], conf=conf, verbose=False)[0]
        dets: list[Detection] = []
        names = res.names or {}
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                cls_id = int(box.cls[0])
                raw = str(names.get(cls_id, f"D{cls_id}0")).upper().strip()
                if raw in DAMAGE_CLASSES:
                    code = raw
                elif "LONGITUDINAL" in raw:
                    code = "D00"
                elif "TRANSVERSE" in raw:
                    code = "D10"
                elif "ALLIGATOR" in raw:
                    code = "D20"
                elif "POTHOLE" in raw:
                    code = "D40"
                else:
                    code = IDX_TO_CODE.get(cls_id, "")
                if code not in DAMAGE_CLASSES:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxyn[0].tolist())
                dets.append(Detection("damage", code, DAMAGE_CLASSES[code]["label_tr"], float(box.conf[0]), (x1, y1, x2, y2)))
        all_preds.append(dets)
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / max(1, len(items))
    return all_preds, ms_per_img


def _run_yolo_model(hf_repo: str, filename: str, items: list[dict], conf: float = 0.25) -> tuple[list[list[Detection]], float]:
    from huggingface_hub import hf_hub_download  # type: ignore

    weights = hf_hub_download(hf_repo, filename)
    return _run_yolo_weights(weights, items, conf=conf)


def _save_showcase_figures(items: list[dict], preds: list[list[Detection]], model_label: str) -> list[str]:
    import base64
    from PIL import Image  # type: ignore
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # Her ülkeden en bilgilendirici 2 gerçek tespit karesini seç (toplam 6 örnek: Japan + Czech + India)
    chosen = []
    for country in ("Japan", "Czech", "India"):
        c_idxs = [i for i, it in enumerate(items) if it["country"] == country]
        c_idxs.sort(key=lambda i: (len({d.code for d in preds[i]}), compute_rdi(preds[i]), len(preds[i])), reverse=True)
        chosen.extend(c_idxs[:2])
    chosen = chosen[:6]
    saved = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    for slot, (ax, idx) in enumerate(zip(axes.flat, chosen), start=1):
        it = items[idx]
        dets = tuple(preds[idx])
        rdi = compute_rdi(dets)
        img = Image.open(it["image_path"]).convert("RGB")
        b64 = draw_detections_png_b64(img, dets)
        png_bytes = base64.b64decode(b64)
        out_p = FIGURES_DIR / f"yolo_real_{slot}.png"
        out_p.write_bytes(png_bytes)
        saved.append(out_p.name)

        ann_img = Image.open(io.BytesIO(png_bytes))
        ax.imshow(ann_img)
        codes = ", ".join(sorted({d.code for d in dets})) or "Temiz"
        ax.set_title(f"{it['country']} | {codes} | RDI={rdi:.2f} (n={len(dets)})", fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Gerçek RDD2022 Dashcam Görüntülerinde {model_label} Yol Hasarı Tespiti (n=60 doğrulama kümesinden 6 örnek)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "fig3_yolo_real_detections.png", dpi=300)
    plt.close(fig)
    return saved


def _to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-country", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.20)
    args = parser.parse_args()

    print("1) Gerçek RDD2022 val görüntüleri indiriliyor...", flush=True)
    items = prepare_rdd2022_val_subset(per_country=args.per_country)
    total_gt = sum(len(it["gt"]) for it in items)
    print(f"Toplam {len(items)} gerçek görüntü, {total_gt} gerçek hasar etiketi (D00/D10/D20/D40).", flush=True)

    rows = []

    # 1) Baz çizgi: HeuristicRoadDetector
    heur = HeuristicRoadDetector()
    t0 = time.perf_counter()
    h_preds = [list(heur.inspect_image_bytes(Path(it["image_path"]).read_bytes()).detections) for it in items]
    ms_h = (time.perf_counter() - t0) * 1000.0 / len(items)
    m_h, _ = evaluate_predictions(items, h_preds)
    rows.append({
        "model": "HeuristicRoadDetector (Doku/Kontrast Baz)",
        "dataset": f"RDD2022 val (JP+CZ+IN, n={len(items)})",
        "gt_boxes": total_gt,
        **m_h,
        "cpu_ms_kare": round(ms_h, 1),
        "cpu_fps": round(1000.0 / max(ms_h, 0.1), 1),
    })

    # 2) Gerçek YOLOv8s, YOLOv8m (Hugging Face) ve oracl4/YOLOv8_Small_RDD (GitHub)
    oracl4_pt = CACHE_DIR / "weights" / "YOLOv8_Small_RDD.pt"
    _download_file(
        "https://raw.githubusercontent.com/oracl4/RoadDamageDetection/main/models/YOLOv8_Small_RDD.pt",
        oracl4_pt,
    )
    best_preds = None
    best_cm = None
    best_name = ""
    best_map = -1.0
    model_specs = [
        ("hf", "dronefreak/rdd2022-yolov8s", "best.pt", "YOLOv8s (dronefreak/rdd2022-yolov8s)"),
        ("hf", "dronefreak/rdd2022-yolov8m", "best.pt", "YOLOv8m (dronefreak/rdd2022-yolov8m)"),
        ("local", str(oracl4_pt), "", "YOLOv8s-RDD (oracl4/RoadDamageDetection)"),
    ]
    for kind, src, fname, label in model_specs:
        print(f"2) Çalıştırılıyor: {label} ...", flush=True)
        if kind == "hf":
            y_preds, ms_y = _run_yolo_model(src, fname, items, conf=args.conf)
        else:
            y_preds, ms_y = _run_yolo_weights(src, items, conf=args.conf)
        m_y, cm_y = evaluate_predictions(items, y_preds)
        rows.append({
            "model": label,
            "dataset": f"RDD2022 val (JP+CZ+IN, n={len(items)})",
            "gt_boxes": total_gt,
            **m_y,
            "cpu_ms_kare": round(ms_y, 1),
            "cpu_fps": round(1000.0 / max(ms_y, 0.1), 1),
        })
        if m_y["map50"] > best_map:
            best_map = m_y["map50"]
            best_preds = y_preds
            best_cm = cm_y
            best_name = label

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "v4_vision_real_yolov8.csv", index=False)
    (RESULTS_DIR / "v4_vision_real_yolov8.md").write_text(
        "# Issue #30 — Gerçek RDD2022 Dashcam Doğrulama Kümesinde YOLOv8s / YOLOv8m vs. Heuristic Kıyaslaması\n\n"
        + _to_markdown(df),
        encoding="utf-8",
        newline="\n",
    )

    if best_cm is not None:
        cm_labels = ["D00 (Boyuna)", "D10 (Enine)", "D20 (Timsah)", "D40 (Çukur)", "Arka Plan (FP)"]
        cm_cols = ["D00", "D10", "D20", "D40", "Kaçırılan (FN)"]
        cm_df = pd.DataFrame(best_cm, index=cm_labels, columns=cm_cols)
        cm_df.insert(0, "Gercek \\ Tahmin", cm_labels)
        cm_df.to_csv(RESULTS_DIR / "v4_vision_confusion_matrix.csv", index=False)
        (RESULTS_DIR / "v4_vision_confusion_matrix.md").write_text(
            f"# Issue #30 — {best_name} Karışıklık Matrisi (IoU ≥ 0,45, n={len(items)} Gerçek Görüntü)\n\n"
            + _to_markdown(cm_df),
            encoding="utf-8",
            newline="\n",
        )

    saved_figs = _save_showcase_figures(items, best_preds, best_name) if best_preds is not None else []

    # Hafif veri doğrulama manifesti (görüntü ikilileri git şişirmemesi için önbellekte, kimlik+özet depoda)
    vis_dir = ROOT / "data" / "vision"
    vis_dir.mkdir(parents=True, exist_ok=True)
    index_df = pd.DataFrame([
        {
            "id": it["id"],
            "country": it["country"],
            "gt_count": len(it["gt"]),
            "gt_classes": ",".join(sorted({c for c, _ in it["gt"]})),
            "gt_rdi": round(compute_rdi([Detection("damage", c, DAMAGE_CLASSES[c]["label_tr"], 1.0, b) for c, b in it["gt"]]), 4),
        }
        for it in items
    ])
    idx_csv = vis_dir / "rdd2022_val_60_index.csv"
    idx_csv.write_text(index_df.to_csv(index=False, lineterminator="\n"), encoding="utf-8", newline="\n")
    manifest = {
        "dataset": idx_csv.name,
        "source": "RDD2022 Road Damage Dataset (Arya et al., 2022) via ashmeera/rdd2022-yolo",
        "url": f"https://huggingface.co/datasets/{DATASET_REPO}",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "images_evaluated": len(items),
        "ground_truth_boxes": total_gt,
        "countries": ["Japan", "Czech", "India"],
        "models_evaluated": [r["model"] for r in rows],
        "showcase_figures": saved_figs + ["fig3_yolo_real_detections.png"],
        "sha256": hashlib.sha256(idx_csv.read_bytes()).hexdigest(),
        "license": "RDD2022 Academic Research Dataset (CC BY 4.0 / Arya et al., 2022)",
    }
    (vis_dir / "rdd2022_val_60_index.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("\n=== Issue #30: Gerçek RDD2022 YOLOv8 Kıyaslaması ===")
    print(df.to_string(index=False))
    if best_cm is not None:
        print("\n=== Karışıklık Matrisi ===")
        print(cm_df.to_string(index=False))
    print("\nKaydedilen gerçek tespit görselleri:", saved_figs)


if __name__ == "__main__":
    main()
