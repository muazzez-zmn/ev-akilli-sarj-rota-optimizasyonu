"""Salur & Aydın (ASYU 2021, TÜBİTAK 119E655) Türkçe Akıllı Turizm ABSA korpusunu hazırlar (Issue #31).

Kaynak:
    https://github.com/salurumut/Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism
    M. U. Salur & İ. Aydın, "An Annotated Turkish Aspect Based Sentiment Analysis Corpus for
    Smart Tourism", IEEE ASYU 2021, pp. 1-6, doi: 10.1109/ASYU52992.2021.9599037.

Kullanım:
    python scripts/fetch_turkish_absa.py
    python scripts/fetch_turkish_absa.py --local-dir /path/to/extracted --per-class 500

Çıktı:
    data/nlp/smart_tourism_absa_1500.csv
    data/nlp/smart_tourism_absa_1500.manifest.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yolenerji.nlp_absa import ASPECT_KEYWORDS, tr_lower  # noqa: E402

DATASET_URL = (
    "https://raw.githubusercontent.com/salurumut/"
    "Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism/main/"
    "Turkish%20Tourism%20ABSA%20Dataset.rar"
)
OUT_DIR = ROOT / "data" / "nlp"


def map_aspect_group(aspect_term: str, text: str = "") -> str:
    """Ham Türkçe yön terimini YolEnerji'nin 5 mola boyutundan birine (+ turizm_genel) eşler."""
    low_a = tr_lower(aspect_term)
    for asp, keywords in ASPECT_KEYWORDS.items():
        if any(k in low_a for k in keywords):
            return asp
    # Ek turizm/tesis terimleri
    if any(k in low_a for k in ("giriş", "giris", "bilet", "müze kart", "muze kart", "ücret", "ucret")):
        return "fiyat"
    if any(k in low_a for k in ("rehber", "danışma", "danisma", "sunum", "bilgi", "ulaşım", "ulasim")):
        return "servis"
    if any(k in low_a for k in ("tuvalet", "wc", "bakım", "bakim", "çöp", "cop", "temiz")):
        return "temizlik"
    if any(k in low_a for k in ("çay", "cay", "kahve", "yemek", "kafe", "restoran", "lokanta", "han", "yöresel")):
        return "yemek_kahve"
    if any(k in low_a for k in ("manzara", "atmosfer", "otopark", "ortam", "park", "bahçe", "bahce", "güven", "guven", "yol", "mimari")):
        return "ortam_guvenlik"
    # Metinden yedek eşleme yoksa turizm_genel
    low_t = tr_lower(text)
    for asp, keywords in ASPECT_KEYWORDS.items():
        if any(k in low_t for k in keywords):
            return asp
    return "ortam_guvenlik"


def parse_extracted_dir(extract_dir: Path) -> pd.DataFrame:
    """Açılmış Explicit & Implicit JSON dosyalarını ortak tablo şemasına dönüştürür."""
    rows = []
    seen = set()
    for kind, pattern in (("explicit", "Explicit_*.json"), ("implicit", "Implicit_*.json")):
        for jf in sorted(extract_dir.rglob(pattern)):
            place = jf.stem.replace("Explicit_terms_", "").replace("Implicit_terms_", "")
            data = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(data, list):
                continue
            for rec in data:
                body = str(rec.get("review body") or "").strip()
                title = str(rec.get("review title") or "").strip()
                text = f"{title}. {body}".strip(". ") if title and title.lower() not in body.lower() else body
                text = " ".join(text.split())
                if len(text) < 20 or len(text) > 700:
                    continue
                rating = rec.get("rating")
                for i in range(1, 8):
                    a = rec.get(f"aspect term-{i}")
                    s = rec.get(f"sentiment-{i}")
                    if not a or not s:
                        continue
                    pol = str(s).strip().lower()
                    if pol not in ("positive", "negative", "neutral"):
                        continue
                    aspect_raw = " ".join(str(a).strip().split())
                    if not aspect_raw:
                        continue
                    dedup_key = (text.lower(), aspect_raw.lower())
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    rows.append({
                        "text": text,
                        "aspect_raw": aspect_raw,
                        "aspect": map_aspect_group(aspect_raw, text),
                        "polarity": pol,
                        "kind": kind,
                        "place": place,
                        "rating": int(rating) if rating is not None else 0,
                    })
    return pd.DataFrame(rows)


def build_stratified_corpus(df: pd.DataFrame, per_class: int = 500, seed: int = 42) -> pd.DataFrame:
    """Sınıf dengeli (positive/negative/neutral), tekrarlanabilir alt küme oluşturur.

    Öncelik: açık (explicit) yön terimleri önce alınır, kalan kota örtük (implicit) örneklerle doldurulur.
    Her metin en fazla bir kez seçilerek eğitim/test katmanları arasında metin sızıntısı (review leakage) engellenir.
    """
    rng = random.Random(seed)
    chosen_frames = []
    used_texts: set[str] = set()
    for pol in ("negative", "neutral", "positive"):
        sub = df[df["polarity"] == pol].copy()
        # Explicit örnekleri önceliklendir, sonra deterministik karıştır
        exp_idx = list(sub[sub["kind"] == "explicit"].index)
        imp_idx = list(sub[sub["kind"] == "implicit"].index)
        rng.shuffle(exp_idx)
        rng.shuffle(imp_idx)
        picked = []
        for idx in exp_idx + imp_idx:
            t_key = sub.loc[idx, "text"].lower()
            if t_key in used_texts:
                continue
            used_texts.add(t_key)
            picked.append(idx)
            if len(picked) >= per_class:
                break
        chosen_frames.append(df.loc[picked])

    out = pd.concat(chosen_frames, ignore_index=True)
    # Deterministik karıştırma
    order = list(range(len(out)))
    rng.shuffle(order)
    return out.iloc[order].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Türkçe Akıllı Turizm ABSA gerçek korpusunu hazırlar.")
    parser.add_argument("--local-dir", type=Path, default=None, help="Önceden açılmış korpus klasörü (opsiyonel)")
    parser.add_argument("--per-class", type=int, default=500, help="Her duygu sınıfı (pos/neg/neu) için örnek sayısı")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.local_dir is not None:
        df_all = parse_extracted_dir(args.local_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rar_path = tmp_path / "dataset.rar"
            req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "yolenerji-v4/0.3"})
            with urllib.request.urlopen(req, timeout=60) as r:
                rar_path.write_bytes(r.read())
            subprocess.run(["tar", "-xf", str(rar_path), "-C", str(tmp_path)], check=True)
            df_all = parse_extracted_dir(tmp_path)

    full_counts = df_all["polarity"].value_counts().to_dict()
    curated = build_stratified_corpus(df_all, per_class=args.per_class, seed=args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"smart_tourism_absa_{len(curated)}.csv"
    csv_text = curated.to_csv(index=False, lineterminator="\n")
    out_csv.write_text(csv_text, encoding="utf-8", newline="\n")

    manifest = {
        "dataset": out_csv.name,
        "source": "Salur & Aydin (IEEE ASYU 2021) — Turkish Smart Tourism ABSA Corpus (TUBITAK 119E655)",
        "url": "https://github.com/salurumut/Turkish-Aspect-Based-Sentiment-Analysis-Corpus-for-Smart-Tourism",
        "doi": "10.1109/ASYU52992.2021.9599037",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "total_parsed_pairs": int(len(df_all)),
        "full_corpus_polarity_counts": {k: int(v) for k, v in full_counts.items()},
        "curated_samples": int(len(curated)),
        "curated_polarity_counts": {k: int(v) for k, v in curated["polarity"].value_counts().to_dict().items()},
        "curated_aspect_counts": {k: int(v) for k, v in curated["aspect"].value_counts().to_dict().items()},
        "curated_kind_counts": {k: int(v) for k, v in curated["kind"].value_counts().to_dict().items()},
        "unique_reviews": int(curated["text"].nunique()),
        "sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
        "license": "Akademik araştırma / atıf gerektirir (Salur & Aydin, ASYU 2021)",
    }
    manifest_path = out_csv.with_name(out_csv.stem + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
