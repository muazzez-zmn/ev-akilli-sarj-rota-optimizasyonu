"""Gerçek Nöro-Sembolik Türkçe Doğal Dil Anlama (NLU) Asistanı (v4 #30 & Issue #34).

Mimari (İki Katmanlı Nöro-Sembolik):
  1. **Sinirsel Niyet & OOD Sınıflandırıcı (`NeuralIntentClassifier`):**
     Türkçe kelime + karakter 3–4 n-gram TF-IDF gömme katmanı → 64 ReLU gizli katman →
     5 sınıflı Softmax (`plan_trip`, `what_if`, `analyze_review`, `detect_road`, `out_of_domain`).
     Yazım hatalarına, günlük konuşma Türkçesine ve kapsam dışı (OOD) sorgulara dayanıklıdır.
     Opsiyonel `BERTurkEmbeddingIntentClassifier` (`transformers`/`torch` kuruluysa) destekler.
  2. **Sembolik Kısıt & 81-İl / 12-EV Guardrail Katmanı:**
     - Türkiye'nin 81 ili (ek soyma + bulanık yazım hatası düzeltme) ve 12 EV modeli çıkarımı
     - Fiziksel şema kısıtları (`SoC ∈ [20, 100]`, `month ∈ [1, 12]`, `road_rdi ∈ [0, 1]`)
     - Çok-turlu bağlam (`defaults` / `context`) birleştirme ve belirsiz durumda netleştirme sorusu
     - Kapsam dışı (OOD) isteklerde uydurma rota üretmeden güvenli reddetme.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import difflib
import math
import re
from typing import Any

import numpy as np

from .dynamic_route import TURKEY_CITIES
from .nlp_absa import tr_lower

INTENTS = ("plan_trip", "what_if", "analyze_review", "detect_road", "out_of_domain")
_INTENT_TO_IDX = {k: i for i, k in enumerate(INTENTS)}

CORRIDOR_PAIRS: dict[frozenset[str], str] = {
    frozenset({"İstanbul", "Ankara"}): "istanbul-ankara",
    frozenset({"İstanbul", "İzmir"}): "istanbul-izmir",
    frozenset({"Ankara", "Antalya"}): "ankara-antalya",
    frozenset({"Bursa", "Ankara"}): "bursa-ankara",
}

MONTH_MAP: dict[str, int] = {
    "ocak": 1, "şubat": 2, "subat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "mayis": 5,
    "haziran": 6, "temmuz": 7, "ağustos": 8, "agustos": 8, "eylül": 9, "eylul": 9,
    "ekim": 10, "kasım": 11, "kasim": 11, "aralık": 12, "aralik": 12,
    "kış": 1, "kis": 1, "kışın": 1, "kisin": 1, "yaz": 7, "yazın": 7, "yazin": 7,
    "ilkbahar": 4, "sonbahar": 10, "bahar": 4,
}

SLOT_LABELS_TR = {
    "scenario": "Koridor",
    "origin_city": "Başlangıç İli",
    "dest_city": "Varış İli",
    "vehicle": "Araç",
    "soc": "Başlangıç SoC",
    "departure_hour": "Kalkış Saati",
    "month": "Ay",
    "mode": "Öncelik",
    "break_profile": "Mola Profili",
    "waiting_model": "Bekleme Modeli",
    "road_rdi": "Yol Hasarı (RDI)",
    "speed_limit_kmh": "Hız Levhası",
}

_SOC_PATTERNS = (
    re.compile(r"%\s*(\d{1,3})"),
    re.compile(r"y[üu]zde\s*(\d{1,3})"),
    re.compile(r"(?:şarj\w*|sarj\w*|batarya\w*|soc)\s*(?:%|y[üu]zde)?\s*(\d{1,3})"),
)
_TIME_COLON = re.compile(r"\b([01]?\d|2[0-3])\s*[:.]\s*([0-5]\d)\b")
_TIME_WORD = re.compile(r"\b(sabah|öğlen|oglen|akşam|aksam|gece|saat)\s*(\d{1,2})(?:'?(?:te|ta|de|da|e|a))?\b")
_SPEED_RE = re.compile(r"\b(\d{2,3})\s*(?:km/?s|kmh|h[ıi]z)\b")
_WORD_RE = re.compile(r"[a-zçğıöşü0-9]+", re.IGNORECASE)
_TR_ASCII = str.maketrans("çğıöşü", "cgiosu")

# 81 il için normalleştirilmiş arama tablosu (Türkçe + ASCII)
_CITY_NORM_MAP: dict[str, str] = {}
for _cn in TURKEY_CITIES:
    _low = tr_lower(_cn)
    _CITY_NORM_MAP[_low] = _cn
    _CITY_NORM_MAP[_low.translate(_TR_ASCII)] = _cn
_CITY_KEYS = list(_CITY_NORM_MAP.keys())

_CITY_SUFFIXES = (
    "dan", "den", "tan", "ten", "ndan", "nden", "ya", "ye", "na", "ne", "a", "e", "da", "de", "ta", "te",
)
_STOPWORDS_CITY = {
    "sabah", "aksam", "akşam", "gece", "saat", "arac", "araç", "rota", "mola", "sarj", "şarj",
    "yemek", "kahve", "aile", "cocuk", "çocuk", "hizli", "hızlı", "ucuz", "yesil", "yeşil",
    "yol", "cukur", "çukur", "yorum", "analiz", "olurdu", "kisin", "kışın", "yazin", "yazın",
    "togg", "tesla", "byd", "volvo", "megane", "ioniq", "kompakt", "orta", "uzun", "peki",
    "bana", "nedir", "nasil", "nasıl", "olsa", "daha", "icin", "için", "olur", "var", "yok",
    "karbon", "hava", "dolar", "mac", "maç", "tarif", "film", "fiyat", "temiz", "kirli",
}

# Sinirsel niyet sınıflandırıcı için 5 sınıflı çekirdek eğitim kümesi (test kümesinden tamamen ayrı)
_INTENT_TRAIN_SEEDS: list[tuple[str, str]] = [
    # plan_trip
    ("İstanbul'dan Ankara'ya %75 şarjla rota planla", "plan_trip"),
    ("Togg T10X ile İzmir'den Antalya'ya gideceğim şarj durakları neler", "plan_trip"),
    ("Bursa Ankara arası en ekonomik ve hızlı şarj rotası", "plan_trip"),
    ("Ailece yemek molası vererek Ankara'dan Samsun'a gitmek istiyoruz", "plan_trip"),
    ("Yolda kalmadan dayanıklı yedek istasyonlu bir güzergah çıkar", "plan_trip"),
    ("Kışın sabah 7'de %60 batarya ile Gaziantep'e yola çıkacağız", "plan_trip"),
    ("Tesla Model Y ile İstanbul'dan Edirne'ye kaç durakta giderim", "plan_trip"),
    ("Mola kalitesi yüksek olsun, çoluk çocuk rahat dinlenelim", "plan_trip"),
    ("Karbon salımı en düşük çevreci EV rotası hesapla", "plan_trip"),
    ("Akşam 18:00'de BYD Atto 3 ile Konya'dan Antalya'ya gidiyoruz", "plan_trip"),
    ("Sinir ağı bekleme tahminiyle Eskişehir'den İzmir'e rota çiz", "plan_trip"),
    ("Hızlı mola profiliyle en kısa sürede Adana'ya ulaşmak istiyorum", "plan_trip"),
    ("Turistik manzaralı duraklarda şarj vererek seyahat planı yap", "plan_trip"),
    ("Şarj %50 civarı, yolda kalmayacağımız güvenli rota bul", "plan_trip"),
    # what_if
    ("Başlangıç şarjım %100 olsaydı süre nasıl değişirdi", "what_if"),
    ("Peki kışın ocak ayında çıksaydık ne olurdu", "what_if"),
    ("Bu rota neden seçildi, diğer alternatiflerden farkı ne", "what_if"),
    ("Karşı olgusal what-if senaryolarını çalıştırıp açıkla", "what_if"),
    ("Eğer sabah yerine akşam 6'da yola çıksaydım bekleme ne kadar artardı", "what_if"),
    ("Yol bozuk olsaydı maliyet ve durak sayısı nasıl etkilenirdi", "what_if"),
    ("Şarjı %20 fazla başlasam kaç dakika kazanırdım", "what_if"),
    ("Dayanıklı mod yerine en ucuzu seçseydim ne değişirdi", "what_if"),
    ("Neden bu istasyon önerildi, karar gerekçesini anlat", "what_if"),
    ("Peki Togg yerine Tesla kullansaydık ne olurdu", "what_if"),
    ("Farklı senaryoları kıyasla, ne olurdu analizi yap", "what_if"),
    ("Sıcaklık düşseydi batarya tüketimi nasıl değişirdi", "what_if"),
    # analyze_review
    ("Şu yorumu analiz et: kahvesi güzel ama tuvaletler çok kirli", "analyze_review"),
    ("Dinlenme tesisi yorumunun 5 boyutlu ABSA duygu puanını çıkar", "analyze_review"),
    ("Mekân değerlendirmesini puanla: yemekler lezzetli servis hızlıydı", "analyze_review"),
    ("Bu kafe yorumunu incele ve temizlik fiyat duygusunu söyle", "analyze_review"),
    ("Müşteri yorumu analizi yap: personel ilgisizdi fiyatlar fahişti", "analyze_review"),
    ("Yorum duygu analizi: ortam ferah otopark geniş ama çay soğuktu", "analyze_review"),
    ("Şu tesis yorumunu değerlendirir misin, aile için iyi mi", "analyze_review"),
    ("ABSA puanlama: tuvalet tertemizdi ancak hesap çok pahalı geldi", "analyze_review"),
    ("Restoran hakkında yazılan şu yorum olumlu mu olumsuz mu analiz et", "analyze_review"),
    ("Yorumu çöz: manzara harika ama servis çok yavaştı", "analyze_review"),
    # detect_road
    ("Dashcam fotoğrafını tara, çukur ve çatlak tespiti yap", "detect_road"),
    ("Ön kamera görüntüsünde YOLO ile yol hasarı ve hız levhası algıla", "detect_road"),
    ("Yol fotoğrafındaki çukurları ve RDI hasar indeksini analiz et", "detect_road"),
    ("Bolu dağı dashcam sahnesine bak, trafik işaretlerini tespit et", "detect_road"),
    ("Kameradan gelen asfalt çatlağı görüntüsünü tarayıp risk çıkar", "detect_road"),
    ("Toroslar yol fotoğrafını incele, çukur ve hız sınırı var mı", "detect_road"),
    ("YOLO nesne tespiti ile yol yüzeyindeki bozulmaları bul", "detect_road"),
    ("Dashcam karesini değerlendir, yuvarlanma direnci etkisini hesapla", "detect_road"),
    ("Asfalt hasar tespiti başlat, ön kamera görüntüsünü analiz et", "detect_road"),
    ("Trafik levhası ve çukur tespiti için görüntü taraması yap", "detect_road"),
    # out_of_domain
    ("Yarın İstanbul'da yağmur yağacak mı hava durumu tahmini ver", "out_of_domain"),
    ("Bugün dolar ve euro kuru kaç TL oldu", "out_of_domain"),
    ("Bana pratik bir mercimek çorbası tarifi yazar mısın", "out_of_domain"),
    ("Galatasaray Fenerbahçe derbisi saat kaçta başlıyor", "out_of_domain"),
    ("Python ile hızlı sıralama algoritması kodu yaz", "out_of_domain"),
    ("Borsa İstanbul endeksi bugün yüzde kaç yükseldi", "out_of_domain"),
    ("Akşam izlemek için güzel bir bilim kurgu filmi öner", "out_of_domain"),
    ("256 çarpı 18 kaç eder matematik işlemi yap", "out_of_domain"),
    ("İngilizce özgeçmiş hazırlamak için ipuçları verir misin", "out_of_domain"),
    ("Altın fiyatları bu hafta ne kadar arttı", "out_of_domain"),
    ("Başım çok ağrıyor hangi ilacı içmeliyim", "out_of_domain"),
    ("Bana kısa bir aşk şiiri yazar mısın", "out_of_domain"),
    ("Cumhuriyet ne zaman ilan edildi tarih bilgisi ver", "out_of_domain"),
    ("Spotify en çok dinlenen Türkçe şarkılar listesi nedir", "out_of_domain"),
    ("Merhaba nasılsın iyi günler", "out_of_domain"),
    ("Selam ne haber günaydın", "out_of_domain"),
    ("Teşekkür ederim sağ ol", "out_of_domain"),
    ("Sen kimsin adın ne", "out_of_domain"),
]


class NeuralIntentClassifier:
    """Saf NumPy Türkçe Alt-Kelime (Char 3–4 + Word TF-IDF) Sinir Ağı (64 ReLU → 5 Softmax)."""

    name = "neural-subword-mlp-nlu"

    def __init__(self, hidden: int = 64, max_features: int = 2500, epochs: int = 90, lr: float = 0.03, l2: float = 1e-3, seed: int = 42):
        self.hidden = int(hidden)
        self.max_features = int(max_features)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.b2_: np.ndarray | None = None

    @staticmethod
    def _tokens(text: str) -> list[str]:
        low = tr_lower(str(text or ""))
        asc = low.translate(_TR_ASCII)
        words = _WORD_RE.findall(low)
        words_asc = _WORD_RE.findall(asc)
        feats: list[str] = []
        for w in words:
            if len(w) >= 2:
                feats.append("w:" + w)
        for w in words_asc:
            if len(w) >= 2:
                feats.append("wa:" + w)
            if len(w) >= 3:
                pad = f"<{w}>"
                for n in (3, 4):
                    for i in range(len(pad) - n + 1):
                        feats.append("c:" + pad[i: i + n])
        for i in range(len(words_asc) - 1):
            feats.append(f"b:{words_asc[i]}_{words_asc[i + 1]}")
        return feats

    def _vectorize(self, texts: list[str], fit_vocab: bool = False) -> np.ndarray:
        docs = [self._tokens(t) for t in texts]
        n = len(docs)
        if fit_vocab:
            df_c: Counter[str] = Counter()
            for toks in docs:
                for tok in set(toks):
                    df_c[tok] += 1
            kept = [tok for tok, _ in df_c.most_common(self.max_features)]
            self.vocab_ = {tok: i for i, tok in enumerate(kept)}
            self.idf_ = np.array([math.log((1.0 + n) / (1.0 + df_c[tok])) + 1.0 for tok in kept], dtype=np.float32)

        d = len(self.vocab_)
        X = np.zeros((n, d), dtype=np.float32)
        if d == 0:
            return X
        for i, toks in enumerate(docs):
            tf: Counter[int] = Counter()
            for tok in toks:
                j = self.vocab_.get(tok)
                if j is not None:
                    tf[j] += 1
            if tf:
                for j, c in tf.items():
                    X[i, j] = (1.0 + math.log(c)) * self.idf_[j]
                nm = float(np.linalg.norm(X[i]))
                if nm > 1e-9:
                    X[i] /= nm
        return X

    def fit(self, texts: list[str], labels: list[str]) -> "NeuralIntentClassifier":
        X = self._vectorize(texts, fit_vocab=True)
        y = np.array([_INTENT_TO_IDX[lbl] for lbl in labels], dtype=np.int64)
        n, d = X.shape
        k = len(INTENTS)
        rng = np.random.default_rng(self.seed)

        W1 = rng.normal(0.0, math.sqrt(2.0 / max(1, d)), size=(d, self.hidden)).astype(np.float32)
        b1 = np.zeros(self.hidden, dtype=np.float32)
        W2 = rng.normal(0.0, math.sqrt(2.0 / self.hidden), size=(self.hidden, k)).astype(np.float32)
        b2 = np.zeros(k, dtype=np.float32)
        params = [W1, b1, W2, b2]
        m_opt = [np.zeros_like(p) for p in params]
        v_opt = [np.zeros_like(p) for p in params]
        Y_oh = np.eye(k, dtype=np.float32)[y]

        counts = np.bincount(y, minlength=k).astype(np.float32)
        cls_w = n / np.maximum(1.0, k * counts)
        sw = (cls_w[y] / float(np.mean(cls_w[y])))[:, None]

        step = 0
        for _ in range(self.epochs):
            z1 = X @ params[0] + params[1]
            a1 = np.maximum(0.0, z1)
            logits = a1 @ params[2] + params[3]
            sh = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(sh)
            probs = ex / np.sum(ex, axis=1, keepdims=True)
            dlog = sw * (probs - Y_oh) / n

            gW2 = a1.T @ dlog + self.l2 * params[2]
            gb2 = np.sum(dlog, axis=0)
            da1 = dlog @ params[2].T
            dz1 = da1 * (z1 > 0.0)
            gW1 = X.T @ dz1 + self.l2 * params[0]
            gb1 = np.sum(dz1, axis=0)
            grads = [gW1, gb1, gW2, gb2]

            step += 1
            for i in range(4):
                m_opt[i] = 0.9 * m_opt[i] + 0.1 * grads[i]
                v_opt[i] = 0.999 * v_opt[i] + 0.001 * (grads[i] ** 2)
                mh = m_opt[i] / (1.0 - 0.9 ** step)
                vh = v_opt[i] / (1.0 - 0.999 ** step)
                params[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)

        self.W1_, self.b1_, self.W2_, self.b2_ = params
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        X = self._vectorize(texts, fit_vocab=False)
        a1 = np.maximum(0.0, X @ self.W1_ + self.b1_)
        logits = a1 @ self.W2_ + self.b2_
        sh = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(sh)
        return ex / np.sum(ex, axis=1, keepdims=True)

    def predict_one(self, text: str) -> tuple[str, float, dict[str, float]]:
        probs = self.predict_proba([text])[0]
        idx = int(np.argmax(probs))
        return INTENTS[idx], float(probs[idx]), {INTENTS[i]: round(float(probs[i]), 4) for i in range(len(INTENTS))}


_DEFAULT_NEURAL_CLF: NeuralIntentClassifier | None = None


def get_default_intent_classifier() -> NeuralIntentClassifier:
    global _DEFAULT_NEURAL_CLF
    if _DEFAULT_NEURAL_CLF is None:
        texts = [t for t, _ in _INTENT_TRAIN_SEEDS]
        labels = [y for _, y in _INTENT_TRAIN_SEEDS]
        # Gerçek Türkçe Smart Tourism yorumlarından dengeli örneklerle analyze_review eğitimini zenginleştir
        try:
            import csv
            from pathlib import Path
            csv_path = Path(__file__).resolve().parents[1] / "data" / "nlp" / "smart_tourism_absa_1500.csv"
            if csv_path.exists():
                with csv_path.open("r", encoding="utf-8", newline="") as f:
                    for idx, row in enumerate(csv.DictReader(f)):
                        if idx >= 12:
                            break
                        snippet = str(row.get("text", "")).strip()[:140]
                        if snippet:
                            texts.append(f"Şu yorumu analiz et: {snippet}")
                            labels.append("analyze_review")
        except Exception:  # noqa: BLE001
            pass
        _DEFAULT_NEURAL_CLF = NeuralIntentClassifier().fit(texts, labels)
    return _DEFAULT_NEURAL_CLF


@dataclass(frozen=True)
class NLUResult:
    query: str
    intent: str
    slots: dict[str, Any]
    extracted_keys: tuple[str, ...]
    confidence: float
    reply: str
    review_text: str | None = None
    sample_scene: str | None = None
    engine: str = "neuro-symbolic-hybrid"
    needs_clarification: bool = False
    clarification_question: str | None = None
    intent_probs: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "slots": dict(self.slots),
            "extracted_keys": list(self.extracted_keys),
            "slot_labels": {k: SLOT_LABELS_TR.get(k, k) for k in self.extracted_keys},
            "confidence": round(self.confidence, 3),
            "reply": self.reply,
            "review_text": self.review_text,
            "sample_scene": self.sample_scene,
            "engine": self.engine,
            "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "intent_probs": self.intent_probs or {},
        }


def _detect_intent_regex(low: str) -> tuple[str, float]:
    """Saf kural/regex tabanlı eski baz çizgi (ablasyon için korunur)."""
    if any(k in low for k in ("yorum analiz", "yorumu analiz", "duygu analiz", "absa", "yorum:")) or (
        "yorum" in low and any(k in low for k in ("analiz", "puanla", "değerlendir", "degerlendir"))
    ):
        return "analyze_review", 0.94
    if any(k in low for k in ("ne olurdu", "what if", "what-if", "karşı olgu", "karsi olgu", "olsaydı", "olsaydi", "neden seçildi", "neden secildi", "açıkla", "acikla")):
        return "what_if", 0.92
    if any(k in low for k in ("fotoğraf", "fotograf", "dashcam", "yolo", "kamera")) and any(
        k in low for k in ("tara", "tespit", "analiz", "bak", "algıla", "algila")
    ):
        return "detect_road", 0.90
    return "plan_trip", 0.85


def _strip_tr_city_suffix(tok: str) -> list[str]:
    """Türkçe yönelme/ayrılma/bulunma eklerini soyarak aday şehir gövdelerini döndürür."""
    cands = [tok]
    for suf in _CITY_SUFFIXES:
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            cands.append(tok[: -len(suf)])
    return cands


def _extract_cities(low: str, fuzzy: bool = True) -> list[str]:
    """Metinden 81 Türkiye ilini sırayla çıkarır (`fuzzy=True` ile yazım hatalarını da yakalar)."""
    tokens = _WORD_RE.findall(low)
    found: list[str] = []
    # Önce kesin ve ek-soymalı eşleşmeler
    for tok in tokens:
        asc = tok.translate(_TR_ASCII)
        if tok in _STOPWORDS_CITY or asc in _STOPWORDS_CITY or len(tok) < 3:
            continue
        matched = None
        for cand in _strip_tr_city_suffix(tok) + _strip_tr_city_suffix(asc):
            if cand in _CITY_NORM_MAP:
                matched = _CITY_NORM_MAP[cand]
                break
        if matched is None and fuzzy and len(asc) >= 5:
            # Yazım hatası (ör. 'istanbldan', 'ankarya', 'eskisehrden', 'samsna') için bulanık eşleme
            for cand in _strip_tr_city_suffix(asc):
                if len(cand) < 5 or cand in _STOPWORDS_CITY:
                    continue
                close = difflib.get_close_matches(cand, _CITY_KEYS, n=1, cutoff=0.82)
                if close:
                    matched = _CITY_NORM_MAP[close[0]]
                    break
        if matched and matched not in found:
            found.append(matched)
    return found


_ORDERED_CORRIDORS: dict[tuple[str, str], str] = {
    ("İstanbul", "Ankara"): "istanbul-ankara",
    ("İstanbul", "İzmir"): "istanbul-izmir",
    ("Ankara", "Antalya"): "ankara-antalya",
    ("Bursa", "Ankara"): "bursa-ankara",
}


def _extract_corridor_and_cities(low: str, fuzzy: bool = True) -> tuple[str | None, str | None, str | None]:
    cities = _extract_cities(low, fuzzy=fuzzy)
    if len(cities) >= 2:
        orig, dest = cities[0], cities[1]
        if (orig, dest) in _ORDERED_CORRIDORS:
            return _ORDERED_CORRIDORS[(orig, dest)], orig, dest
        return None, orig, dest
    if len(cities) == 1:
        c = cities[0]
        if c == "Antalya":
            return "ankara-antalya", "Ankara", "Antalya"
        if c == "İzmir":
            return "istanbul-izmir", "İstanbul", "İzmir"
        if c == "Bursa":
            return "bursa-ankara", "Bursa", "Ankara"
        return None, None, c
    return None, None, None


def _extract_vehicle(low: str) -> str | None:
    asc = low.translate(_TR_ASCII)
    if "togg" in asc or "t10x" in asc:
        if any(k in asc for k in ("v1", "standart", "52")):
            return "togg_t10x_v1"
        return "togg_t10x_v2"
    if "tesla" in asc or "model y" in asc:
        if any(k in asc for k in ("long", "uzun", "lr", "awd", "75")):
            return "tesla_model_y_lr"
        return "tesla_model_y_rwd"
    if "byd" in asc or "atto" in asc:
        return "byd_atto3"
    if "megane" in asc or "renault" in asc:
        return "renault_megane_etech"
    if "ioniq" in asc or "hyundai" in asc:
        return "hyundai_ioniq5_lr"
    if "volvo" in asc or "ex30" in asc:
        return "volvo_ex30_er"
    if "mg4" in asc or "mg 4" in asc:
        return "mg4_comfort"
    if any(k in asc for k in ("kompakt", "kucuk arac", "50 kwh", "sehir araci")):
        return "kompakt"
    if any(k in asc for k in ("uzun menzil", "buyuk batarya", "85 kwh", "suv", "uzun")):
        return "uzun"
    if any(k in asc for k in ("orta", "72 kwh", "sedan")):
        return "orta"
    return None


def _extract_soc(low: str) -> float | None:
    if any(k in low for k in ("tam dolu", "full şarj", "full sarj", "yüzde yüz", "yuzde yuz")):
        return 100.0
    for rx in _SOC_PATTERNS:
        m = rx.search(low)
        if m:
            val = float(m.group(1))
            if 5.0 <= val <= 100.0:
                return val
    return None


def _extract_hour(low: str) -> float | None:
    m = _TIME_COLON.search(low)
    if m:
        return round(int(m.group(1)) + int(m.group(2)) / 60.0, 2)
    m2 = _TIME_WORD.search(low)
    if m2:
        word, h = m2.group(1), int(m2.group(2))
        if word in ("akşam", "aksam") and 1 <= h <= 11:
            h += 12
        elif word == "gece" and 1 <= h <= 5:
            pass
        elif word == "gece" and 8 <= h <= 11:
            h += 12
        if 0 <= h <= 23:
            return float(h)
    if "sabah" in low:
        return 8.0
    if any(k in low for k in ("öğlen", "oglen", "öğle", "ogle")):
        return 12.5
    if any(k in low for k in ("akşam", "aksam")):
        return 18.0
    if "gece" in low:
        return 22.5
    return None


def _extract_month(low: str) -> int | None:
    for word, m in MONTH_MAP.items():
        if re.search(rf"\b{re.escape(word)}", low):
            return m
    return None


def _extract_mode(low: str) -> str | None:
    asc = low.translate(_TR_ASCII)
    if any(k in asc for k in ("mola kalite", "konfor", "keyifli mola", "iyi mola", "rahat mola")):
        return "comfort"
    if any(k in asc for k in ("en hizli", "acele", "cabuk", "hizlica", "vakit kaybetme")):
        return "fastest"
    if any(k in asc for k in ("en ucuz", "ekonomik", "tasarruf", "dusuk maliyet", "ucuz", "hesapli")):
        return "cheapest"
    if any(k in asc for k in ("en yesil", "yesil", "karbon", "co2", "cevreci", "doga dostu")):
        return "greenest"
    if any(k in asc for k in ("dayanikli", "yedek", "guvenli", "yolda kalma", "risksiz")):
        return "robust"
    if "dengeli" in asc:
        return "balanced"
    return None


def _extract_break_profile(low: str) -> str | None:
    asc = low.translate(_TR_ASCII)
    if any(k in asc for k in ("aile", "cocuk", "bebek", "coluk")):
        return "aile"
    if any(k in asc for k in ("turistik", "manzara", "gezi", "doga", "muze")):
        return "turistik"
    if any(k in asc for k in ("yemek", "kahve", "lokanta", "restoran", "kafe", "kahvalti", "karnimiz")):
        return "yemek_kahve"
    if any(k in asc for k in ("hizli mola", "kisa mola", "durmadan", "oyalanmadan")):
        return "hizli_mola"
    return None


def _extract_waiting_model(low: str) -> str | None:
    asc = low.translate(_TR_ASCII)
    if any(k in asc for k in ("sinir agi", "lstm", "mlp", "derin")):
        return "ml_nn"
    if any(k in asc for k in ("gbdt", "xgboost", "ml bekleme", "makine ogrenmesi", "yapay zeka bekleme")):
        return "ml_gbdt"
    if "sentetik" in asc:
        return "synthetic"
    return None


def _extract_road(low: str) -> tuple[float | None, float | None, str | None]:
    asc = low.translate(_TR_ASCII)
    rdi = None
    scene = None
    if any(k in asc for k in ("agir cukur", "cok bozuk", "toros", "cubukbeli", "berbat yol")):
        rdi, scene = 0.75, "toros_potholes"
    elif any(k in asc for k in ("bozuk yol", "cukur", "catlak", "bolu", "yol calismasi", "hasarli yol")):
        rdi, scene = 0.45, "bolu_cracks"
    elif any(k in asc for k in ("temiz yol", "temiz asfalt", "duzgun yol")):
        rdi, scene = 0.0, "clean_highway"
    speed = None
    m = _SPEED_RE.search(low)
    if m:
        val = float(m.group(1))
        if 30.0 <= val <= 130.0:
            speed = val
    return rdi, speed, scene


def parse_turkish_query(
    query: str,
    defaults: dict[str, Any] | None = None,
    engine: str = "hybrid",
    classifier: NeuralIntentClassifier | None = None,
) -> NLUResult:
    """Serbest Türkçe sorguyu nöro-sembolik katmanla niyet + doğrulanmış kısıtlara ayrıştırır.

    `engine`: `'hybrid'` (varsayılan: Sinirsel MLP + Sembolik Guardrail) | `'neural'` | `'regex'`.
    """
    text = str(query or "").strip()
    if not text:
        raise ValueError("Sorgu metni boş olamaz.")
    low = tr_lower(text)
    use_fuzzy = engine == "hybrid"

    # 1) Slot çıkarımı (81 il, 12 gerçek EV, SoC, saat, ay, mod, mola, bekleme, yol hasarı)
    extracted: dict[str, Any] = {}
    corridor, orig_city, dest_city = _extract_corridor_and_cities(low, fuzzy=use_fuzzy)
    if corridor:
        extracted["scenario"] = corridor
    if orig_city and dest_city and not corridor:
        extracted["origin_city"] = orig_city
        extracted["dest_city"] = dest_city
    veh = _extract_vehicle(low)
    if veh:
        extracted["vehicle"] = veh
    soc = _extract_soc(low)
    if soc is not None:
        extracted["soc"] = max(20.0, min(100.0, soc))
    hr = _extract_hour(low)
    if hr is not None:
        extracted["departure_hour"] = hr
    mon = _extract_month(low)
    if mon is not None:
        extracted["month"] = mon
    mode = _extract_mode(low)
    if mode:
        extracted["mode"] = mode
    bprof = _extract_break_profile(low)
    if bprof:
        extracted["break_profile"] = bprof
    wmod = _extract_waiting_model(low)
    if wmod:
        extracted["waiting_model"] = wmod
    rdi, speed, scene = _extract_road(low)
    if rdi is not None:
        extracted["road_rdi"] = rdi
    if speed is not None:
        extracted["speed_limit_kmh"] = speed

    # 2) Niyet Sınıflandırma (Regex-Only vs Neural-Only vs Neuro-Symbolic Hybrid)
    intent_probs: dict[str, float] = {}
    if engine == "regex":
        intent, base_conf = _detect_intent_regex(low)
        eng_label = "regex-only-baseline"
    else:
        clf = classifier or get_default_intent_classifier()
        n_intent, n_conf, intent_probs = clf.predict_one(text)
        if engine == "neural":
            intent, base_conf = n_intent, n_conf
            eng_label = clf.name
        else:
            # Nöro-Sembolik Birleştirme: yüksek güvenli sembolik ipuçları + sinirsel OOD & niyet
            r_intent, r_conf = _detect_intent_regex(low)
            asc = low.translate(_TR_ASCII)
            has_domain_slots = bool(extracted)
            if r_intent in ("analyze_review", "what_if", "detect_road") and r_conf >= 0.90:
                intent = r_intent
                base_conf = max(n_conf, 0.90)
            elif n_intent == "out_of_domain" and (n_conf >= 0.45 or not has_domain_slots):
                # Alan dışı sorguda yalnızca şehir adı geçse bile ("yarın İstanbul'da hava nasıl") OOD koru
                ev_domain_words = ("sarj", "rota", "batarya", "arac", "istasyon", "mola", "yolculuk", "gid", "cik", "togg", "tesla", "kwh", "soc", "cukur", "yolo", "yorum", "absa", "olurdu", "bekleme")
                if not any(w in asc for w in ev_domain_words):
                    intent, base_conf = "out_of_domain", max(n_conf, 0.72)
                else:
                    intent, base_conf = "plan_trip", max(0.70, intent_probs.get("plan_trip", 0.5))
            else:
                intent, base_conf = n_intent, n_conf
            eng_label = "neuro-symbolic-hybrid"

    # 3) Kapsam dışı (OOD) güvenli reddetme guardrail'i — asla uydurma rota döndürmez
    if intent == "out_of_domain":
        return NLUResult(
            query=text,
            intent="out_of_domain",
            slots=dict(defaults or {}),
            extracted_keys=(),
            confidence=min(0.99, base_conf),
            reply=(
                "Bu istek YolEnerji EV seyahat platformunun kapsamı dışında görünüyor. "
                "Size 81 ilde EV şarj rotası planlama, 'Ne Olurdu?' (What-If) analizi, "
                "Türkçe tesis yorumu ABSA puanlama veya dashcam yol hasarı tespiti konularında yardımcı olabilirim."
            ),
            engine=eng_label,
            intent_probs=intent_probs,
        )

    review_text = None
    if intent == "analyze_review":
        review_text = text.split(":", 1)[1].strip() if ":" in text else text

    # 4) Çok-turlu bağlam birleştirme ve belirsizlik denetimi
    merged = dict(defaults or {})
    merged.update(extracted)
    keys = tuple(extracted.keys())
    needs_clarif = False
    clarif_q = None
    if intent == "plan_trip" and not any(k in merged for k in ("scenario", "origin_city", "dest_city")):
        needs_clarif = True
        clarif_q = "Hangi şehirden hangi şehre gitmek istersiniz? (Örn: İstanbul'dan Samsun'a veya Ankara'dan Antalya'ya)"

    # Açıklayıcı Türkçe onay mesajı
    if intent == "analyze_review":
        reply = "Türkçe yorum ABSA analizine yönlendirildi (5 mola boyutu değerlendiriliyor)."
    elif intent == "detect_road":
        reply = f"Dashcam yol algılama sahnesi ({scene or 'bolu_cracks'}) çalıştırılıyor."
    else:
        summary_bits = []
        if "scenario" in extracted:
            summary_bits.append(f"koridor={extracted['scenario']}")
        elif "origin_city" in extracted and "dest_city" in extracted:
            summary_bits.append(f"rota={extracted['origin_city']}→{extracted['dest_city']}")
        if "vehicle" in extracted:
            summary_bits.append(f"araç={extracted['vehicle']}")
        if "soc" in extracted:
            summary_bits.append(f"SoC=%{int(extracted['soc'])}")
        if "departure_hour" in extracted:
            h = extracted["departure_hour"]
            summary_bits.append(f"kalkış={int(h):02d}:{int(round((h - int(h)) * 60)):02d}")
        if "month" in extracted:
            summary_bits.append(f"ay={extracted['month']}")
        if "mode" in extracted:
            summary_bits.append(f"mod={extracted['mode']}")
        if "break_profile" in extracted:
            summary_bits.append(f"mola={extracted['break_profile']}")
        if "waiting_model" in extracted:
            summary_bits.append(f"bekleme={extracted['waiting_model']}")
        if "road_rdi" in extracted:
            summary_bits.append(f"RDI=%{int(round(extracted['road_rdi'] * 100))}")
        verb = "Karşı-olgusal What-If analizi" if intent == "what_if" else "Rota ve mola planı"
        reply = (
            f"{verb} şu çıkarılan kısıtlarla çalıştırılıyor: {', '.join(summary_bits)}."
            if summary_bits else f"{verb} mevcut bağlam/varsayılan ayarlarla çalıştırılıyor."
        )
        if needs_clarif and clarif_q:
            reply += f" ({clarif_q})"

    conf = min(0.99, base_conf + 0.01 * min(4, len(keys)))
    return NLUResult(
        query=text,
        intent=intent,
        slots=merged,
        extracted_keys=keys,
        confidence=conf,
        reply=reply,
        review_text=review_text,
        sample_scene=scene,
        engine=eng_label,
        needs_clarification=needs_clarif,
        clarification_question=clarif_q,
        intent_probs=intent_probs,
    )


def tool_schema() -> dict[str, Any]:
    """Dış LLM ajanları (OpenAI/Gemini tool-calling) için doğrulanmış JSON araç şeması."""
    return {
        "name": "yolenerji_plan_trip",
        "description": "Türkiye 81 ilinde çok ölçütlü elektrikli araç şarj rotası, Türkçe ABSA mola önerisi ve yol riski planlar.",
        "parameters": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string", "enum": ["istanbul-ankara", "istanbul-izmir", "ankara-antalya", "bursa-ankara"]},
                "origin_city": {"type": "string", "description": "81 Türkiye ilinden başlangıç şehri"},
                "dest_city": {"type": "string", "description": "81 Türkiye ilinden varış şehri"},
                "vehicle": {"type": "string", "enum": [
                    "kompakt", "orta", "uzun", "togg_t10x_v1", "togg_t10x_v2",
                    "tesla_model_y_rwd", "tesla_model_y_lr", "byd_atto3",
                    "renault_megane_etech", "hyundai_ioniq5_lr", "volvo_ex30_er", "mg4_comfort",
                ]},
                "soc": {"type": "number", "minimum": 20, "maximum": 100},
                "departure_hour": {"type": "number", "minimum": 0, "maximum": 23.9},
                "month": {"type": "integer", "minimum": 1, "maximum": 12},
                "mode": {"type": "string", "enum": ["balanced", "comfort", "fastest", "cheapest", "greenest", "robust"]},
                "break_profile": {"type": "string", "enum": ["dengeli", "hizli_mola", "yemek_kahve", "aile", "turistik"]},
                "waiting_model": {"type": "string", "enum": ["synthetic", "ml_gbdt", "ml_nn"]},
                "road_rdi": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        },
    }
