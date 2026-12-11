"""Türkçe Özellik Bazlı Duygu Analizi (ABSA) motoru (v4 #23).

Şarj molası mekânlarına (kafe, restoran, dinlenme tesisi, park, AVM) ait Türkçe yorumları
5 mola boyutunda değerlendirir:
  1. `temizlik`       — tuvalet, hijyen, lavabo, bakım
  2. `yemek_kahve`    — kahve, çay, yemek, lezzet, tazelik
  3. `fiyat`          — fiyat, hesap, uygunluk, pahalılık
  4. `servis`         — personel, hız, ilgi, güler yüz
  5. `ortam_guvenlik` — otopark, güvenlik, aydınlatma, ferahlık, çocuk/aile uygunluğu

İki arka uç desteklenir:
  * `BERTurkABSA`: Hugging Face `transformers` ile önceden eğitilmiş Türkçe BERTurk modelleri
    (`Sengil/ABSA-Turkish-bert-based-small` veya `incidelen/bert-base-turkish-sentiment-analysis-cased`).
  * `LexiconABSA`: Ağır kütüphane gerektirmeyen, tümcecik (clause) ayırmalı, zıtlık bağlacı
    (`ama`, `fakat`, `ancak`), olumsuzluk (`değil`, `yok`, `hiç`) ve pekiştirici destekli Türkçe
    kural/sözlük tabanlı baz çizgi. CI testlerinde ve tezdeki BERTurk ablasyon kıyaslamasında kullanılır.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable

ASPECTS = ("temizlik", "yemek_kahve", "fiyat", "servis", "ortam_guvenlik")

ASPECT_LABELS_TR = {
    "temizlik": "Temizlik & Hijyen",
    "yemek_kahve": "Yemek & Kahve",
    "fiyat": "Fiyat & Değer",
    "servis": "Servis & Hız",
    "ortam_guvenlik": "Ortam & Güvenlik",
}

ASPECT_QUERIES_TR = {
    "temizlik": "temizlik tuvalet hijyen",
    "yemek_kahve": "yemek kahve lezzet",
    "fiyat": "fiyat hesap ücret",
    "servis": "servis personel hız",
    "ortam_guvenlik": "ortam otopark güvenlik",
}

# Türkçe eklemeli yapıya uygun kök/gövde anahtar kelimeleri
ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "temizlik": ("temiz", "hijyen", "tuvalet", "lavabo", "wc", "kirli", "pis", "bakım", "bakimsiz", "koku", "leke"),
    "yemek_kahve": (
        "kahve", "çay", "cay", "yemek", "lezzet", "tatlı", "tatli", "tost", "börek", "borek",
        "çorba", "corba", "köfte", "kofte", "ızgara", "izgara", "porsiyon", "taze", "bayat",
        "soğuk", "soguk", "sıcak", "sicak", "kahvaltı", "kahvalti", "menü", "menu", "lokanta", "restoran",
    ),
    "fiyat": ("fiyat", "pahalı", "pahali", "ucuz", "uygun", "makul", "hesap", "ücret", "ucret", "fahiş", "fahis", "ekonomik", "ücretsiz", "ucretsiz"),
    "servis": ("servis", "personel", "çalışan", "calisan", "garson", "ilgili", "ilgisiz", "kaba", "güler", "guler", "hızlı", "hizli", "yavaş", "yavas", "beklet", "pratik"),
    "ortam_guvenlik": (
        "ortam", "güven", "guven", "otopark", "ferah", "aydın", "aydin", "karanlık", "karanlik",
        "çocuk", "cocuk", "aile", "manzara", "park", "kalabalık", "kalabalik", "sakin", "rahat",
        "modern", "geniş", "genis", "dar", "keyifli", "yürüyüş", "yuruyus", "açık alan", "acik alan",
    ),
}

POS_STEMS: dict[str, float] = {
    "temiz": 1.0, "tertemiz": 1.3, "hijyenik": 1.0, "bakımlı": 0.9, "bakimli": 0.9,
    "güzel": 1.0, "guzel": 1.0, "harika": 1.3, "mükemmel": 1.3, "mukemmel": 1.3, "muhteşem": 1.3, "muhtesem": 1.3,
    "lezzetli": 1.2, "taze": 0.9, "doyurucu": 1.0, "sıcak": 0.6, "sicak": 0.6, "iyi": 0.9,
    "uygun": 0.9, "makul": 0.9, "ucuz": 1.0, "ekonomik": 0.9, "ücretsiz": 1.0, "ucretsiz": 1.0,
    "hızlı": 1.0, "hizli": 1.0, "pratik": 0.8, "ilgili": 1.0, "güler": 1.1, "guler": 1.1, "kibar": 1.0,
    "ferah": 1.0, "güvenli": 1.1, "guvenli": 1.1, "aydınlık": 0.8, "aydinlik": 0.8, "geniş": 0.8, "genis": 0.8,
    "rahat": 0.9, "sakin": 0.8, "modern": 0.8, "keyifli": 1.0, "ideal": 1.0, "memnun": 1.1,
    "dostu": 0.9, "başarılı": 1.1, "basarili": 1.1, "beğen": 1.0, "begen": 1.0, "öneri": 0.9, "tavsiye": 1.0,
    "nefes": 0.7, "çeşitli": 0.7, "cesitli": 0.7, "uğranmalı": 1.0, "ugranmali": 1.0,
}

NEG_STEMS: dict[str, float] = {
    "kirli": 1.2, "pis": 1.3, "bakımsız": 1.1, "bakimsiz": 1.1, "berbat": 1.4, "rezalet": 1.4,
    "kötü": 1.1, "kotu": 1.1, "bayat": 1.1, "soğuk": 0.8, "soguk": 0.8, "lezzetsiz": 1.2, "tatsız": 1.0,
    "pahalı": 1.1, "pahali": 1.1, "fahiş": 1.4, "fahis": 1.4, "kazık": 1.4, "kazik": 1.4,
    "yavaş": 1.0, "yavas": 1.0, "ilgisiz": 1.1, "kaba": 1.2, "beklet": 0.9, "gecik": 0.8,
    "karanlık": 1.0, "karanlik": 1.0, "güvensiz": 1.3, "guvensiz": 1.3, "dar": 0.7,
    "kalabalık": 0.6, "kalabalik": 0.6, "gürültü": 0.8, "gurultu": 0.8, "sıkışık": 0.9,
    "vasat": 0.7, "yetersiz": 1.0, "eksik": 0.7, "sorun": 0.8, "pişman": 1.2, "pisman": 1.2,
    "koku": 0.9, "leke": 0.9,
}

INTENSIFIERS = {"çok", "cok", "aşırı", "asiri", "gayet", "oldukça", "oldukca", "fazlasıyla", "kesinlikle", "son derece", "gerçekten"}
DAMPENERS = {"biraz", "az", "kısmen", "kismen", "hafif"}
NEGATIONS = {"değil", "degil", "yok", "hiç", "hic", "olmamış", "olmamis", "kalmadık", "kalmadik", "hissettirmedi", "etmem", "beğenmedim", "begenmedim", "yetmez"}

_CLAUSE_SPLIT = re.compile(r"[.!?;,]+|\b(?:ama|fakat|ancak|lakin|yalnız|yalniz|fakat|oysa|rağmen|ragmen)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zçğıöşü]+", re.IGNORECASE)


def tr_lower(text: str) -> str:
    """Türkçe İ/I uyumlu küçük harf dönüşümü."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _polarity_label(score: float) -> str:
    if score >= 0.58:
        return "positive"
    if score <= 0.42:
        return "negative"
    return "neutral"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


@dataclass(frozen=True)
class AspectSentiment:
    aspect: str
    score: float       # [0.0, 1.0], 0.5 = nötr
    polarity: str      # positive | neutral | negative
    mentioned: bool
    confidence: float


@dataclass(frozen=True)
class ReviewAnalysis:
    text: str
    overall_score: float
    overall_polarity: str
    aspects: dict[str, AspectSentiment]
    backend: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "overall_score": round(self.overall_score, 3),
            "overall_polarity": self.overall_polarity,
            "backend": self.backend,
            "aspects": {
                k: {
                    "label": ASPECT_LABELS_TR[k],
                    "score": round(v.score, 3),
                    "polarity": v.polarity,
                    "mentioned": v.mentioned,
                    "confidence": round(v.confidence, 3),
                }
                for k, v in self.aspects.items()
            },
        }


class LexiconABSA:
    """Tümcecik (clause) ve olumsuzluk duyarlı Türkçe ABSA baz çizgisi (sıfır ağır bağımlılık)."""

    name = "lexicon-tr-absa"

    def _clause_sentiment(self, tokens: list[str]) -> tuple[float, float]:
        """Dönüş: (işaretli ham puan, kanıt gücü)."""
        if not tokens:
            return 0.0, 0.0
        raw = 0.0
        evidence = 0.0
        for i, tok in enumerate(tokens):
            weight = 0.0
            sign = 0.0
            for stem, val in POS_STEMS.items():
                if tok.startswith(stem):
                    weight = max(weight, val)
                    sign = 1.0
                    break
            if sign == 0.0:
                for stem, val in NEG_STEMS.items():
                    if tok.startswith(stem):
                        weight = max(weight, val)
                        sign = -1.0
                        break
            if sign == 0.0:
                continue

            # Öncesindeki pekiştirici / yumuşatıcı
            prev = tokens[i - 1] if i > 0 else ""
            if prev in INTENSIFIERS:
                weight *= 1.35
            elif prev in DAMPENERS:
                weight *= 0.65

            # Türkçe olumsuzluk sonradan gelir ("temiz değildi", "memnun kalmadık") veya "hiç ..."
            window = tokens[max(0, i - 2): min(len(tokens), i + 3)]
            negated = any(any(w.startswith(n) for n in NEGATIONS) for w in window)
            if negated:
                sign = -sign
                weight *= 1.1

            raw += sign * weight
            evidence += abs(weight)
        return raw, evidence

    def _clause_aspects(self, clause_low: str, tokens: list[str]) -> list[str]:
        found = []
        for aspect, kws in ASPECT_KEYWORDS.items():
            if any((" " in kw and kw in clause_low) or any(tok.startswith(kw) for tok in tokens) for kw in kws):
                found.append(aspect)
        return found

    def analyze(self, text: str) -> ReviewAnalysis:
        low = tr_lower(str(text or ""))
        clauses = [c.strip() for c in _CLAUSE_SPLIT.split(low) if c.strip()]
        acc = {a: [0.0, 0.0, False] for a in ASPECTS}  # [ham_puan, kanıt, bahsedildi_mi]
        total_raw, total_ev = 0.0, 0.0

        for clause in clauses:
            tokens = _TOKEN_RE.findall(clause)
            raw, ev = self._clause_sentiment(tokens)
            total_raw += raw
            total_ev += ev
            mentioned_aspects = self._clause_aspects(clause, tokens)
            for asp in mentioned_aspects:
                acc[asp][0] += raw
                acc[asp][1] += ev
                acc[asp][2] = True

        overall_score = _sigmoid(total_raw * 0.9) if total_ev > 0 else 0.5
        aspects: dict[str, AspectSentiment] = {}
        for asp in ASPECTS:
            raw, ev, mentioned = acc[asp]
            if mentioned and ev > 0:
                sc = _sigmoid(raw * 1.05)
                conf = min(0.95, 0.55 + 0.15 * ev)
            elif mentioned:
                sc = 0.5
                conf = 0.4
            else:
                sc = 0.5
                conf = 0.0
            aspects[asp] = AspectSentiment(asp, sc, _polarity_label(sc), mentioned, conf)

        return ReviewAnalysis(
            text=str(text),
            overall_score=overall_score,
            overall_polarity=_polarity_label(overall_score),
            aspects=aspects,
            backend=self.name,
        )

    def predict_aspect_polarity(self, text: str, aspect: str) -> tuple[str, float]:
        """Tek bir `(metin, boyut)` çifti için `(polarity, score)` tahmini (deney kıyaslaması için)."""
        res = self.analyze(text)
        if aspect in res.aspects and res.aspects[aspect].mentioned:
            a = res.aspects[aspect]
            return a.polarity, a.score
        return res.overall_polarity, res.overall_score


class BERTurkABSA:
    """Hugging Face `transformers` tabanlı Türkçe BERTurk ABSA arka ucu.

    Varsayılan model: `Sengil/ABSA-Turkish-bert-based-small` (ABSA için ince ayarlı BERTurk).
    Alternatif genel duygu modeli: `incidelen/bert-base-turkish-sentiment-analysis-cased`.
    """

    DEFAULT_MODEL = "Sengil/ABSA-Turkish-bert-based-small"

    def __init__(self, model_name: str | None = None, device: int = -1):
        try:
            from transformers import pipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "BERTurkABSA için 'transformers' ve 'torch' kurulu olmalıdır: pip install -r requirements-ai.txt"
            ) from exc
        self.model_name = model_name or self.DEFAULT_MODEL
        self.name = f"berturk:{self.model_name}"
        self._pipe = pipeline("text-classification", model=self.model_name, device=device, truncation=True)
        self._fallback = LexiconABSA()

    @staticmethod
    def _label_to_score(label: str, score: float) -> float:
        low = str(label).lower()
        if any(k in low for k in ("pos", "olumlu", "label_2")):
            return 0.5 + 0.5 * float(score)
        if any(k in low for k in ("neg", "olumsuz", "label_0")):
            return 0.5 - 0.5 * float(score)
        return 0.5

    def predict_aspect_polarity(self, text: str, aspect: str) -> tuple[str, float]:
        query = ASPECT_QUERIES_TR.get(aspect, aspect)
        pred = self._pipe({"text": str(text), "text_pair": query})
        if isinstance(pred, list):
            pred = pred[0]
        sc = self._label_to_score(pred["label"], pred["score"])
        return _polarity_label(sc), sc

    def analyze(self, text: str) -> ReviewAnalysis:
        lex = self._fallback.analyze(text)
        aspects: dict[str, AspectSentiment] = {}
        scores = []
        for asp in ASPECTS:
            if lex.aspects[asp].mentioned:
                pol, sc = self.predict_aspect_polarity(text, asp)
                aspects[asp] = AspectSentiment(asp, sc, pol, True, abs(sc - 0.5) * 2.0)
                scores.append(sc)
            else:
                aspects[asp] = AspectSentiment(asp, 0.5, "neutral", False, 0.0)
        if scores:
            overall = sum(scores) / len(scores)
        else:
            pred = self._pipe(str(text))
            if isinstance(pred, list):
                pred = pred[0]
            overall = self._label_to_score(pred["label"], pred["score"])
        return ReviewAnalysis(
            text=str(text),
            overall_score=overall,
            overall_polarity=_polarity_label(overall),
            aspects=aspects,
            backend=self.name,
        )


def get_absa_analyzer(backend: str = "lexicon", model_name: str | None = None):
    """ABSA analizcisi döndürür: `'lexicon'` | `'berturk'` | `'auto'`."""
    if backend == "lexicon":
        return LexiconABSA()
    if backend == "berturk":
        return BERTurkABSA(model_name=model_name)
    if backend == "auto":
        try:
            return BERTurkABSA(model_name=model_name)
        except Exception:  # noqa: BLE001
            return LexiconABSA()
    raise ValueError(f"Geçersiz ABSA arka ucu: {backend!r}")


def aggregate_poi_sentiment(reviews: Iterable[str], analyzer=None, prior_weight: float = 0.5) -> dict:
    """Bir mekânın tüm yorumlarını Bayesçi yumuşatmayla 5 boyutta ve genelde özetler.

    `prior_weight`: az yorumlu mekânların aşırı uç skor almasını önlemek için 0.5 nötr önsel ağırlığı.
    """
    analyzer = analyzer or LexiconABSA()
    revs = [r for r in reviews if str(r).strip()]
    if not revs:
        return {
            "overall_score": 0.5,
            "review_count": 0,
            "backend": analyzer.name,
            "aspects": {a: 0.5 for a in ASPECTS},
            "aspect_counts": {a: 0 for a in ASPECTS},
        }
    analyses = [analyzer.analyze(r) for r in revs]
    overall = (sum(a.overall_score for a in analyses) + 0.5 * prior_weight) / (len(analyses) + prior_weight)
    aspect_scores = {}
    aspect_counts = {}
    for asp in ASPECTS:
        vals = [a.aspects[asp].score for a in analyses if a.aspects[asp].mentioned]
        aspect_counts[asp] = len(vals)
        if vals:
            aspect_scores[asp] = (sum(vals) + 0.5 * prior_weight) / (len(vals) + prior_weight)
        else:
            aspect_scores[asp] = 0.5
    return {
        "overall_score": round(overall, 4),
        "review_count": len(analyses),
        "backend": analyzer.name,
        "aspects": {k: round(v, 4) for k, v in aspect_scores.items()},
        "aspect_counts": aspect_counts,
    }
