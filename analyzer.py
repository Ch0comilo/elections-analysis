"""
Builds four variables of interest from raw YouTube comments:

1. Sentiment       — pos/neg/neu + score [-1, +1] (pysentimiento, Spanish)
2. Engagement rate — normalized YouTube engagement score [0, 1]
3. Narrative       — dominant topic cluster (BERTopic)
4. Candidate       — most prominent 2026 candidate mentioned

Note: polarization_index is computed at the group (candidate × municipality × period)
level in model.py as Var(sentiment_score), not per comment.
"""

import re
import pandas as pd
from pysentimiento import create_analyzer
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

import config

# Lazy-load heavy models only when needed
_sentiment_model = None
_topic_model = None


def _get_sentiment_model():
    global _sentiment_model
    if _sentiment_model is None:
        print("  Loading Spanish sentiment model…")
        _sentiment_model = create_analyzer(task="sentiment", lang="es")
    return _sentiment_model


def _clean(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    return text.strip()


# ---------- 1. Sentiment ----------

def add_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    analyzer = _get_sentiment_model()
    print("  Running sentiment analysis…")
    results = [analyzer.predict(_clean(t)) for t in df["text"]]
    df["sentiment"] = [r.output for r in results]          # POS / NEG / NEU
    df["sentiment_score"] = [
        r.probas.get("POS", 0) - r.probas.get("NEG", 0)   # [-1, +1]
        for r in results
    ]
    return df


# ---------- 2. Engagement rate ----------

def add_engagement_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engagement rate = weighted sum of YouTube signals, normalised to [0, 1].
    Weights: likes × 1 + views × 0.001
    (views reflect the video's reach; likes reflect direct comment engagement)
    """
    likes = pd.to_numeric(df["likes"], errors="coerce").fillna(0)
    views = pd.to_numeric(df["views"], errors="coerce").fillna(0)
    raw = likes * 1 + views * 0.001
    max_val = raw.max()
    df["engagement_rate"] = (raw / max_val).round(4) if max_val > 0 else 0.0
    return df


# ---------- 3. Narratives (topic modelling) ----------

def add_narratives(df: pd.DataFrame, min_topic_size: int = 3) -> pd.DataFrame:
    global _topic_model
    print("  Running topic/narrative detection…")
    docs = [_clean(t) for t in df["text"]]

    vectorizer = CountVectorizer(stop_words=_spanish_stopwords())

    _topic_model = BERTopic(
        language="multilingual",
        vectorizer_model=vectorizer,
        min_topic_size=min_topic_size,
        verbose=False,
    )
    topics, _ = _topic_model.fit_transform(docs)
    topic_labels = _topic_model.get_topic_info()

    label_map = {}
    for _, row in topic_labels.iterrows():
        tid = row["Topic"]
        if tid == -1:
            label_map[tid] = "outlier"
        else:
            words = [w for w, _ in _topic_model.get_topic(tid)[:3]]
            label_map[tid] = "_".join(words)

    df["narrative_id"] = topics
    df["narrative_label"] = [label_map.get(t, "outlier") for t in topics]
    return df


def _spanish_stopwords() -> list[str]:
    return [
        "de", "la", "que", "el", "en", "y", "a", "los", "del", "se",
        "las", "un", "por", "con", "no", "una", "su", "para", "es",
        "al", "lo", "como", "más", "pero", "sus", "le", "ya", "o",
        "este", "sí", "porque", "esta", "entre", "cuando", "muy",
        "sin", "sobre", "también", "me", "hasta", "hay", "donde",
        "quien", "desde", "todo", "nos", "durante", "todos", "uno",
        "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos",
        "e", "esto", "mi", "antes", "algunos", "qué", "unos", "yo",
        "otro", "otras", "él", "tanto", "esa", "estos", "mucho", "quienes",
    ]


# ---------- 5. Municipality detection ----------

def add_municipality(df: pd.DataFrame) -> pd.DataFrame:
    pattern = "|".join(re.escape(m) for m in config.MUNICIPALITIES)
    regex = re.compile(pattern, re.IGNORECASE)

    def _find(text):
        matches = regex.findall(text)
        return matches[0].title() if matches else "unknown"

    df["municipality"] = df["text"].apply(_find)
    return df


# ---------- 6. Candidate detection ----------

def add_candidate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect the most prominent Colombia 2026 candidate mentioned in each comment.
    Returns the canonical candidate name or 'none' if no match is found.
    """
    def _find(text):
        text_lower = text.lower()
        for candidate, aliases in config.CANDIDATES.items():
            if any(alias in text_lower for alias in aliases):
                return candidate
        return "none"

    df["candidate"] = df["text"].apply(_find)
    return df


# ---------- Main entry ----------

def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_sentiment(df)
    df = add_engagement_rate(df)
    df = add_municipality(df)
    df = add_candidate(df)
    df = add_narratives(df)
    return df
