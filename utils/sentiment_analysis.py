"""
sentiment_analysis.py
----------------------
Wraps TextBlob to turn free-text patient feedback into sentiment
scores/labels that can be visualized in the dashboard.
"""

import pandas as pd
from textblob import TextBlob


def get_sentiment(text: str) -> tuple[float, float]:
    """Return (polarity, subjectivity) for a given piece of text.

    polarity: -1.0 (very negative) to 1.0 (very positive)
    subjectivity: 0.0 (very objective) to 1.0 (very subjective)
    """
    blob = TextBlob(str(text))
    return blob.sentiment.polarity, blob.sentiment.subjectivity


def label_sentiment(polarity: float) -> str:
    """Bucket a polarity score into a human-readable label."""
    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    return "Neutral"


def add_sentiment_columns(df: pd.DataFrame, text_col: str = "feedback") -> pd.DataFrame:
    """Add polarity, subjectivity, and sentiment_label columns to a dataframe."""
    df = df.copy()
    sentiments = df[text_col].apply(get_sentiment)
    df["polarity"] = sentiments.apply(lambda x: x[0])
    df["subjectivity"] = sentiments.apply(lambda x: x[1])
    df["sentiment_label"] = df["polarity"].apply(label_sentiment)
    return df
