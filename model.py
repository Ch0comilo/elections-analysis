"""
Builds the electoral model by aggregating analysed comments grouped by:
  - municipality
  - time period (week / month)

Output columns per group:
  n_posts               — volume of conversation
  avg_sentiment         — mean sentiment score [-1, +1]
  pct_positive          — share of positive comments
  pct_negative          — share of negative comments
  polarization_index    — std of sentiment scores (0 = uniform, high = divided)
  avg_engagement_rate   — mean engagement score [0, 1]
  top_narrative         — most frequent narrative label
  narrative_diversity   — number of distinct narratives
  top_candidate         — most mentioned candidate (excluding 'none')
  candidate_mentions    — number of comments that mention any candidate
"""

import pandas as pd


def build_candidate_model(df: pd.DataFrame, period: str = "W") -> pd.DataFrame:
    """
    Aggregate by candidate × municipality × period — the unit of analysis for
    the DL vote model.

    Only rows where a candidate is detected are included.
    Each row represents one candidate's digital presence in one city during one week.

    polarization_index = Var(sentiment_score) for that group:
        high variance → divided opinions about the candidate (truly polarizing figure)
        low variance  → consensus (either broadly liked or broadly disliked)
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["period"] = df["date"].dt.to_period(period).dt.start_time

    df = df[df["candidate"] != "none"]
    if df.empty:
        return pd.DataFrame()

    group_cols = ["candidate", "municipality", "period"]

    agg = df.groupby(group_cols).agg(
        n_mentions=("id", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        pct_positive=("sentiment", lambda s: (s == "POS").mean()),
        pct_negative=("sentiment", lambda s: (s == "NEG").mean()),
        polarization_index=("sentiment_score", "var"),
        avg_engagement_rate=("engagement_rate", "mean"),
        narrative_diversity=("narrative_label", "nunique"),
    ).reset_index()

    agg["avg_sentiment"]       = agg["avg_sentiment"].round(4)
    agg["pct_positive"]        = agg["pct_positive"].round(4)
    agg["pct_negative"]        = agg["pct_negative"].round(4)
    agg["polarization_index"]  = agg["polarization_index"].fillna(0).round(4)
    agg["avg_engagement_rate"] = agg["avg_engagement_rate"].round(4)

    return agg.sort_values(["period", "candidate", "municipality"]).reset_index(drop=True)


def build(df: pd.DataFrame, period: str = "W") -> pd.DataFrame:
    """
    Parameters
    ----------
    df      : analyzed comments DataFrame
    period  : 'W' for weekly, 'ME' for monthly (pandas offset alias)
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["period"] = df["date"].dt.to_period(period).dt.start_time

    group_cols = ["municipality", "period"]

    agg = df.groupby(group_cols).agg(
        n_posts=("id", "count"),
        avg_sentiment=("sentiment_score", "mean"),
        pct_positive=("sentiment", lambda s: (s == "POS").mean()),
        pct_negative=("sentiment", lambda s: (s == "NEG").mean()),
        polarization_index=("sentiment_score", "std"),
        avg_engagement_rate=("engagement_rate", "mean"),
        top_narrative=("narrative_label", lambda s: s.value_counts().idxmax()),
        narrative_diversity=("narrative_label", "nunique"),
        top_candidate=("candidate", lambda s: s[s != "none"].value_counts().idxmax() if (s != "none").any() else "none"),
        candidate_mentions=("candidate", lambda s: (s != "none").sum()),
    ).reset_index()

    agg["avg_sentiment"]       = agg["avg_sentiment"].round(4)
    agg["pct_positive"]        = agg["pct_positive"].round(4)
    agg["pct_negative"]        = agg["pct_negative"].round(4)
    agg["polarization_index"]  = agg["polarization_index"].fillna(0).round(4)
    agg["avg_engagement_rate"] = agg["avg_engagement_rate"].round(4)

    agg = agg.sort_values(["period", "municipality"]).reset_index(drop=True)
    return agg


def summary(model_df: pd.DataFrame) -> None:
    """Print a quick overview of the electoral model."""
    print(f"\n=== Electoral Model Summary ===")
    print(f"Periods              : {model_df['period'].nunique()}")
    print(f"Municipalities       : {model_df['municipality'].nunique()}")
    print(f"Total posts          : {model_df['n_posts'].sum()}")
    print(f"Total groups         : {len(model_df)}")
    print(f"\nTop 5 municipalities by post volume:")
    top = (
        model_df.groupby("municipality")["n_posts"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )
    print(top.to_string())
    print(f"\nOverall avg sentiment   : {model_df['avg_sentiment'].mean():.4f}")
    print(f"Overall polarization    : {model_df['polarization_index'].mean():.4f}")
    print(f"Most common narrative   : {model_df['top_narrative'].value_counts().idxmax()}")
    top_cand = model_df[model_df["top_candidate"] != "none"]["top_candidate"]
    if not top_cand.empty:
        print(f"Most mentioned candidate: {top_cand.value_counts().idxmax()}")
    print("================================\n")
