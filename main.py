"""
Electoral YouTube comment pipeline — main entry point.

Usage:
    python main.py              # collect + analyse + build model
    python main.py --analyze-only   # skip collection, re-analyse existing raw CSV
    python main.py --model-only     # skip collection & analysis, rebuild model only
    python main.py --period ME      # monthly model (default: W = weekly)
"""

import argparse
import os
import pandas as pd

import config
import collector
import analyzer
import model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--model-only", action="store_true")
    p.add_argument("--period", default="W", choices=["W", "ME"],
                   help="Aggregation period: W=weekly, ME=monthly")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs("data", exist_ok=True)

    # ── 1. Collect ──────────────────────────────────────────────────────────
    if not args.analyze_only and not args.model_only:
        print("\n[1/3] Collecting YouTube comments…")
        posts = collector.collect()
        collector.save_raw(posts)

    # ── 2. Analyse ──────────────────────────────────────────────────────────
    if not args.model_only:
        print("\n[2/3] Analysing comments…")
        if not os.path.exists(config.RAW_CSV):
            print(f"  ERROR: {config.RAW_CSV} not found. Run without --analyze-only first.")
            return

        raw_df = pd.read_csv(config.RAW_CSV)
        print(f"  Loaded {len(raw_df)} comments from {config.RAW_CSV}")

        # Deduplicate by comment id across runs
        raw_df = raw_df.drop_duplicates(subset=["id"])
        print(f"  {len(raw_df)} unique comments after deduplication")

        analyzed_df = analyzer.analyze(raw_df)
        analyzed_df.to_csv(config.ANALYZED_CSV, index=False)
        print(f"  Saved → {config.ANALYZED_CSV}")
    else:
        analyzed_df = pd.read_csv(config.ANALYZED_CSV)

    # ── 3. Build electoral model ─────────────────────────────────────────────
    print(f"\n[3/3] Building electoral model (period={args.period})…")
    model_df = model.build(analyzed_df, period=args.period)
    model_df.to_csv(config.MODEL_CSV, index=False)
    print(f"  Saved → {config.MODEL_CSV}")

    model.summary(model_df)


if __name__ == "__main__":
    main()
