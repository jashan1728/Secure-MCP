#!/usr/bin/env python3
"""
plot_generations.py
-------------------
Reads logs/generation_summary.json and produces a 4-panel improvement
chart showing how each metric changes across generations.

Usage:
    python plot_generations.py \
        --summary logs/generation_summary.json \
        --out     results/generation_improvement.png
"""

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np


ACCENT  = "#01696f"
BAD_COL = "#a12c7b"
ORANGE  = "#da7101"
BLUE    = "#006494"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="logs/generation_summary.json")
    ap.add_argument("--out",     default="results/generation_improvement.png")
    args = ap.parse_args()

    with open(args.summary) as f:
        data = json.load(f)

    gens        = [d["generation"]        for d in data]
    mim_breaks  = [d["mim_break_rate"]*100 for d in data]
    prob_risks  = [d["prob_risk_rate"]*100  for d in data]
    dec_fails   = [d["dec_fail_rate"]*100   for d in data]
    mim_ssims   = [d["mean_mim_ssim"]       for d in data]
    dec_ssims   = [d["mean_dec_ssim"]       for d in data]
    prob_avgs   = [d["mean_prob_avg"]       for d in data]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#f7f6f2")
    fig.suptitle("Adversarial Curriculum - Improvement over Generations",
                 fontsize=14, fontweight="bold", y=0.98)

    def _style(ax):
        ax.set_facecolor("#f9f8f5")
        ax.grid(axis="y", color="#ddd", linewidth=0.7, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(gens)
        ax.set_xlabel("Generation", fontsize=9)

    # Panel 1: Break/risk/fail rates
    ax = axes[0, 0]
    ax.plot(gens, mim_breaks,  "o-", color=BAD_COL,  lw=2, label="Mimicus break rate")
    ax.plot(gens, prob_risks,  "s-", color=ORANGE,   lw=2, label="Probator risk rate")
    ax.plot(gens, dec_fails,   "^-", color=BLUE,     lw=2, label="Decoder fail rate")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title("Failure Rates (all lower = better)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Rate (%)", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    _style(ax)

    # Panel 2: Mimicus SSIM (want this going DOWN)
    ax = axes[0, 1]
    ax.fill_between(gens, mim_ssims, alpha=0.15, color=BAD_COL)
    ax.plot(gens, mim_ssims, "o-", color=BAD_COL, lw=2.5, label="Mean Mimicus SSIM")
    ax.axhline(0.40, color="#aaa", ls="--", lw=1.2, label="Break threshold (0.40)")
    ax.set_ylim(0, 1)
    ax.set_title("Mimicus SSIM (lower = attacker failing more)", fontsize=10, fontweight="bold")
    ax.set_ylabel("SSIM", fontsize=9)
    ax.legend(fontsize=8)
    _style(ax)
    for x, y in zip(gens, mim_ssims):
        ax.annotate("%.3f" % y, (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)

    # Panel 3: Decoder SSIM (want this going UP or staying high)
    ax = axes[1, 0]
    ax.fill_between(gens, dec_ssims, alpha=0.15, color=ACCENT)
    ax.plot(gens, dec_ssims, "o-", color=ACCENT, lw=2.5, label="Mean Decoder SSIM")
    ax.axhline(0.75, color="#aaa", ls="--", lw=1.2, label="Pass threshold (0.75)")
    ax.set_ylim(0, 1)
    ax.set_title("Auth Decoder SSIM (higher = receiver still works)", fontsize=10, fontweight="bold")
    ax.set_ylabel("SSIM", fontsize=9)
    ax.legend(fontsize=8)
    _style(ax)
    for x, y in zip(gens, dec_ssims):
        ax.annotate("%.3f" % y, (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)

    # Panel 4: Probator average risk score
    ax = axes[1, 1]
    ax.fill_between(gens, prob_avgs, alpha=0.15, color=ORANGE)
    ax.plot(gens, prob_avgs, "s-", color=ORANGE, lw=2.5, label="Mean Probator risk score")
    ax.axhline(0.50, color="#aaa", ls="--", lw=1.2, label="Risk threshold (0.50)")
    ax.set_ylim(0, 1)
    ax.set_title("Probator Risk Score (lower = camouflage survives mutations)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Avg perceptual similarity", fontsize=9)
    ax.legend(fontsize=8)
    _style(ax)
    for x, y in zip(gens, prob_avgs):
        ax.annotate("%.3f" % y, (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved -> %s" % args.out)


if __name__ == "__main__":
    main()
