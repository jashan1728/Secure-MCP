#!/usr/bin/env python3
"""
run_generations.py — Orchestrates N generations of adversarial sender training.

Per generation:
  1. Calls train_robust.py as a subprocess.
  2. train_robust.py writes {eval_out_dir}/metrics.json on exit.
  3. This script reads that file and appends to generation_summary.json.

generation_summary.json is written after *every* generation, so a crash mid-run
still preserves all completed generations.

Usage:
  python run_generations.py \
      --clean-dir    data/coco_clean \
      --decoder-ckpt checkpoints/best_decoder.pth \
      --generations  4 \
      --epochs-per-gen 100 \
      --alpha 3.0 --beta 0.5 --gamma 0.5 \
      --fail-percentile 10.0 --hard-weight 8.0 \
      2>&1 | tee logs/run.log
"""

import argparse
import json
import logging
import os
import subprocess
import sys


# ─── CLI ──────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--clean-dir",       required=True)
    p.add_argument("--encoded-dir",     default="data/coco_encoded")
    p.add_argument("--image-size",      type=int,   default=256)
    p.add_argument("--decoder-ckpt",    required=True)
    # Run control
    p.add_argument("--generations",     type=int,   default=4)
    p.add_argument("--epochs-per-gen",  type=int,   default=100)
    p.add_argument("--batch-size",      type=int,   default=4)
    # Optimiser
    p.add_argument("--lr",              type=float, default=5e-4)
    p.add_argument("--vae-lr",          type=float, default=1e-4)
    # Loss weights
    p.add_argument("--alpha",           type=float, default=3.0)
    p.add_argument("--beta",            type=float, default=0.5)
    p.add_argument("--gamma",           type=float, default=0.5)
    # Praeceptor / curriculum
    p.add_argument("--num-mutations",   type=int,   default=5)
    p.add_argument("--risk-threshold",  type=float, default=0.70)
    p.add_argument("--hard-weight",     type=float, default=8.0)
    p.add_argument("--fail-percentile", type=float, default=10.0)
    # Paths
    p.add_argument("--save-dir",        default="checkpoints")
    p.add_argument("--log-dir",         default="logs")
    # Interpreter / script overrides
    p.add_argument("--python",
                   default=sys.executable,
                   help="Python interpreter (default: current venv)")
    p.add_argument("--train-script",
                   default="adversarial/train_robust.py",
                   help="Path to train_robust.py")
    p.add_argument("--early-stop-patience",
                    type=int,
                    default=0,
                    help="Stop a generation early if val loss doesn't improve for N epochs. 0 = disabled.")
    return p.parse_args()


# ─── Per-generation runner ────────────────────────────────────────────────────

def run_generation(
    args,
    gen_id:         int,
    prev_fail_list: str | None,
    prev_sender:    str | None,
) -> dict:
    """
    Launches train_robust.py for one generation and returns the metrics dict.
    Reads {eval_out_dir}/metrics.json written by train_robust.evaluate().
    """
    log      = logging.getLogger(__name__)
    eval_dir = os.path.join(args.log_dir, f"eval_gen_{gen_id:03d}")
    os.makedirs(eval_dir, exist_ok=True)

    # Build subprocess command — mirrors the args train_robust.py expects
    cmd = [
        args.python, args.train_script,
        "--clean-dir",       args.clean_dir,
        "--encoded-dir",     args.encoded_dir,
        "--image-size",      str(args.image_size),
        "--decoder-ckpt",    args.decoder_ckpt,
        "--gen-id",          str(gen_id),
        "--save-dir",        args.save_dir,
        "--eval-out-dir",    eval_dir,               # train_robust writes metrics.json here
        "--epochs",          str(args.epochs_per_gen),
        "--batch-size",      str(args.batch_size),
        "--lr",              str(args.lr),
        "--vae-lr",          str(args.vae_lr),
        "--alpha",           str(args.alpha),
        "--beta",            str(args.beta),
        "--gamma",           str(args.gamma),
        "--num-mutations",   str(args.num_mutations),
        "--risk-threshold",  str(args.risk_threshold),
        "--hard-weight",     str(args.hard_weight),
        "--fail-percentile", str(args.fail_percentile),
        "--log-level",       "INFO",
    ]

    # Chain from previous generation if available
    if prev_fail_list and os.path.isfile(prev_fail_list):
        cmd += ["--failure-list", prev_fail_list]
    if prev_sender and os.path.isfile(prev_sender):
        cmd += ["--sender-ckpt", prev_sender]

    log.info("RUN  Training / evaluating generation %d", gen_id)
    log.info("CMD  %s", " ".join(cmd))

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        log.error(
            "train_robust.py exited with code %d on gen %d",
            result.returncode, gen_id,
        )

    # ── Read metrics.json written by train_robust.evaluate() ─────────────
    #    This replaces the old broken evaluate_generation.py subprocess.
    metrics_path = os.path.join(eval_dir, "metrics.json")
    gen_metrics  = {"generation": gen_id}

    if os.path.isfile(metrics_path):
        with open(metrics_path) as fh:
            gen_metrics.update(json.load(fh))
        log.info("Metrics loaded  %s", metrics_path)
    else:
        log.warning(
            "metrics.json not found at %s — train_robust.py likely crashed",
            metrics_path,
        )

    return gen_metrics


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    args = get_args()

    os.makedirs(args.log_dir,  exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(levelname)s  %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)

    summary_path = os.path.join(args.log_dir, "generation_summary.json")
    summary: list[dict] = []

    prev_fail_list: str | None = None
    prev_sender:    str | None = None

    for gen_id in range(1, args.generations + 1):
        log.info("=" * 60)
        log.info("GENERATION %d / %d", gen_id, args.generations)
        log.info("=" * 60)

        gen_metrics = run_generation(args, gen_id, prev_fail_list, prev_sender)
        summary.append(gen_metrics)

        # Write summary after every generation — safe even if later gens crash
        with open(summary_path, "w") as fh:
            json.dump(summary, fh, indent=2)
        log.info("Summary updated  %s", summary_path)

        # Paths passed into the next generation
        prev_fail_list = os.path.join(
            args.log_dir, f"failure_list_gen_{gen_id:03d}.json"
        )
        prev_sender = os.path.join(
            args.save_dir, f"gen{gen_id:03d}sender.pth"
        )

    log.info("All %d generations complete.", args.generations)
    log.info("Summary: %s", summary_path)

    print("\n=== Final Generation Summary ===")
    for row in summary:
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
