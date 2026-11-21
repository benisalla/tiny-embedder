"""
Estimated training time of scripts/benchmark.sh: 2 runs per modality (with and without tiny-bert pre-training) x
steps x ms per step. The ms per step is the median of the last run of that model (checkpoints/<m>.pt.metrics.jsonl),
else a rough guess for an M-series GPU (said so).

    python scripts/estimate_time.py --steps 10000,20000,20000
"""
import argparse
import json
import os
import statistics

GUESS_MS = {"text": 450, "image": 650, "audio": 550}  # batch 128 / 256 / 128 on MPS: a guess until a run is measured


def estimate(ckpt_dir, steps):
    total, lines = 0.0, []
    for m, n in steps.items():
        path = os.path.join(ckpt_dir, f"{m}.pt.metrics.jsonl")
        ms = [json.loads(line).get("ms_per_step") for line in open(path)] if os.path.exists(path) else []
        ms = [x for x in ms if x]
        per = statistics.median(ms) if ms else GUESS_MS[m]
        hours = 2 * n * per / 3.6e6
        total += hours
        lines.append(f"   {m}: 2 runs x {n:,} steps x {per:.0f} ms ({'measured' if ms else 'guess'}) = {hours:.1f} h")
    return total, lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--steps", default="10000,20000,20000", help="text,image,audio")
    args = p.parse_args(argv)
    steps = dict(zip(("text", "image", "audio"), map(int, args.steps.split(","))))
    total, lines = estimate(args.ckpt_dir, steps)
    print("\n".join(lines))
    print(f"   estimated training time: {total:.1f} h (+ evaluation)")
    return total


if __name__ == "__main__":
    main()
