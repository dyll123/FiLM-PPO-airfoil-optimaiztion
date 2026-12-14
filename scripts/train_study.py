"""Print the exact training commands, or run them sequentially with --execute."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "generalisation": ("film",),
    "conditioning": ("neutral-film", "beta-only", "concat-matched"),
}


def commands(study, seeds):
    for method in STUDIES[study]:
        folder = ("reviewer_revision_v9_markov_fix" if method == "film"
                  else f"conditioning/{method}")
        for seed in seeds:
            yield [
                sys.executable, "-u", "train_rl.py", "--policy-architecture", method,
                "--total-timesteps", "300000", "--seed", str(seed),
                "--checkpoint-freq", "25000", "--eval-freq", "25000",
                "--learning-rate-start", "0.0001", "--learning-rate-end", "0.0001",
                "--reward-mode", "tchebycheff", "--design-score-quality-floor", "0.5",
                "--cl-gate-power", "2", "--constraint-combination", "additive",
                "--cl-violation-penalty", "25", "--area-violation-penalty", "25",
                "--models-root", f"models/{folder}", "--results-root", f"results/{folder}",
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--seeds", type=int, choices=range(3), nargs="+", default=[0, 1, 2])
    parser.add_argument("--execute", action="store_true", help="Start training using XFOIL")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Specify each seed once")
    jobs = list(commands(args.study, args.seeds))
    for job in jobs:
        print(subprocess.list2cmdline(job), flush=True)
    if not args.execute:
        return
    if not shutil.which("xfoil"):
        parser.error("Install XFOIL and put xfoil on PATH before starting the study")
    for job in jobs:
        for flag in ("--results-root", "--models-root"):
            directory = ROOT / job[job.index(flag) + 1] / ("seed_" + job[job.index("--seed") + 1])
            if directory.exists():
                parser.error(f"Run directory already exists: {directory}")
    for job in jobs:
        subprocess.run(job, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
