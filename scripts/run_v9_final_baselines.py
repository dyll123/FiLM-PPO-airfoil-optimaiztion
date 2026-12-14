"""Run the frozen v9 shared-pool NSGA-II and MOEA/D final baselines."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_v8_shared_pool_baselines as implementation


DEFAULT_PROTOCOL = (
    "results/reviewer_revision_v9_markov_fix/final_blind_v9/protocol.json"
)
DEFAULT_CONDITIONS = (
    "results/reviewer_revision_v9_markov_fix/final_blind_v9/"
    "baseline_group_subset.csv"
)


def has_option(name: str) -> bool:
    return any(argument == name or argument.startswith(f"{name}=") for argument in sys.argv[1:])


def main() -> None:
    if not has_option("--protocol"):
        sys.argv.extend(["--protocol", DEFAULT_PROTOCOL])
    if not has_option("--conditions"):
        sys.argv.extend(["--conditions", DEFAULT_CONDITIONS])
    implementation.main()


if __name__ == "__main__":
    main()
