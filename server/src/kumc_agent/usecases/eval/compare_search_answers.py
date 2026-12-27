"""Paired episode comparison of provisional, source-based answer grades."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load_rows(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate graded case IDs")
    return result


def compare(control: dict[str, dict], candidate: dict[str, dict], *, seed: int = 20261030, samples: int = 10000) -> dict:
    if not control or set(control) != set(candidate):
        raise ValueError("Both conditions must contain exactly the same nonempty set of turns")
    episodes = defaultdict(list)
    for key in sorted(control):
        if control[key]["episode_id"] != candidate[key]["episode_id"]:
            raise ValueError("Episode identity differs between conditions")
        episodes[control[key]["episode_id"]].append(key)
    before, after = [], []
    improved, regressed = [], []
    for episode, ids in episodes.items():
        a = all(control[k]["success"] for k in ids)
        b = all(candidate[k]["success"] for k in ids)
        before.append(a)
        after.append(b)
        if b and not a:
            improved.append(episode)
        if a and not b:
            regressed.append(episode)
    diffs = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    rng = np.random.default_rng(seed)
    bootstrap = diffs[rng.integers(0, len(diffs), size=(samples, len(diffs)))].mean(axis=1)

    def condition(rows, episode_success):
        times = np.asarray([r["elapsed_seconds"] for r in rows.values()])
        return {"turns": len(rows), "successful_turns": sum(r["success"] for r in rows.values()),
                "episodes": len(episode_success), "successful_episodes": sum(episode_success),
                "acl_violations": sum(r["acl_violation"] for r in rows.values()),
                "wrong_time": sum(r["wrong_time"] for r in rows.values()),
                "wrong_artifact": sum(r["wrong_artifact"] for r in rows.values()),
                "unsupported_claim": sum(r["unsupported_claim"] for r in rows.values()),
                "needs_review": [r["case_id"] for r in rows.values() if r["needs_review"]],
                "citation_supported_turns": sum(r["citation_support"] in {"supported", "not_required"} for r in rows.values()),
                "latency_median_seconds": float(np.median(times)), "latency_p95_seconds": float(np.quantile(times, .95))}

    return {"scope": "paired_model_assisted_episode_scores_not_independent_human_accuracy",
            "control": condition(control, before), "candidate": condition(candidate, after),
            "episode_delta_percentage_points": float(diffs.mean() * 100),
            "paired_bootstrap_95ci_percentage_points": (np.quantile(bootstrap, [.025, .975]) * 100).tolist(),
            "bootstrap_samples": samples, "seed": seed, "improved_episodes": improved, "regressed_episodes": regressed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = compare(load_rows(args.control), load_rows(args.candidate))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
