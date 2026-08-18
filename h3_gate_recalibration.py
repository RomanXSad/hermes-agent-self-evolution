"""H3 gate-recalibration driver: per-skill sigma for task-orchestrator.

Goal (t_45ccd1cf): measure the ACTUAL holdout variance for task-orchestrator
instead of the shared METRIC_NOISE_SIGMA=0.063, then re-run the H2 known-GOOD
holdout through the recalibrated gate and record whether it now passes.

Method:
  Phase A (calibration): evaluate_holdout(baseline, baseline) — two
    independent measurements of the SAME program on the same 30 examples,
    interleaved in one run (exactly how the production gate measures
    baseline vs candidate). Paired per-example deltas of two identical
    programs are pure measurement noise:
        sigma_hat   = stdev(deltas)              (per-example paired noise)
        margin_new  = 2 * sigma_hat / sqrt(30)   (recalibrated deploy floor)
    Also reports per-example std of median-of-3 baseline scores and the
    mean-level between-run drift vs H2's baseline_avg (0.3531 / 0.3503)
    and H1's (0.3408).
  Phase B (verification): evaluate_holdout(baseline, known_good_edit) — the
    exact H2 known-GOOD edit (apply_good imported from h2_gate_detectability,
    byte-identical), scored live, then passed through
    noise_aware_acceptance(..., sigma=sigma_hat) — the recalibrated gate.

Usage (from repo root, env: DEEPSEEK_API_KEY + DEEPSEEK_API_BASE=v1):
  PATH=/opt/homebrew/opt/hermes-agent/libexec/bin:$PATH python3 -u h3_gate_recalibration.py [--only calibration|verification]

Output: output/task-orchestrator/h3-gate-recalibration.json (per-example
scores INCLUDED — the gap H2 left).
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evolution.skills.evolve_skill import (  # noqa: E402
    SkillModule,
    evaluate_holdout,
    make_lm,
    noise_aware_acceptance,
)
from evolution.core.dataset_builder import EvalDataset  # noqa: E402
from evolution.core.fitness import (  # noqa: E402
    metric_cache_component,
    skill_fitness_metric,
)
from h2_gate_detectability import (  # noqa: E402  (byte-identical known-good edit)
    BASELINE_PATH,
    apply_good,
    split_skill,
)

DATASET_DIR = Path("datasets/skills/task-orchestrator")
EVAL_MODEL = "deepseek/deepseek-chat"
SAMPLES = 3
NUM_THREADS = 4
HOLDOUT_BUDGET_SECONDS = 540.0
SHARED_SIGMA = 0.063  # METRIC_NOISE_SIGMA (the current shared assumption)

# H2/H1 baseline averages of the SAME baseline text (for between-run drift)
H2_KNOWN_GOOD_BASELINE_AVG = 0.3531
H2_KNOWN_BAD_BASELINE_AVG = 0.3503
H1_BASELINE_AVG = 0.3408


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["calibration", "verification"], default=None)
    args = parser.parse_args()

    raw = BASELINE_PATH.read_text()
    fm, body = split_skill(raw)
    print(f"baseline body chars: {len(body)}", flush=True)
    assert len(body) == 10917, f"baseline body size mismatch: {len(body)} != 10917"

    good_body = apply_good(body)
    print(f"known_good: {len(good_body)} chars ({len(good_body)-len(body):+d}, "
          f"{(len(good_body)-len(body))/len(body)*100:+.1f}%)", flush=True)

    dataset = EvalDataset.load(DATASET_DIR)
    holdout = dataset.to_dspy_examples("holdout")
    print(f"holdout examples: {len(holdout)}", flush=True)

    lm = make_lm(EVAL_MODEL, cache=False)  # fresh: every call live
    out_path = Path("output/task-orchestrator/h3-gate-recalibration.json")
    out = {
        "experiment": "H3 per-skill sigma calibration + known-good gate re-run",
        "baseline_skill_path": str(BASELINE_PATH),
        "eval_model": EVAL_MODEL,
        "metric_version": metric_cache_component(),
        "samples": SAMPLES,
        "num_threads": NUM_THREADS,
        "holdout_budget_seconds": HOLDOUT_BUDGET_SECONDS,
        "baseline_size": len(body),
        "shared_sigma": SHARED_SIGMA,
        "phases": {},
    }
    if out_path.exists():
        prior = json.loads(out_path.read_text())
        out["phases"].update(prior.get("phases", {}))

    bmod = SkillModule(body)
    gmod = SkillModule(good_body)

    def run_phase(name: str, vmod, max_attempts: int = 3):
        """One live holdout with per-example scores persisted."""
        rec = None
        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            try:
                res = evaluate_holdout(
                    holdout, bmod, vmod,
                    lm=lm, samples=SAMPLES, metric=skill_fitness_metric,
                    max_budget_seconds=HOLDOUT_BUDGET_SECONDS,
                    num_threads=NUM_THREADS,
                )
            except Exception as e:  # transient dspy parse/API errors
                elapsed = time.monotonic() - t0
                print(f"  ⚠ attempt {attempt}/{max_attempts} failed after "
                      f"{elapsed:.0f}s: {type(e).__name__}: {str(e)[:120]}", flush=True)
                if attempt < max_attempts:
                    time.sleep(10)
                    continue
                raise
            rec = {"elapsed_seconds": round(time.monotonic() - t0, 1),
                   "attempts": attempt,
                   "examples_evaluated": res["examples_evaluated"],
                   "examples_total": res["examples_total"],
                   "budget_exceeded": res["budget_exceeded"],
                   "cache_hits": res["cache_hits"],
                   "calls_made": res["calls_made"],
                   "baseline_scores": [round(s, 6) for s in res["baseline_scores"]],
                   "evolved_scores": [round(s, 6) for s in res["evolved_scores"]]}
            break
        assert rec is not None
        out["phases"][name] = rec
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  (partial saved to {out_path})", flush=True)
        return rec

    # ── Phase A: calibration (baseline vs baseline) ──────────────────────
    if args.only in (None, "calibration") and "calibration" not in out["phases"]:
        print("\n=== Phase A: calibration (baseline vs baseline) ===", flush=True)
        cal = run_phase("calibration", bmod)
        b1 = cal["baseline_scores"]
        b2 = cal["evolved_scores"]
        deltas = [x - y for x, y in zip(b2, b1)]  # second measurement - first
        sigma_hat = statistics.stdev(deltas) if len(deltas) > 1 else float("nan")
        n = len(deltas)
        margin_new = 2.0 * sigma_hat / math.sqrt(n) if n else float("nan")
        per_ex_std_b1 = statistics.stdev(b1) if len(b1) > 1 else float("nan")
        cal["deltas"] = [round(d, 6) for d in deltas]
        cal["mean_delta"] = round(statistics.mean(deltas), 6)
        cal["per_example_std_baseline"] = round(per_ex_std_b1, 6)
        cal["sigma_hat_paired"] = round(sigma_hat, 6)
        cal["margin_shared_sigma"] = round(2.0 * SHARED_SIGMA / math.sqrt(n), 6)
        cal["margin_recalibrated"] = round(margin_new, 6)
        cal["n"] = n
        out_path.write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in cal.items()
                          if k not in ("baseline_scores", "evolved_scores", "deltas")},
                         indent=2), flush=True)

    # ── Phase B: verification (baseline vs known_good, recalibrated gate) ─
    if args.only in (None, "verification") and "verification" not in out["phases"]:
        print("\n=== Phase B: verification (baseline vs known_good) ===", flush=True)
        ver = run_phase("verification", gmod)
        b = ver["baseline_scores"]
        g = ver["evolved_scores"]
        # Recalibrated gate: same acceptance logic, per-skill sigma.
        cal = out["phases"].get("calibration")
        sigma_used = cal["sigma_hat_paired"] if cal else SHARED_SIGMA
        acc = noise_aware_acceptance(b, g, sigma=sigma_used)
        ver["sigma_used"] = sigma_used
        ver["sigma_source"] = "phase-A paired calibration" if cal else "shared 0.063 (fallback)"
        ver["mean_delta"] = acc["mean_delta"]
        ver["median_delta"] = acc["median_delta"]
        ver["margin"] = acc["margin"]
        ver["n"] = acc["n"]
        ver["accepted"] = acc["accepted"]
        ver["reason"] = acc["reason"]
        ver["outlier_concentration"] = acc["outlier_concentration"]
        out_path.write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in ver.items()
                          if k not in ("baseline_scores", "evolved_scores")},
                         indent=2), flush=True)

    # ── Between-run drift summary (needs both phases) ────────────────────
    cal = out["phases"].get("calibration")
    if cal and "between_run_drift" not in out:
        b1_avg = statistics.mean(cal["baseline_scores"])
        out["between_run_drift"] = {
            "baseline_avg_this_run": round(b1_avg, 4),
            "h2_known_good_run_baseline_avg": H2_KNOWN_GOOD_BASELINE_AVG,
            "h2_known_bad_run_baseline_avg": H2_KNOWN_BAD_BASELINE_AVG,
            "h1_baseline_avg": H1_BASELINE_AVG,
            "drift_vs_h2_known_good": round(b1_avg - H2_KNOWN_GOOD_BASELINE_AVG, 4),
            "drift_vs_h2_known_bad": round(b1_avg - H2_KNOWN_BAD_BASELINE_AVG, 4),
            "drift_vs_h1": round(b1_avg - H1_BASELINE_AVG, 4),
        }
        out_path.write_text(json.dumps(out, indent=2))
        print(json.dumps(out["between_run_drift"], indent=2), flush=True)

    print("\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
