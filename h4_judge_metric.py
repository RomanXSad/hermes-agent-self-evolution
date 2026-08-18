"""H4 LLM-judge pair metric driver (t_5d182d20).

Goal: replace the embedding-similarity per-example score with an LLM-judge
PAIR verdict (does the candidate output beat the baseline output on the
same holdout example?) and re-run the H2/H3 known-good/bad holdout to
verify detectability.

Method:
  Phase C (calibration): evaluate_holdout(baseline, baseline) with
    pair_metric — the judge compares two outputs produced by the SAME
    program. Per-example verdicts under the null are pure judge noise;
    sigma_hat_judge = stdev(verdicts) recalibrates the noise floor for
    the ordinal score space (H3's 0.0427 was measured on the embedding
    metric and does NOT transfer). Margin = 2 * sigma_hat / sqrt(n),
    plus a conservative sigma=1.0 (worst-case binary) reference.
  Phases G/B (verification): evaluate_holdout(baseline, known_good) and
    (baseline, known_bad) — the byte-identical H2 edits (apply_good /
    apply_bad imported from h2_gate_detectability), scored live with the
    judge pair metric, passed through noise_aware_acceptance.

Order randomization (H3's -0.0133 order drift): evaluate_holdout presents
the candidate FIRST on even example indices (candidate_first = ex_idx % 2
== 0), baseline first on odd — the pair metric encodes the verdict
candidate-relative, so presentation order cancels at the aggregate.

Usage (from repo root, env: DEEPSEEK_API_KEY + DEEPSEEK_API_BASE=v1):
  PATH=/opt/homebrew/opt/hermes-agent/libexec/bin:$PATH python3 -u \
      h4_judge_metric.py [--only calibration|known_good|known_bad] [--samples N]

Output: output/task-orchestrator/h4-judge-metric.json (per-example
verdicts INCLUDED, with the presentation order per example).
"""
import argparse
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
    judge_metric_id,
    judge_pair_metric,
)
from h2_gate_detectability import (  # noqa: E402  (byte-identical known edits)
    BASELINE_PATH,
    apply_bad,
    apply_good,
    split_skill,
)

DATASET_DIR = Path("datasets/skills/task-orchestrator")
EVAL_MODEL = "deepseek/deepseek-chat"
SAMPLES_DEFAULT = 1          # one judge call per example — the verdict IS the
                             # measurement; median-of-3 is for the noisy
                             # continuous embedding metric, not ordinal verdicts
NUM_THREADS = 4
HOLDOUT_BUDGET_SECONDS = 540.0
CALIBRATION_EXAMPLES = 15    # null-noise calibration subset (baseline vs baseline)

# H2/H3 reference numbers (for the report's comparison table)
H2_KNOWN_GOOD_DELTA_CHARS = 1070   # +9.8%
H2_KNOWN_BAD_DELTA_CHARS = -413    # -3.8%
H3_EMBEDDING_SIGMA = 0.0427        # embedding-metric paired sigma (NOT transferable)
H2_EMBEDDING_GOOD_MEAN_DELTA = -0.0054
H2_EMBEDDING_BAD_MEAN_DELTA = -0.0030


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["calibration", "known_good", "known_bad"],
                        default=None)
    parser.add_argument("--samples", type=int, default=SAMPLES_DEFAULT)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--quick", action="store_true",
                        help="2-example smoke test (validate plumbing, not results)")
    args = parser.parse_args()

    raw = BASELINE_PATH.read_text()
    fm, body = split_skill(raw)
    print(f"baseline body chars: {len(body)}", flush=True)
    assert len(body) == 10917, f"baseline body size mismatch: {len(body)} != 10917"

    good_body = apply_good(body)
    bad_body = apply_bad(body)
    print(f"known_good: {len(good_body)} chars ({len(good_body)-len(body):+d}, "
          f"{(len(good_body)-len(body))/len(body)*100:+.1f}%)", flush=True)
    print(f"known_bad:  {len(bad_body)} chars ({len(bad_body)-len(body):+d}, "
          f"{(len(bad_body)-len(body))/len(body)*100:+.1f}%)", flush=True)
    assert 0.05 <= (len(good_body) - len(body)) / len(body) <= 0.10, "GOOD edit out of size band"

    dataset = EvalDataset.load(DATASET_DIR)
    holdout = dataset.to_dspy_examples("holdout")
    if args.quick:
        holdout = holdout[:2]
    print(f"holdout examples: {len(holdout)}", flush=True)

    lm = make_lm(EVAL_MODEL, cache=False)  # fresh: every call live
    out_path = Path("output/task-orchestrator/h4-judge-metric.json")
    out = {
        "experiment": "H4 LLM-judge pair scoring metric (replace embedding similarity)",
        "baseline_skill_path": str(BASELINE_PATH),
        "eval_model": EVAL_MODEL,
        "judge_metric_id": judge_metric_id(),
        "samples": args.samples,
        "num_threads": NUM_THREADS,
        "holdout_budget_seconds": HOLDOUT_BUDGET_SECONDS,
        "baseline_size": len(body),
        "order_randomization": "candidate-first on even example indices "
                               "(candidate_first = ex_idx % 2 == 0)",
        "h2_reference": {
            "known_good_delta_chars": H2_KNOWN_GOOD_DELTA_CHARS,
            "known_bad_delta_chars": H2_KNOWN_BAD_DELTA_CHARS,
            "embedding_metric_good_mean_delta": H2_EMBEDDING_GOOD_MEAN_DELTA,
            "embedding_metric_bad_mean_delta": H2_EMBEDDING_BAD_MEAN_DELTA,
        },
        "phases": {},
    }
    if out_path.exists():
        prior = json.loads(out_path.read_text())
        out["phases"].update(prior.get("phases", {}))

    bmod = SkillModule(body)
    gmod = SkillModule(good_body)
    badmod = SkillModule(bad_body)

    def run_phase(name: str, vmod, max_attempts: int = 3):
        """One live pair-verdict holdout with per-example data persisted."""
        rec = None
        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            try:
                res = evaluate_holdout(
                    holdout, bmod, vmod,
                    lm=lm, samples=args.samples, pair_metric=judge_pair_metric,
                    max_budget_seconds=HOLDOUT_BUDGET_SECONDS,
                    num_threads=NUM_THREADS,
                )
            except Exception as e:  # transient dspy parse/API errors
                elapsed = time.monotonic() - t0
                print(f"  \u26a0 attempt {attempt}/{max_attempts} failed after "
                      f"{elapsed:.0f}s: {type(e).__name__}: {str(e)[:120]}", flush=True)
                if attempt < max_attempts:
                    time.sleep(10)
                    continue
                raise
            elapsed = time.monotonic() - t0
            verdicts = list(res["evolved_scores"])  # per-example pair verdicts
            n = len(verdicts)
            zeros = [0.0] * n
            # Empirical noise floor for the ordinal score space (H4
            # recalibration; H3's 0.0427 is embedding-metric and does not
            # transfer). sigma=1.0 is the conservative worst-case bound.
            sigma_hat = statistics.stdev(verdicts) if n > 1 else float("nan")
            acc_emp = noise_aware_acceptance(zeros, verdicts, sigma=sigma_hat)
            acc_wc = noise_aware_acceptance(zeros, verdicts, sigma=1.0)
            rec = {
                "elapsed_seconds": round(elapsed, 1),
                "attempts": attempt,
                "examples_evaluated": res["examples_evaluated"],
                "examples_total": res["examples_total"],
                "budget_exceeded": res["budget_exceeded"],
                "cache_hits": res["cache_hits"],
                "pair_tasks": res["calls_made"],
                "judge_calls": res["calls_made"],          # one judge call per task
                "program_calls": res["calls_made"] * 2,    # baseline + candidate outputs
                "total_llm_calls": res["calls_made"] * 3,
                "sigma_hat_judge": (round(sigma_hat, 6) if not math.isnan(sigma_hat) else None),
                "gate_empirical_sigma": {
                    "mean_delta": acc_emp["mean_delta"],
                    "median_delta": acc_emp["median_delta"],
                    "margin": acc_emp["margin"],
                    "n": acc_emp["n"],
                    "accepted": acc_emp["accepted"],
                    "reason": acc_emp["reason"],
                },
                "gate_worst_case_sigma_1": {
                    "mean_delta": acc_wc["mean_delta"],
                    "median_delta": acc_wc["median_delta"],
                    "margin": acc_wc["margin"],
                    "n": acc_wc["n"],
                    "accepted": acc_wc["accepted"],
                    "reason": acc_wc["reason"],
                },
                "verdict_counts": {
                    "better": sum(1 for v in verdicts if v > 0),
                    "tie": sum(1 for v in verdicts if v == 0),
                    "worse": sum(1 for v in verdicts if v < 0),
                },
                "per_example": [
                    {"ex_idx": i, "candidate_first": i % 2 == 0, "verdict": v}
                    for i, v in enumerate(verdicts)
                ],
            }
            break  # success
        assert rec is not None
        out["phases"][name] = rec
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  (partial saved to {out_path})", flush=True)
        return rec

    # ── Phase C: judge null-noise calibration (baseline vs baseline) ────
    if args.only in (None, "calibration") and "calibration" not in out["phases"]:
        print("\n=== Phase C: judge calibration (baseline vs baseline, "
              f"{min(CALIBRATION_EXAMPLES, len(holdout))} examples) ===", flush=True)
        saved_holdout = holdout
        if not args.quick:
            holdout = holdout[:CALIBRATION_EXAMPLES]
        cal = run_phase("calibration", bmod)
        holdout = saved_holdout
        print(json.dumps({k: v for k, v in cal.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase G: verification (baseline vs known_good) ──────────────────
    if args.only in (None, "known_good") and "known_good" not in out["phases"]:
        print("\n=== known_good (baseline vs known-GOOD edit) ===", flush=True)
        ver = run_phase("known_good", gmod)
        print(json.dumps({k: v for k, v in ver.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase B: verification (baseline vs known_bad) ───────────────────
    if args.only in (None, "known_bad") and "known_bad" not in out["phases"]:
        print("\n=== known_bad (baseline vs known-BAD edit) ===", flush=True)
        ver = run_phase("known_bad", badmod)
        print(json.dumps({k: v for k, v in ver.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Verdict block ───────────────────────────────────────────────────
    cal = out["phases"].get("calibration")
    g = out["phases"].get("known_good")
    b = out["phases"].get("known_bad")
    if g and b and "verdict" not in out:
        sigma_judge = cal["sigma_hat_judge"] if cal and cal.get("sigma_hat_judge") else 1.0
        g_mean = g["gate_empirical_sigma"]["mean_delta"]
        b_mean = b["gate_empirical_sigma"]["mean_delta"]
        g_margin = g["gate_empirical_sigma"]["margin"]
        b_margin = b["gate_empirical_sigma"]["margin"]
        ordered_correctly = g_mean > b_mean
        good_passes = g["gate_empirical_sigma"]["accepted"]
        bad_stays_below = not b["gate_empirical_sigma"]["accepted"]
        out["verdict"] = {
            "h4_accepted": bool(ordered_correctly and good_passes and bad_stays_below),
            "good_passes": bool(good_passes),
            "bad_stays_below": bool(bad_stays_below),
            "ordered_correctly": bool(ordered_correctly),
            "good_mean_delta": g_mean,
            "bad_mean_delta": b_mean,
            "good_margin": g_margin,
            "bad_margin": b_margin,
            "separation": round(g_mean - b_mean, 6),
            "note": ("judge metric becomes the evolution eval metric" if
                     (ordered_correctly and good_passes and bad_stays_below) else
                     "escalate: problem is the examples/task framing itself"),
        }
        out_path.write_text(json.dumps(out, indent=2))
        print(json.dumps(out["verdict"], indent=2), flush=True)

    print("\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
