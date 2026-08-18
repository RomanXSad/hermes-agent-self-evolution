"""H6 anti-bias consensus acceptance run (t_628c6eb7).

Goal: get the LLM-judge pair metric ACCEPTED as the evolution eval metric,
or conclusively prove the examples are the ceiling. H5 (t_5030427b) showed
the anti-bias prompt variant (judge_consensus_metric with anti_bias=True —
explicit "judge content only, ignore presentation order") nearly passes at
n=30: known_good_ab mean +0.233 vs margin 0.257 (required n ~37). H6 re-runs
the SAME metric on the SAME holdout at n=60: expected margin
2*0.704/sqrt(60) = 0.182 < observed 0.233 -> expected PASS.

Phases (all live, cache=False, anti_bias=True):
  C_ab   calibration     baseline vs baseline, n=30 (samples=1) -> null sigma
  G_ab   known_good      baseline vs apply_good,  n=60 (samples=2) -> 60 verdicts
  B_ab   known_bad       baseline vs apply_bad,   n=60 (samples=2) -> 60 verdicts

n=60 on the 30-example holdout = 2 independent consensus measurements per
example. evaluate_holdout's median-aggregated evolved_scores would collapse
them back to 30; instead the per-measurement verdicts are derived from
_JUDGE_CONSENSUS_RAW (one (cand-first, base-first) pair per metric call,
i.e. per sample) — the same consensus rule: +1 only if both orders prefer
the candidate, -1 only if both prefer the baseline, 0 on disagreement.
This is a TRUE n=60 measurement set (60 independent judge pair-calls).

Acceptance (task spec): known-good mean_delta > margin (2*sigma_cal/sqrt(n))
with correct order (good > bad) and bad below floor -> H6 accepted, metric
adopted (wire anti_bias consensus as default pair_metric in the gate path,
bump JUDGE_CONSENSUS_IMPL_VERSION). Else escalate with the n=60 evidence and
pivot to the dataset rebuild.

Usage (from repo root; env: DEEPSEEK_API_KEY + DEEPSEEK_API_BASE=v1):
  PATH=/opt/homebrew/opt/hermes-agent/libexec/bin:$PATH python3 -u \
      h6_anti_bias_consensus.py [--only calibration_ab|known_good_ab| \
      known_bad_ab|evidence] [--n-cal N] [--n-verify N] [--quick]

Output: output/task-orchestrator/h6-anti-bias-consensus.json
"""
import argparse
import json
import math
import statistics
import sys
import time
from functools import partial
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
    _JUDGE_CONSENSUS_RAW,
    _build_judge_prompt,
    _parse_pair_verdict,
    judge_consensus_metric,
    judge_consensus_metric_id,
    reset_judge_consensus_raw,
)
from h2_gate_detectability import (  # noqa: E402  (byte-identical known edits)
    BASELINE_PATH,
    apply_bad,
    apply_good,
    split_skill,
)

DATASET_DIR = Path("datasets/skills/task-orchestrator")
EVAL_MODEL = "deepseek/deepseek-chat"
NUM_THREADS = 4
HOLDOUT_BUDGET_SECONDS = 540.0
CALIBRATION_N_DEFAULT = 30   # task spec: n=30 calibration (stable null sigma)
VERIFY_N_DEFAULT = 60        # task spec: n=60 per verification variant
SIGMA_MULTIPLE = 2.0         # task spec: 2-sigma floor

# H5 reference numbers (for the report's comparison table)
H5_GOOD_AB_MEAN = 0.2333
H5_GOOD_AB_MARGIN = 0.256967
H5_CAL_AB_SIGMA = 0.703732
H5_GOOD_AB_REQUIRED_N = 37
H5_KNOWN_GOOD_MEAN = 0.1667
H4_KNOWN_GOOD_MEAN_DELTA = 0.1333


def _consensus_from_pair(cf: float, bf: float) -> float:
    """Consensus verdict from one raw dual-order pair (metric rule)."""
    if cf > 0 and bf > 0:
        return 1.0
    if cf < 0 and bf < 0:
        return -1.0
    return 0.0


def _sign_test_p(better: int, worse: int) -> float:
    """Two-sided exact binomial sign test on non-tie verdicts."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[
        "calibration_ab", "known_good_ab", "known_bad_ab", "evidence"],
        default=None)
    parser.add_argument("--n-cal", type=int, default=CALIBRATION_N_DEFAULT)
    parser.add_argument("--n-verify", type=int, default=VERIFY_N_DEFAULT)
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
    n_holdout = len(holdout)
    if args.quick:
        holdout = holdout[:2]
    print(f"holdout examples: {len(holdout)}", flush=True)

    # samples per example to reach the target n (calibration samples=1, verify
    # samples = ceil(n_verify / n_holdout) -> n=60 on 30 examples = samples 2)
    cal_samples = max(1, math.ceil(args.n_cal / n_holdout))
    verify_samples = max(1, math.ceil(args.n_verify / n_holdout))
    print(f"target n: calibration {args.n_cal} (samples={cal_samples} x "
          f"{n_holdout} ex), verify {args.n_verify} (samples={verify_samples} "
          f"x {n_holdout} ex) -> {(30+60+60)*4} expected live calls", flush=True)

    lm = make_lm(EVAL_MODEL, cache=False)  # fresh: every call live
    out_path = Path("output/task-orchestrator/h6-anti-bias-consensus.json")
    out = {
        "experiment": "H6 anti-bias consensus acceptance run at n=60 (t_628c6eb7)",
        "baseline_skill_path": str(BASELINE_PATH),
        "eval_model": EVAL_MODEL,
        "consensus_metric_id": judge_consensus_metric_id(),
        "anti_bias": True,
        "calibration_n_target": args.n_cal,
        "verify_n_target": args.n_verify,
        "calibration_samples": cal_samples,
        "verify_samples": verify_samples,
        "num_threads": NUM_THREADS,
        "holdout_budget_seconds": HOLDOUT_BUDGET_SECONDS,
        "baseline_size": len(body),
        "consensus_rule": ("verdict = +1 only if BOTH presentation orders prefer "
                           "the candidate, -1 only if both prefer the baseline, "
                           "0 on any disagreement; per-measurement verdicts derived "
                           "from _JUDGE_CONSENSUS_RAW (n = samples x examples)"),
        "anti_bias_prompt": ("explicit 'judge content only, ignore presentation "
                             "order' instruction appended to the H4 prompt"),
        "h5_reference": {
            "known_good_ab_mean_delta": H5_GOOD_AB_MEAN,
            "known_good_ab_margin": H5_GOOD_AB_MARGIN,
            "calibration_ab_sigma_hat": H5_CAL_AB_SIGMA,
            "known_good_ab_required_n": H5_GOOD_AB_REQUIRED_N,
            "known_good_base_consensus_mean": H5_KNOWN_GOOD_MEAN,
            "h4_known_good_mean_delta": H4_KNOWN_GOOD_MEAN_DELTA,
        },
        "phases": {},
    }

    cal_ab = {"sigma": None}

    if out_path.exists():
        prior = json.loads(out_path.read_text())
        out["phases"].update(prior.get("phases", {}))
    if "calibration_ab" in out["phases"]:
        cal_ab["sigma"] = out["phases"]["calibration_ab"].get("sigma_hat_phase")

    bmod = SkillModule(body)
    gmod = SkillModule(good_body)
    badmod = SkillModule(bad_body)

    def run_phase(name: str, vmod, samples: int, max_attempts: int = 3):
        """One live anti-bias consensus holdout; per-measurement verdicts."""
        rec = None
        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            reset_judge_consensus_raw()
            try:
                res = evaluate_holdout(
                    holdout, bmod, vmod,
                    lm=lm, samples=samples,
                    pair_metric=partial(judge_consensus_metric, anti_bias=True),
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
            # Per-measurement consensus verdicts from the raw pair log (TRUE n).
            raw_pairs = list(_JUDGE_CONSENSUS_RAW)
            verdicts = [_consensus_from_pair(cf, bf) for cf, bf in raw_pairs]
            n = len(verdicts)
            ex_scores = list(res["evolved_scores"])  # median per example (reference)
            sigma_phase = statistics.stdev(verdicts) if n > 1 else float("nan")
            cal_sigma = cal_ab["sigma"]
            sigma_gate = cal_sigma if cal_sigma is not None else sigma_phase
            margin = SIGMA_MULTIPLE * sigma_gate / math.sqrt(n) if n else None
            mean_delta = (sum(verdicts) / n) if n else None
            median_delta = statistics.median(verdicts) if n else None
            better = sum(1 for v in verdicts if v > 0)
            tie = sum(1 for v in verdicts if v == 0)
            worse = sum(1 for v in verdicts if v < 0)
            sign_p = _sign_test_p(better, worse)
            accepted_task = bool(n and mean_delta is not None and margin is not None
                                 and mean_delta > margin)
            acc_emp = noise_aware_acceptance([0.0] * n, verdicts, sigma=sigma_gate)
            acc_wc = noise_aware_acceptance([0.0] * n, verdicts, sigma=1.0)
            agree_candidate = sum(1 for cf, bf in raw_pairs if cf > 0 and bf > 0)
            agree_baseline = sum(1 for cf, bf in raw_pairs if cf < 0 and bf < 0)
            disagree_cf_win = sum(1 for cf, bf in raw_pairs if cf > 0 and bf < 0)
            disagree_bf_win = sum(1 for cf, bf in raw_pairs if cf < 0 and bf > 0)
            disagree_other = len(raw_pairs) - agree_candidate - agree_baseline \
                - disagree_cf_win - disagree_bf_win
            rec = {
                "elapsed_seconds": round(elapsed, 1),
                "attempts": attempt,
                "anti_bias": True,
                "samples": samples,
                "examples_evaluated": res["examples_evaluated"],
                "examples_total": res["examples_total"],
                "budget_exceeded": res["budget_exceeded"],
                "cache_hits": res["cache_hits"],
                "pair_tasks": res["calls_made"],
                "judge_calls": res["calls_made"] * 2,
                "program_calls": res["calls_made"] * 2,
                "total_llm_calls": res["calls_made"] * 4,
                "n_measurements": n,
                "sigma_hat_phase": (round(sigma_phase, 6) if not math.isnan(sigma_phase) else None),
                "sigma_gate": (round(sigma_gate, 6) if sigma_gate is not None and not math.isnan(sigma_gate) else None),
                "margin": (round(margin, 6) if margin is not None else None),
                "mean_delta": (round(mean_delta, 6) if mean_delta is not None else None),
                "median_delta": (round(median_delta, 6) if median_delta is not None else None),
                "sign_test_p": round(sign_p, 6),
                "accepted_task": bool(accepted_task),
                "expected_margin_n60": round(SIGMA_MULTIPLE * sigma_gate / math.sqrt(60), 6),
                "gate_reference_empirical": {
                    "mean_delta": acc_emp["mean_delta"],
                    "median_delta": acc_emp["median_delta"],
                    "margin": acc_emp["margin"],
                    "n": acc_emp["n"],
                    "accepted": acc_emp["accepted"],
                    "reason": acc_emp["reason"],
                },
                "gate_reference_sigma_1": {
                    "mean_delta": acc_wc["mean_delta"],
                    "median_delta": acc_wc["median_delta"],
                    "margin": acc_wc["margin"],
                    "n": acc_wc["n"],
                    "accepted": acc_wc["accepted"],
                    "reason": acc_wc["reason"],
                },
                "verdict_counts": {"better": better, "tie": tie, "worse": worse},
                "raw_pair_stats": {
                    "n_pairs": len(raw_pairs),
                    "agree_candidate": agree_candidate,
                    "agree_baseline": agree_baseline,
                    "disagree_cf_win": disagree_cf_win,
                    "disagree_bf_win": disagree_bf_win,
                    "disagree_other": disagree_other,
                },
                "per_example_median_scores": [round(v, 3) for v in ex_scores],
                "per_measurement": [
                    {"m_idx": i, "consensus_verdict": v}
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

    # ── Phase C_ab: calibration (baseline vs baseline, anti-bias) ─────────
    if args.only in (None, "calibration_ab") and "calibration_ab" not in out["phases"]:
        print(f"\n=== calibration_ab (anti-bias, baseline vs baseline, "
              f"samples={cal_samples} x {len(holdout)} ex) ===", flush=True)
        cal_rec = run_phase("calibration_ab", bmod, cal_samples)
        cal_ab["sigma"] = cal_rec["sigma_hat_phase"]
        print(json.dumps({k: v for k, v in cal_rec.items()
                          if k not in ("per_measurement", "per_example_median_scores")},
                         indent=2), flush=True)

    # ── Phase G_ab: known_good with the anti-bias prompt ──────────────────
    if args.only in (None, "known_good_ab") and "known_good_ab" not in out["phases"]:
        print(f"\n=== known_good_ab (anti-bias, known-GOOD, "
              f"samples={verify_samples} x {len(holdout)} ex) ===", flush=True)
        g_ab = run_phase("known_good_ab", gmod, verify_samples)
        print(json.dumps({k: v for k, v in g_ab.items()
                          if k not in ("per_measurement", "per_example_median_scores")},
                         indent=2), flush=True)

    # ── Phase B_ab: known_bad with the anti-bias prompt ───────────────────
    if args.only in (None, "known_bad_ab") and "known_bad_ab" not in out["phases"]:
        print(f"\n=== known_bad_ab (anti-bias, known-BAD, "
              f"samples={verify_samples} x {len(holdout)} ex) ===", flush=True)
        b_ab = run_phase("known_bad_ab", badmod, verify_samples)
        print(json.dumps({k: v for k, v in b_ab.items()
                          if k not in ("per_measurement", "per_example_median_scores")},
                         indent=2), flush=True)

    # ── Evidence block: raw judge exchanges on 3 examples (audit trail) ───
    if args.only in (None, "evidence") and "evidence" not in out:
        print("\n=== evidence (raw judge replies, both orders, both edits, anti-bias) ===", flush=True)
        import dspy
        evidence = {"examples": []}
        evidence_idxs = tuple(i for i in (0, 1, 7) if i < len(holdout))
        for ex_idx in evidence_idxs:  # spread across the set
            ex = holdout[ex_idx]
            with dspy.context(lm=lm):
                base_out = bmod(task_input=ex.task_input).output
                good_out = gmod(task_input=ex.task_input).output
                bad_out = badmod(task_input=ex.task_input).output
            rec = {"ex_idx": ex_idx, "task_input": ex.task_input[:200]}
            for label, cand_out in (("known_good", good_out), ("known_bad", bad_out)):
                rec[label] = {"output_len": len(cand_out), "base_len": len(base_out)}
                for cf, order in ((True, "candidate-first"), (False, "baseline-first")):
                    prompt = _build_judge_prompt(ex, base_out, cand_out,
                                                 candidate_first=cf, anti_bias=True)
                    resp = lm(prompt)
                    text = resp[0] if isinstance(resp, (list, tuple)) else resp
                    if isinstance(text, dict):
                        text = text.get("text", "")
                    verdict = _parse_pair_verdict(str(text), cf)
                    rec[label][order] = {"judge_reply": str(text)[:40],
                                         "verdict": verdict}
            evidence["examples"].append(rec)
            print(json.dumps(rec, indent=1)[:900], flush=True)
        out["evidence"] = evidence
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  (evidence saved to {out_path})", flush=True)

    # ── Verdict block ─────────────────────────────────────────────────────
    cal_rec = out["phases"].get("calibration_ab")
    g_ab = out["phases"].get("known_good_ab")
    b_ab = out["phases"].get("known_bad_ab")
    if g_ab and b_ab and cal_rec and "verdict" not in out:
        sigma_cal = cal_rec["sigma_hat_phase"]
        ordered_correctly = g_ab["mean_delta"] > b_ab["mean_delta"]
        good_passes = bool(g_ab["accepted_task"])
        bad_stays_below = bool(not b_ab["accepted_task"])
        h6_accepted = bool(ordered_correctly and good_passes and bad_stays_below)
        verdict = {
            "h6_accepted": h6_accepted,
            "anti_bias_consensus": {
                "good_passes": good_passes,
                "bad_stays_below": bad_stays_below,
                "ordered_correctly": ordered_correctly,
                "good_mean_delta": g_ab["mean_delta"],
                "good_median_delta": g_ab["median_delta"],
                "good_margin": g_ab["margin"],
                "good_n": g_ab["n_measurements"],
                "good_sign_test_p": g_ab["sign_test_p"],
                "bad_mean_delta": b_ab["mean_delta"],
                "bad_median_delta": b_ab["median_delta"],
                "bad_margin": b_ab["margin"],
                "bad_n": b_ab["n_measurements"],
                "calibration_ab_sigma_hat": sigma_cal,
                "calibration_ab_n": cal_rec["n_measurements"],
                "separation": round(g_ab["mean_delta"] - b_ab["mean_delta"], 6),
                "required_n_at_observed_mean": round(
                    (SIGMA_MULTIPLE * sigma_cal / g_ab["mean_delta"]) ** 2, 1)
                if g_ab["mean_delta"] > 0 else None,
                "note_median_guard": ("noise_aware_acceptance median_delta>0 guard "
                                      "NOT applicable to ordinal consensus verdicts "
                                      "(ties make median 0 by construction); task "
                                      "acceptance = mean_delta > margin + sign test"),
            },
        }
        verdict["note"] = (
            "H6 ACCEPTED: anti-bias consensus judge metric becomes the evolution "
            "eval metric — wire judge_consensus_metric(anti_bias=True) as the "
            "default pair_metric in the gate path, bump JUDGE_CONSENSUS_IMPL_VERSION"
            if h6_accepted else
            "H6 NOT accepted at n=60: the examples ARE the ceiling — escalate with "
            "the n=60 evidence and pivot to the dataset rebuild (stronger-signal "
            "holdout examples, n 30->60+, holdout cache key bump v2->v3)")
        out["verdict"] = verdict
        out_path.write_text(json.dumps(out, indent=2))
        print(json.dumps(verdict, indent=2), flush=True)

    print("\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
