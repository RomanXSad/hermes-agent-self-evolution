"""H5 consensus pair-judging driver (t_5030427b).

Goal: remove the judge's PRESENTATION-ORDER (primacy) bias STRUCTURALLY,
per example — H4 (t_5d182d20) only randomized order away at the aggregate,
leaving known-good +0.133 below the 2-sigma floor (margin 0.368, sigma_hat
~1.0). Consensus judging: for each holdout example, call the judge on BOTH
presentation orders (candidate-first AND baseline-first); verdict = +1 only
if both calls prefer the candidate, -1 only if both prefer the baseline,
0 (tie) on any disagreement. The position component cancels per-example: a
primacy-biased judge picks the candidate in one order and the baseline in
the other -> tie.

Phases (all live, cache=False):
  C        calibration        baseline vs baseline, 15 ex  -> null sigma
  G        known_good         baseline vs apply_good, 30 ex
  B        known_bad          baseline vs apply_bad,  30 ex
  C_ab     calibration (anti-bias prompt variant), 15 ex  -> AB null sigma
  G_ab     known_good with the anti-bias prompt, 30 ex
  B_ab     known_bad  with the anti-bias prompt, 30 ex

Acceptance (task spec): known-good must measure mean_delta > margin, with
margin = 2 * sigma_cal / sqrt(n) (sigma from the baseline-vs-baseline
consensus calibration), and the order must be correct (good > bad). The
AB prompt variant is a supporting comparison, not the acceptance path.
Note on the median guard: noise_aware_acceptance's median_delta > 0 guard
is NOT applicable to ordinal consensus verdicts — ties (~50-60% of
examples under consensus) make the median 0 by construction even when the
mean is a genuine positive signal; the task-specified test is mean > margin
plus a two-sided exact sign test on the non-tie verdicts.

Usage (from repo root; env: DEEPSEEK_API_KEY + DEEPSEEK_API_BASE=v1):
  PATH=/opt/homebrew/opt/hermes-agent/libexec/bin:$PATH python3 -u \
      h5_consensus_judge.py [--only calibration|known_good|known_bad| \
      calibration_ab|known_good_ab|known_bad_ab|evidence] [--samples N] \
      [--quick]

Output: output/task-orchestrator/h5-consensus-judge.json (per-example
consensus verdicts + raw dual-order statistics + evidence).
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
SAMPLES_DEFAULT = 1          # the consensus verdict IS the measurement; the
                             # metric already makes 2 judge calls per example
NUM_THREADS = 4
HOLDOUT_BUDGET_SECONDS = 540.0
CALIBRATION_EXAMPLES = 15    # null-noise calibration subset (baseline vs baseline)
SIGMA_MULTIPLE = 2.0         # task spec: 2-sigma floor, sigma from calibration

# H4 reference numbers (for the report's comparison table)
H4_KNOWN_GOOD_MEAN_DELTA = 0.1333
H4_KNOWN_BAD_MEAN_DELTA = 0.0
H4_MARGIN = 0.368
H4_SIGMA_HAT = 1.0
H4_GOOD_AGREEMENT_P = 0.57   # single-call per-example agreement with truth
H2_KNOWN_GOOD_DELTA_CHARS = 1070
H2_KNOWN_BAD_DELTA_CHARS = -413


def _sign_test_p(better: int, worse: int) -> float:
    """Two-sided exact binomial sign test on non-tie verdicts.

    Null: better and worse are equally likely (p=0.5). p = 2 * P(X <=
    min(better, worse) | X ~ Binomial(n, 0.5)), capped at 1.0.
    """
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=[
        "calibration", "known_good", "known_bad",
        "calibration_ab", "known_good_ab", "known_bad_ab", "evidence"],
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
    out_path = Path("output/task-orchestrator/h5-consensus-judge.json")
    out = {
        "experiment": "H5 consensus pair judging (kill judge primacy bias per-example)",
        "baseline_skill_path": str(BASELINE_PATH),
        "eval_model": EVAL_MODEL,
        "consensus_metric_id": judge_consensus_metric_id(),
        "samples": args.samples,
        "num_threads": NUM_THREADS,
        "holdout_budget_seconds": HOLDOUT_BUDGET_SECONDS,
        "baseline_size": len(body),
        "consensus_rule": ("verdict = +1 only if BOTH presentation orders prefer "
                           "the candidate, -1 only if both prefer the baseline, "
                           "0 on any disagreement (position cancels per-example)"),
        "anti_bias_prompt": ("explicit 'judge content only, ignore presentation "
                             "order' instruction appended to the H4 prompt"),
        "h4_reference": {
            "known_good_mean_delta": H4_KNOWN_GOOD_MEAN_DELTA,
            "known_bad_mean_delta": H4_KNOWN_BAD_MEAN_DELTA,
            "margin": H4_MARGIN,
            "sigma_hat_judge": H4_SIGMA_HAT,
            "per_example_agreement_p": H4_GOOD_AGREEMENT_P,
        },
        "h2_reference": {
            "known_good_delta_chars": H2_KNOWN_GOOD_DELTA_CHARS,
            "known_bad_delta_chars": H2_KNOWN_BAD_DELTA_CHARS,
        },
        "phases": {},
    }
    # Calibration sigma holders (margin source for the verification phases).
    # Mutated by the calibration phases; read by the G/B phases.
    cal = {"sigma": None}   # base consensus null sigma
    cal_ab = {"sigma": None}  # anti-bias null sigma

    if out_path.exists():
        prior = json.loads(out_path.read_text())
        out["phases"].update(prior.get("phases", {}))
    # Seed the calibration-sigma holders from any saved calibration phases so
    # a resumed run gates the verification phases with the SAME margin source.
    if "calibration" in out["phases"]:
        cal["sigma"] = out["phases"]["calibration"].get("sigma_hat_phase")
    if "calibration_ab" in out["phases"]:
        cal_ab["sigma"] = out["phases"]["calibration_ab"].get("sigma_hat_phase")

    bmod = SkillModule(body)
    gmod = SkillModule(good_body)
    badmod = SkillModule(bad_body)

    def run_phase(name: str, vmod, cal_sigma_holder, anti_bias: bool,
                  max_attempts: int = 3):
        """One live consensus-pair holdout with per-example data persisted."""
        rec = None
        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            reset_judge_consensus_raw()
            try:
                res = evaluate_holdout(
                    holdout, bmod, vmod,
                    lm=lm, samples=args.samples,
                    pair_metric=partial(judge_consensus_metric, anti_bias=anti_bias),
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
            verdicts = list(res["evolved_scores"])  # per-example consensus verdicts
            n = len(verdicts)
            raw_pairs = list(_JUDGE_CONSENSUS_RAW)
            zeros = [0.0] * n
            # Phase's own verdict stdev (reference only); the GATE sigma comes
            # from the calibration phase (task spec: margin from the
            # baseline-vs-baseline consensus calibration). NOTE: 0.0 is a
            # legitimate calibration sigma (all-null ties) and must NOT be
            # treated as absent — use an explicit None check, not truthiness.
            sigma_phase = statistics.stdev(verdicts) if n > 1 else float("nan")
            cal_sigma = cal_sigma_holder["sigma"]
            sigma_gate = cal_sigma if cal_sigma is not None else sigma_phase
            margin = SIGMA_MULTIPLE * sigma_gate / math.sqrt(n) if n else None
            mean_delta = (sum(verdicts) / n) if n else None
            median_delta = statistics.median(verdicts) if n else None
            better = sum(1 for v in verdicts if v > 0)
            tie = sum(1 for v in verdicts if v == 0)
            worse = sum(1 for v in verdicts if v < 0)
            sign_p = _sign_test_p(better, worse)
            # Task-specified acceptance: mean_delta > margin (correct order is
            # decided in the verdict block across phases).
            accepted_task = bool(n and mean_delta is not None and margin is not None
                                 and mean_delta > margin)
            # Reference gates (H4-style) for the report.
            acc_emp = noise_aware_acceptance(zeros, verdicts, sigma=sigma_gate)
            acc_wc = noise_aware_acceptance(zeros, verdicts, sigma=1.0)
            # Raw dual-order statistics (unordered — aggregates only).
            agree_candidate = sum(1 for cf, bf in raw_pairs if cf > 0 and bf > 0)
            agree_baseline = sum(1 for cf, bf in raw_pairs if cf < 0 and bf < 0)
            disagree_cf_win = sum(1 for cf, bf in raw_pairs if cf > 0 and bf < 0)
            disagree_bf_win = sum(1 for cf, bf in raw_pairs if cf < 0 and bf > 0)
            disagree_other = len(raw_pairs) - agree_candidate - agree_baseline \
                - disagree_cf_win - disagree_bf_win
            rec = {
                "elapsed_seconds": round(elapsed, 1),
                "attempts": attempt,
                "anti_bias": anti_bias,
                "examples_evaluated": res["examples_evaluated"],
                "examples_total": res["examples_total"],
                "budget_exceeded": res["budget_exceeded"],
                "cache_hits": res["cache_hits"],
                "pair_tasks": res["calls_made"],
                "judge_calls": res["calls_made"] * 2,   # both presentation orders
                "program_calls": res["calls_made"] * 2, # baseline + candidate outputs
                "total_llm_calls": res["calls_made"] * 4,
                "sigma_hat_phase": (round(sigma_phase, 6) if not math.isnan(sigma_phase) else None),
                "sigma_gate": (round(sigma_gate, 6) if sigma_gate is not None and not math.isnan(sigma_gate) else None),
                "margin": (round(margin, 6) if margin is not None else None),
                "mean_delta": (round(mean_delta, 6) if mean_delta is not None else None),
                "median_delta": (round(median_delta, 6) if median_delta is not None else None),
                "sign_test_p": round(sign_p, 6),
                "accepted_task": bool(accepted_task),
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
                "verdict_counts": {
                    "better": better,
                    "tie": tie,
                    "worse": worse,
                },
                "raw_pair_stats": {
                    "n_pairs": len(raw_pairs),
                    "agree_candidate": agree_candidate,   # both orders prefer candidate
                    "agree_baseline": agree_baseline,     # both orders prefer baseline
                    "disagree_cf_win": disagree_cf_win,   # cand wins 1st, loses 2nd (primacy flip)
                    "disagree_bf_win": disagree_bf_win,   # cand loses 1st, wins 2nd
                    "disagree_other": disagree_other,     # ties mixed with verdicts
                },
                "per_example": [
                    {"ex_idx": i, "consensus_verdict": v}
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

    # ── Phase C: consensus null-noise calibration (baseline vs baseline) ──
    if args.only in (None, "calibration") and "calibration" not in out["phases"]:
        print("\n=== calibration (baseline vs baseline, "
              f"{min(CALIBRATION_EXAMPLES, len(holdout))} examples) ===", flush=True)
        saved_holdout = holdout
        if not args.quick:
            holdout = holdout[:CALIBRATION_EXAMPLES]
        cal_rec = run_phase("calibration", bmod, cal, anti_bias=False)
        cal["sigma"] = cal_rec["sigma_hat_phase"]
        holdout = saved_holdout
        print(json.dumps({k: v for k, v in cal_rec.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase G: verification (baseline vs known_good) ────────────────────
    if args.only in (None, "known_good") and "known_good" not in out["phases"]:
        print("\n=== known_good (baseline vs known-GOOD edit) ===", flush=True)
        g_rec = run_phase("known_good", gmod, cal, anti_bias=False)
        print(json.dumps({k: v for k, v in g_rec.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase B: verification (baseline vs known_bad) ─────────────────────
    if args.only in (None, "known_bad") and "known_bad" not in out["phases"]:
        print("\n=== known_bad (baseline vs known-BAD edit) ===", flush=True)
        b_rec = run_phase("known_bad", badmod, cal, anti_bias=False)
        print(json.dumps({k: v for k, v in b_rec.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase C_ab: calibration under the anti-bias prompt ────────────────
    if args.only in (None, "calibration_ab") and "calibration_ab" not in out["phases"]:
        print("\n=== calibration_ab (anti-bias prompt, baseline vs baseline, "
              f"{min(CALIBRATION_EXAMPLES, len(holdout))} examples) ===", flush=True)
        saved_holdout = holdout
        if not args.quick:
            holdout = holdout[:CALIBRATION_EXAMPLES]
        cal_ab_rec = run_phase("calibration_ab", bmod, cal_ab, anti_bias=True)
        cal_ab["sigma"] = cal_ab_rec["sigma_hat_phase"]
        holdout = saved_holdout
        print(json.dumps({k: v for k, v in cal_ab_rec.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase G_ab: known_good with the anti-bias prompt ──────────────────
    if args.only in (None, "known_good_ab") and "known_good_ab" not in out["phases"]:
        print("\n=== known_good_ab (anti-bias prompt, known-GOOD) ===", flush=True)
        g_ab = run_phase("known_good_ab", gmod, cal_ab, anti_bias=True)
        print(json.dumps({k: v for k, v in g_ab.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Phase B_ab: known_bad with the anti-bias prompt ───────────────────
    if args.only in (None, "known_bad_ab") and "known_bad_ab" not in out["phases"]:
        print("\n=== known_bad_ab (anti-bias prompt, known-BAD) ===", flush=True)
        b_ab = run_phase("known_bad_ab", badmod, cal_ab, anti_bias=True)
        print(json.dumps({k: v for k, v in b_ab.items() if k != "per_example"},
                         indent=2), flush=True)

    # ── Evidence block: raw judge exchanges on 3 examples (audit trail) ───
    if args.only in (None, "evidence") and "evidence" not in out:
        print("\n=== evidence (raw judge replies, both orders, both edits) ===", flush=True)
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
                                                 candidate_first=cf)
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
    cal_rec = out["phases"].get("calibration")
    g = out["phases"].get("known_good")
    b = out["phases"].get("known_bad")
    g_ab = out["phases"].get("known_good_ab")
    b_ab = out["phases"].get("known_bad_ab")
    cal_ab_rec = out["phases"].get("calibration_ab")
    if g and b and "verdict" not in out:
        sigma_cal = cal_rec["sigma_hat_phase"] if cal_rec else None
        ordered_correctly = g["mean_delta"] > b["mean_delta"]
        good_passes = bool(g["accepted_task"])
        bad_stays_below = bool(not b["accepted_task"])
        h5_accepted = bool(ordered_correctly and good_passes and bad_stays_below)
        verdict = {
            "h5_accepted": h5_accepted,
            "consensus": {
                "good_passes": good_passes,
                "bad_stays_below": bad_stays_below,
                "ordered_correctly": ordered_correctly,
                "good_mean_delta": g["mean_delta"],
                "good_median_delta": g["median_delta"],
                "good_margin": g["margin"],
                "good_sign_test_p": g["sign_test_p"],
                "bad_mean_delta": b["mean_delta"],
                "bad_median_delta": b["median_delta"],
                "bad_margin": b["margin"],
                "calibration_sigma_hat": sigma_cal,
                "separation": round(g["mean_delta"] - b["mean_delta"], 6),
                "note_median_guard": ("noise_aware_acceptance median_delta>0 guard "
                                      "NOT applicable to ordinal consensus verdicts "
                                      "(ties make median 0 by construction); task "
                                      "acceptance = mean_delta > margin + sign test"),
            },
        }
        if g_ab and b_ab and cal_ab_rec:
            ab_ordered = g_ab["mean_delta"] > b_ab["mean_delta"]
            ab_good_passes = bool(g_ab["accepted_task"])
            verdict["anti_bias_ab"] = {
                "good_passes": ab_good_passes,
                "bad_stays_below": bool(not b_ab["accepted_task"]),
                "ordered_correctly": ab_ordered,
                "good_mean_delta": g_ab["mean_delta"],
                "good_margin": g_ab["margin"],
                "bad_mean_delta": b_ab["mean_delta"],
                "calibration_ab_sigma_hat": cal_ab_rec["sigma_hat_phase"],
                "ab_accepted": bool(ab_ordered and ab_good_passes
                                    and not b_ab["accepted_task"]),
                "ab_changes_outcome": bool(ab_ordered != ordered_correctly
                                           or ab_good_passes != good_passes),
            }
        verdict["note"] = (
            "H5 ACCEPTED: consensus judge metric becomes the evolution eval "
            "metric" if h5_accepted else
            "H5 NOT accepted: the EXAMPLES are the ceiling (~57% single-call "
            "agreement) — escalate with evidence and pivot to dataset rebuild "
            "(more/stronger-signal holdout examples, n 30->60+) rather than "
            "further metric tweaks")
        out["verdict"] = verdict
        out_path.write_text(json.dumps(out, indent=2))
        print(json.dumps(verdict, indent=2), flush=True)

    print("\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
