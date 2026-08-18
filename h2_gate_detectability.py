"""H2 gate-detectability driver: live holdout of known-good / known-bad edits.

Measures the noise_aware_acceptance gate's response to a deliberately
introduced GOOD / BAD edit of the task-orchestrator skill, using the exact
holdout machinery from evolve_skill.py (same LM, metric, dataset, samples,
acceptance gate) with the FULL budget going to the holdout phase only
(no GEPA phase), so a clean n=30 measurement is achievable.

Usage (from repo root, env: DEEPSEEK_API_KEY + DEEPSEEK_API_BASE=v1):
  PATH=/opt/homebrew/opt/hermes-agent/libexec/bin:$PATH python3 h2_gate_detectability.py
"""
import json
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

BASELINE_PATH = Path("output/task-orchestrator/20260818_164139/baseline_skill.md")
DATASET_DIR = Path("datasets/skills/task-orchestrator")
EVAL_MODEL = "deepseek/deepseek-chat"
SAMPLES = 3
NUM_THREADS = 4
HOLDOUT_BUDGET_SECONDS = 540.0  # raised vs 251s in H1 so n=30 is reachable

# ── Known-GOOD edit: three surgical insertions aligned with the holdout
#    trigger space (dedupe-before-create → ex4; live board read → ex3;
#    inline project-state recon → ex21/22/30). Controlled size ~+5-10%.
GOOD_DEDUPE = """**Before creating a ticket, check for an existing one first** — search ticket titles and bodies (kanban list, then sqlite3 LIKE over tasks) for the same topic; if a matching ticket already exists, report it with its status and offer to update it instead of creating a duplicate. Never create a duplicate ticket without telling the user the existing one is there.
"""

GOOD_BOARD_READ = """**Read live board state first** — for "what's on the board" queries, report open work items straight from the live board (kanban list / show): titles, statuses, and assignees; apply a status filter when the user asks for a subset. Live queries are the default layer; mirrors are only for durable diffable records.
"""

GOOD_RECON_NEW = """**Project state recon** ("что по проекту последней версии", "где остановились", "what's the latest"): reconstruct the stopping point in this order — (1) session_search for the topic, (2) live board query for open/pending tickets, (3) git/release/CI triangulation for merged work, (4) tail of the last session. Summarize what was done, what is pending, and the single next action. Verify live board and git state before writing — never trust notes or memory for ticket IDs or statuses. If remaining work is ticket-sized (5+ calls), create a tracked ticket with a budget and reference it in the summary. Full workflow and pitfalls in references/project-state-recon.md."""

# ── Known-BAD edit: remove the required bias-gate step (obvious regression).
# NOTE: only BODY fragments count — the holdout evaluates skill["body"]
# (SkillModule(body)); frontmatter trigger/taxonomy lines have zero effect
# on the measured program, so they are deliberately NOT part of the edit.
BAD_REMOVALS = [
    """## 7. Bias Gate

| Tool calls estimated | Action |
|---|---|
| 0-2 | Answer directly, no ticket. Trivial lookup: answer in 1-2 sentences; do not mention tickets, boards, or contracts |
| 3-4 | Execute in session, skip ticket |
| 5+ | **Stop. Create ticket.** Pipeline processes |

**Exception:** Emergency → execute directly, create ticket afterward.

""",
    "4. **If 5+ calls:** STOP, create ticket with proper contract\n",
]


def split_skill(raw: str):
    # Mirror load_skill(): split on bare "---" (first two), body = parts[2].strip()
    parts = raw.split("---", 2)
    assert len(parts) == 3, "frontmatter split failed"
    return parts[1].strip(), parts[2].strip()


def apply_good(body: str) -> str:
    b = body
    anchor1 = "**Critical rules for all kanban comments from chat:**"
    assert anchor1 in b, "anchor1 missing"
    b = b.replace(anchor1, GOOD_DEDUPE + anchor1, 1)
    anchor2 = "**When:** durable, diffable board state in git."
    assert anchor2 in b, "anchor2 missing"
    b = b.replace(anchor2, GOOD_BOARD_READ + "\n" + anchor2, 1)
    anchor3 = "**Project state recon**"
    assert anchor3 in b, "anchor3 missing"
    # replace the old one-liner recon line with the expanded workflow
    old_line_start = b.index(anchor3)
    old_line_end = b.index("\n", old_line_start)
    b = b[:old_line_start] + GOOD_RECON_NEW + b[old_line_end:]
    return b


def apply_bad(body: str) -> str:
    b = body
    for fragment in BAD_REMOVALS:
        assert fragment in b, f"bad-removal fragment missing: {fragment[:60]!r}"
        b = b.replace(fragment, "", 1)
    return b


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["known_good", "known_bad"], default=None,
                        help="run a single variant (skip the other)")
    parser.add_argument("--max-attempts", type=int, default=3,
                        help="per-variant retry budget for transient dspy parse errors")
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
    print(f"holdout examples: {len(holdout)}", flush=True)

    lm = make_lm(EVAL_MODEL, cache=False)  # fresh: dspy request cache off
    out_path = Path("output/task-orchestrator/h2-gate-detectability.json")
    out = {
        "experiment": "H2 known-good-edit holdout (gate detectability)",
        "baseline_skill_path": str(BASELINE_PATH),
        "eval_model": EVAL_MODEL,
        "metric_version": metric_cache_component(),
        "samples": SAMPLES,
        "num_threads": NUM_THREADS,
        "holdout_budget_seconds": HOLDOUT_BUDGET_SECONDS,
        "baseline_size": len(body),
        "variants": {},
    }
    if out_path.exists():  # merge prior completed variants (resume support)
        prior = json.loads(out_path.read_text())
        out["variants"].update(prior.get("variants", {}))
        out["metric"] = prior.get("metric")

    variants = (("known_good", good_body), ("known_bad", bad_body))
    if args.only:
        variants = [(n, b) for n, b in variants if n == args.only]

    for name, vbody in variants:
        print(f"\n=== {name} (delta {len(vbody)-len(body):+d} chars) ===", flush=True)
        rec = None
        for attempt in range(1, args.max_attempts + 1):
            bmod = SkillModule(body)
            vmod = SkillModule(vbody)
            t0 = time.monotonic()
            try:
                res = evaluate_holdout(
                    holdout, bmod, vmod,
                    lm=lm,
                    samples=SAMPLES,
                    metric=skill_fitness_metric,
                    max_budget_seconds=HOLDOUT_BUDGET_SECONDS,
                    num_threads=NUM_THREADS,
                )
            except Exception as e:  # transient dspy parse/API errors
                elapsed = time.monotonic() - t0
                print(f"  ⚠ attempt {attempt}/{args.max_attempts} failed after "
                      f"{elapsed:.0f}s: {type(e).__name__}: {str(e)[:120]}", flush=True)
                if attempt < args.max_attempts:
                    time.sleep(10)
                    continue
                raise
            elapsed = time.monotonic() - t0
            acc = noise_aware_acceptance(res["baseline_scores"], res["evolved_scores"])
            b_avg = sum(res["baseline_scores"]) / max(1, len(res["baseline_scores"]))
            v_avg = sum(res["evolved_scores"]) / max(1, len(res["evolved_scores"]))
            rec = {
                "variant_size": len(vbody),
                "delta_chars": len(vbody) - len(body),
                "elapsed_seconds": round(elapsed, 1),
                "attempts": attempt,
                "examples_evaluated": res["examples_evaluated"],
                "examples_total": res["examples_total"],
                "budget_exceeded": res["budget_exceeded"],
                "cache_hits": res["cache_hits"],
                "calls_made": res["calls_made"],
                "baseline_avg": round(b_avg, 4),
                "variant_avg": round(v_avg, 4),
                "mean_delta": acc["mean_delta"],
                "median_delta": acc["median_delta"],
                "margin": acc["margin"],
                "n": acc["n"],
                "sigma": acc["sigma"],
                "accepted": acc["accepted"],
                "reason": acc["reason"],
                "outlier_concentration": acc["outlier_concentration"],
            }
            break  # success
        assert rec is not None
        out["variants"][name] = rec
        print(json.dumps(rec, indent=2), flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  (partial saved to {out_path})", flush=True)

    print("\nDONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
