"""H4 evidence capture: raw judge exchanges on 2 examples (audit trail).

Shows the judge's primacy bias directly: same baseline/good outputs judged
in BOTH presentation orders. Writes output/task-orchestrator/h4-judge-evidence.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evolution.skills.evolve_skill import SkillModule, make_lm  # noqa: E402
from evolution.core.dataset_builder import EvalDataset  # noqa: E402
from evolution.core.fitness import (  # noqa: E402
    _build_judge_prompt,
    _parse_pair_verdict,
)
from h2_gate_detectability import (  # noqa: E402
    BASELINE_PATH,
    apply_bad,
    apply_good,
    split_skill,
)

raw = BASELINE_PATH.read_text()
_, body = split_skill(raw)
good_body = apply_good(body)
bad_body = apply_bad(body)

holdout = EvalDataset.load(Path("datasets/skills/task-orchestrator")).to_dspy_examples("holdout")

lm = make_lm("deepseek/deepseek-chat", cache=False)
bmod, gmod, badmod = SkillModule(body), SkillModule(good_body), SkillModule(bad_body)

evidence = {"examples": []}
for ex_idx in (0, 1, 7):  # spread across the set
    ex = holdout[ex_idx]
    with __import__("dspy").context(lm=lm):
        base_out = bmod(task_input=ex.task_input).output
        good_out = gmod(task_input=ex.task_input).output
        bad_out = badmod(task_input=ex.task_input).output
    rec = {"ex_idx": ex_idx, "task_input": ex.task_input[:200]}
    for label, cand_out in (("known_good", good_out), ("known_bad", bad_out)):
        rec[label] = {"output_len": len(cand_out), "base_len": len(base_out)}
        for cf, order in ((True, "candidate-first"), (False, "baseline-first")):
            prompt = _build_judge_prompt(ex, base_out, cand_out, candidate_first=cf)
            resp = lm(prompt)
            text = resp[0] if isinstance(resp, (list, tuple)) else resp
            if isinstance(text, dict):
                text = text.get("text", "")
            verdict = _parse_pair_verdict(str(text), cf)
            rec[label][order] = {"judge_reply": str(text)[:80], "verdict": verdict}
    evidence["examples"].append(rec)
    print(json.dumps(rec, indent=1)[:1200], flush=True)

out = Path("output/task-orchestrator/h4-judge-evidence.json")
out.write_text(json.dumps(evidence, indent=2))
print(f"\nWROTE {out}", flush=True)
