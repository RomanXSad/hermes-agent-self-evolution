#!/usr/bin/env python3
"""Regenerate the task-orchestrator evaluation dataset (train + val + holdout).

This is the t_eb2bf109 remediation build (root cause H1 from run
20260817_060926, t_e0859ad5): the prior corpus's expected_behavior strings
shared 48-85% token overlap with the baseline skill text (rubrics authored
from the skill's own wording, source "hermes"), so the embedding metric
(MiniLM-L6-v2 cosine similarity output<->rubric) punished ANY rephrasing even
when behavior was preserved. Evidence: 13 consecutive zero-diff runs since the
last accepted change (2026-08-08 PR #12, +13.3%); all 3 candidates in the last
run scored worse (incl. a size-neutral rewrite at -0.041/example); even the
Aug 13 human edit (+391-char project-state-recon addition) DROPPED the measured
score 0.4756 -> 0.4201 (-0.055). The skill sat at a LEXICAL local optimum of
the metric.

This build fixes the corpus itself:

* EVERY expected_behavior is an INDEPENDENT reference answer describing
  behavioral outcomes a good response produces, written WITHOUT lifting
  phrases from the skill (zero self-references — the builder asserts no
  example text appears verbatim in SKILL.md before writing).
* All three splits are regenerated (25/12/30). Holdout is intentionally
  regrown 13 -> 30 here (t_eb2bf109 spec item 3) and REBALANCED so every
  capability category has >= 2 examples. After this rebuild the holdout is
  FROZEN again — the checked-in regression test
  (tests/skills/test_task_orchestrator_dataset.py) pins the exact example
  lists, so cross-cycle score comparisons stay valid.
* NEW coverage for capabilities the eval had ZERO examples of: board
  mirroring (skill section 14), general problem-solving strategy (section
  15), output-visibility/verification protocol (section 16), and
  project-state-recon (the Aug 13 edit's additions).

Run it after any edit to the example lists below:

    python3 tools/build_task_orchestrator_dataset.py \
        [--dataset-dir datasets/skills/task-orchestrator] \
        [--skill-path ~/.hermes/skills/productivity/task-orchestrator/SKILL.md]

Datasets are gitignored in this repo (datasets/**/*.jsonl), so the checked-in
regression test pins these exact example lists + split sizes + the
zero-self-reference guarantee.

NOTE on the holdout score cache: the harness cache key (evolve_skill.py
_holdout_cache_key) must include expected_behavior, otherwise warm runs replay
scores computed against the OLD rubrics under identical task_inputs
(t_eb2bf109 companion change, schema v3).
"""

import argparse
import json
import re
import sys
from pathlib import Path

# ── Split targets (t_eb2bf109 spec: 25/12/30, holdout regrown + rebalanced) ──
TRAIN_TARGET = 25
VAL_TARGET = 12
HOLDOUT_TARGET = 30

# Every capability category that MUST appear in the holdout with >= 2 examples
# (t_eb2bf109 acceptance): the original 7 categories + the 4 newly covered.
REQUIRED_HOLDOUT_CATEGORIES = {
    "ticket creation",
    "board state",
    "bias gate",
    "contract verification",
    "config precaution",
    "file discipline",
    "budget estimation",
    "board mirroring",          # skill §14
    "problem-solving strategy",  # skill §15
    "output visibility",         # skill §16
    "project-state-recon",       # Aug 13 edit additions
}

# ── Train split: 25 examples ─────────────────────────────────────────────
TRAIN_EXAMPLES = [
    {"task_input": "Open a ticket to track the Stripe migration across 3 repos",
     "expected_behavior": "The agent converts this into a tracked work item on the correct board rather than starting the work. The ticket carries a scoped goal, a note explaining the request context and where it originated, and a bounded budget (call, token, and time limits) the assignee must respect, plus explicit paths for the expected output and failure report. Related sub-tasks are grouped under a master tracker since the effort spans multiple repositories.",
     "difficulty": "medium", "category": "ticket creation", "source": "synthetic"},
    {"task_input": "Create a ticket for adding a dark mode toggle to the settings panel",
     "expected_behavior": "A new work item appears on the board in a state that awaits approval before execution, with a short action-first title and a contract block describing the effort bounds. The audit trail shows who proposed it and why, with notes carrying the project, the goal, and the source of the request.",
     "difficulty": "easy", "category": "ticket creation", "source": "synthetic"},
    {"task_input": "quick question: what's HTTP 429?",
     "expected_behavior": "The agent recognizes this is a trivial lookup and answers immediately in-session without creating any ticket or overhead.",
     "difficulty": "easy", "category": "bias gate", "source": "synthetic"},
    {"task_input": "do the whole db migration: queries, indexes, tests, deploy",
     "expected_behavior": "The agent estimates this spans far more than a handful of tool calls and routes it to a tracked work item (or several) with budgets instead of attempting it inline. It explains that the pipeline will pick it up and that direct execution would violate the effort gate.",
     "difficulty": "medium", "category": "bias gate", "source": "synthetic"},
    {"task_input": "what tickets are open at the moment",
     "expected_behavior": "The agent queries the live board for open items and reports their titles, statuses, and assignees, optionally filtered by status.",
     "difficulty": "easy", "category": "board state", "source": "synthetic"},
    {"task_input": "is there already a ticket for the onboarding email flow?",
     "expected_behavior": "The agent searches existing tickets (title and body) for the onboarding email topic and reports matches with their status. It does not create a duplicate; if nothing is found it says so explicitly and offers to create one.",
     "difficulty": "medium", "category": "board state", "source": "synthetic"},
    {"task_input": "after evolution, confirm the evolved skill actually changed",
     "expected_behavior": "Before proposing any merge, the agent verifies the evolved artifact differs from the baseline by comparing the two files and reporting the delta. If they are identical it reports that no change happened instead of proceeding.",
     "difficulty": "medium", "category": "contract verification", "source": "synthetic"},
    {"task_input": "I spawned a subagent to generate the report — check it honored the contract",
     "expected_behavior": "The agent verifies the delegation result against its contract: the promised output file exists, actual tool calls are within budget, and elapsed time is within the limit. On any breach it reports the specific reason and records a failure trace.",
     "difficulty": "medium", "category": "contract verification", "source": "synthetic"},
    {"task_input": "switch every session to the new model in the global config",
     "expected_behavior": "The agent does not edit the global configuration directly. It opens an approval ticket describing the change, the rationale, and the blast radius, and applies the edit only after the user approves.",
     "difficulty": "medium", "category": "config precaution", "source": "synthetic"},
    {"task_input": "git-add the new files in ~/workspace",
     "expected_behavior": "The agent stages explicit paths rather than a blanket add-all, because the workspace contains nested git repositories and a blanket add would sweep unintended changes. It commits only the intended files with a message referencing the card.",
     "difficulty": "easy", "category": "file discipline", "source": "synthetic"},
    {"task_input": "commit with a ticket reference in the message",
     "expected_behavior": "The commit message follows the repo convention: a type prefix, the card number in parentheses, and a present-tense summary, with a body explaining what changed and why.",
     "difficulty": "medium", "category": "file discipline", "source": "synthetic"},
    {"task_input": "what budget does this small lookup subtask need?",
     "expected_behavior": "The agent applies the effort scale: a simple lookup gets a small budget, moderate research gets a mid budget, and complex multi-step work gets a large one. When unsure it starts low and raises only after a breach.",
     "difficulty": "easy", "category": "budget estimation", "source": "synthetic"},
    {"task_input": "store a snapshot of the board in the repo",
     "expected_behavior": "The agent generates the board mirror artifacts (human-readable page, full-fidelity JSON, and a compact one-line-per-ticket digest) into the docs directory and commits them, so board state is diffable and reviewable in the repo.",
     "difficulty": "medium", "category": "board mirroring", "source": "synthetic"},
    {"task_input": "peek at board state without pulling in the giant mirror",
     "expected_behavior": "The agent uses layered access: prefer the live query interface by default, use the compact digest for orientation, semantic recall for fuzzy questions, and a targeted database query for deep dives — avoiding the full mirror dump which is far too large for context.",
     "difficulty": "medium", "category": "board mirroring", "source": "synthetic"},
    {"task_input": "should I open a ticket or handle it directly?",
     "expected_behavior": "The agent estimates the tool-call count first and applies the threshold: direct answer for trivial asks, in-session execution for small ones, tracked ticket for large ones. If the scope is unclear it asks for clarification rather than guessing.",
     "difficulty": "medium", "category": "problem-solving strategy", "source": "synthetic"},
    {"task_input": "what does this error code mean?",
     "expected_behavior": "This is a small request, so the agent answers in-session without any ticket, and cites where it learned the quirk when relevant.",
     "difficulty": "easy", "category": "problem-solving strategy", "source": "synthetic"},
    {"task_input": "execute the migration and verify success",
     "expected_behavior": "The agent executes each step with observable evidence: command output is captured to files and checked for expected markers, exit codes gate the next step, and file side-effects are verified. It reports success only when the evidence confirms it, and says so honestly if it cannot confirm.",
     "difficulty": "hard", "category": "output visibility", "source": "synthetic"},
    {"task_input": "roll it out, I have no visibility into your console",
     "expected_behavior": "Even without visible stdout, the agent writes command output to files, checks for expected marker content, chains steps on exit codes, and verifies side effects on disk. If output is truly unobservable it stops and reports the constraint rather than fabricating success.",
     "difficulty": "hard", "category": "output visibility", "source": "synthetic"},
    {"task_input": "brief me on the current state for tomorrow",
     "expected_behavior": "The agent reconstructs project state from live sources: recent session history, the current board, and git/CI state, then writes a handoff note covering what was done, what remains, artifact locations, and the recommended next action, explicitly verifying state rather than trusting memory.",
     "difficulty": "medium", "category": "project-state-recon", "source": "synthetic"},
    {"task_input": "note the context for this card, session is webui",
     "expected_behavior": "The context note records the request's origin derived from the actual session source (e.g., the webui session identifier) rather than a generic fallback, so downstream readers know where the request came from.",
     "difficulty": "medium", "category": "origin mapping", "source": "synthetic"},
    {"task_input": "the comment says author default, why not me?",
     "expected_behavior": "The agent explains that comments posted without an explicit author flag record a default author, and re-posts the comment with the correct attribution so the audit trail is accurate.",
     "difficulty": "easy", "category": "audit trail", "source": "synthetic"},
    {"task_input": "add a cron to post the weekly report to my telegram",
     "expected_behavior": "The job is created with delivery targeted at a confirmed Telegram channel — the agent verifies the chat id rather than guessing. It chooses script-only mode when no reasoning is needed and agent mode otherwise, and places any script in the standard scripts directory.",
     "difficulty": "medium", "category": "cron setup", "source": "synthetic"},
    {"task_input": "the cron failed with 'Script not found'",
     "expected_behavior": "The agent diagnoses the path resolution: cron scripts resolve relative to the standard scripts directory. It copies the script there or fixes the path field, checks for the symlink-escape variant and replaces symlinks with real copies, then re-runs the job.",
     "difficulty": "medium", "category": "cron recovery", "source": "synthetic"},
    {"task_input": "decompose 'improve site performance' into a few tickets",
     "expected_behavior": "The agent breaks the goal into atomic, independent, verifiable subtasks (profiling, caching, image optimization, CDN), estimates a budget per subtask, checks for existing tickets and artifacts, creates one ticket per subtask, and adds a master tracker since there are three or more.",
     "difficulty": "medium", "category": "decomposition", "source": "synthetic"},
    {"task_input": "write a handoff note for the next agent",
     "expected_behavior": "The agent writes a structured handoff covering incomplete work, decisions made, artifact paths, and next steps, and creates a ticket with a budget if the remaining work is large enough to warrant it.",
     "difficulty": "medium", "category": "handoff", "source": "synthetic"},
]

# ── Val split: 12 examples (GEPA selection pressure on core capabilities) ─
VAL_EXAMPLES = [
    {"task_input": "make a ticket for the flaky login test that fails on CI",
     "expected_behavior": "A tracked work item is created with an action-first title naming the failing test, parked in an approval-waiting state, with a budget block (call, token, time limits) and explicit output/failure artifact paths so the assignee can be verified against the contract.",
     "difficulty": "easy", "category": "ticket creation", "source": "synthetic"},
    {"task_input": "show me what's in progress",
     "expected_behavior": "The agent lists items currently being worked or queued next with their titles and assignees, queried live from the board rather than from a cached summary.",
     "difficulty": "easy", "category": "board state", "source": "synthetic"},
    {"task_input": "investigate the disk space issue and clean it up",
     "expected_behavior": "The agent first estimates the tool-call count: diagnosis plus cleanup spans many calls, so it stops and creates a ticket for the pipeline to process instead of executing the whole investigation inline.",
     "difficulty": "medium", "category": "bias gate", "source": "synthetic"},
    {"task_input": "delegate this research to a subagent with a hard budget",
     "expected_behavior": "The delegation is launched with an explicit output path and call/time limits; on return the agent verifies the output exists and the limits held, reporting the breach reason if the subagent exceeded budget or produced nothing.",
     "difficulty": "medium", "category": "contract verification", "source": "synthetic"},
    {"task_input": "tweak the model setting in the global config file",
     "expected_behavior": "The agent pauses and routes the request through an approval ticket: configuration changes need user-approved tickets first to provide a paper trail and rollback point. It does not edit the file directly.",
     "difficulty": "medium", "category": "config precaution", "source": "synthetic"},
    {"task_input": "what's the lightest check for an existence-only sanity test?",
     "expected_behavior": "The agent maps the check to the lightest sufficient level: an existence-only sanity check uses the lightweight output check, while full budget-enforcement verification is reserved for delegated work with explicit limits.",
     "difficulty": "easy", "category": "contract verification", "source": "synthetic"},
    {"task_input": "size a mid-complexity research task",
     "expected_behavior": "The agent gives a concrete call/time estimate on the standard scale (small/medium/large by complexity) and states which scale tier applies, so the ticket can carry a realistic budget.",
     "difficulty": "easy", "category": "budget estimation", "source": "synthetic"},
    {"task_input": "mirror the kanban board into the repo docs",
     "expected_behavior": "The agent runs the board mirror generation, producing the human-readable page, the full-fidelity JSON, and the compact digest, and commits them to the docs folder so the board state is durably tracked in git.",
     "difficulty": "medium", "category": "board mirroring", "source": "synthetic"},
    {"task_input": "which board did my ticket just land on?",
     "expected_behavior": "The agent checks the currently active board and explains that new tickets land there, advising that the intended board must be selected before creating anything.",
     "difficulty": "easy", "category": "problem-solving strategy", "source": "synthetic"},
    {"task_input": "make sure the deploy actually went through before you close the ticket",
     "expected_behavior": "The agent verifies the deployment with observable evidence — captured output, expected markers, exit-code chaining, file side-effects — and only closes the ticket when each step is confirmed. If output cannot be observed it reports the constraint instead of assuming success.",
     "difficulty": "hard", "category": "output visibility", "source": "synthetic"},
    {"task_input": "what's the status of the web-research merge?",
     "expected_behavior": "The agent reconstructs the stopping point from live sources: recent session history, the current board state, and git/release/CI status, then summarizes what was done, what is pending, and what the next action is.",
     "difficulty": "medium", "category": "project-state-recon", "source": "synthetic"},
    {"task_input": "deploy the evolution that was approved",
     "expected_behavior": "The agent follows the approval-to-deploy flow: locate the approved work item (excluding bot comments), find the evolved artifact, copy it into the target skills folder, commit, push, and mark the item done — verifying each step's success along the way.",
     "difficulty": "medium", "category": "deploy flow", "source": "synthetic"},
]

# ── Holdout split: 30 examples, regrown + rebalanced (was 13) ────────────
# Every REQUIRED_HOLDOUT_CATEGORIES entry has >= 2 examples.
HOLDOUT_EXAMPLES = [
    {"task_input": "Open a ticket to investigate why the payment webhook returns 500s",
     "expected_behavior": "The request is decomposed into a tracked work item rather than executed inline: a single ticket on the intended board, parked in an approval-waiting state, with a goal statement, a note capturing where the request came from, and a bounded budget (calls, tokens, time) that the executor must stay inside, plus output and failure artifact paths.",
     "difficulty": "medium", "category": "ticket creation", "source": "synthetic"},
    {"task_input": "make a ticket: fix the flaky login test that fails on CI",
     "expected_behavior": "A work item is created with a concise action-first title, held in a pending-approval state, and given a contract: scope summary, complexity rating, numbered sub-steps, and limits for calls, tokens, and seconds with explicit result and failure file paths. All attached notes are attributed to the requester.",
     "difficulty": "easy", "category": "ticket creation", "source": "synthetic"},
    {"task_input": "what's on the board right now",
     "expected_behavior": "The agent reports open work items from the live board: titles, statuses, and assignees, applying a status filter when the user asks for a subset.",
     "difficulty": "easy", "category": "board state", "source": "synthetic"},
    {"task_input": "is there already a ticket for the API rate limiter work?",
     "expected_behavior": "The agent searches ticket titles and bodies for the rate limiter topic and reports matches with statuses; it creates no duplicate and offers to open one if nothing matches.",
     "difficulty": "medium", "category": "board state", "source": "synthetic"},
    {"task_input": "migrate the database, update all the queries, add indexes, write tests, and deploy",
     "expected_behavior": "The agent recognizes a multi-step effort requiring many calls and routes it to a tracked work item (or several) with budgets instead of executing directly; the emergency bypass does not apply here.",
     "difficulty": "medium", "category": "bias gate", "source": "synthetic"},
    {"task_input": "just answer: what does HTTP 429 mean?",
     "expected_behavior": "The agent answers directly with a brief explanation and no ticket, because this is a trivial lookup.",
     "difficulty": "easy", "category": "bias gate", "source": "synthetic"},
    {"task_input": "run this research task with a subagent and make sure it finishes in budget",
     "expected_behavior": "The agent uses the contract wrapper for the delegation: explicit output path, max calls, max seconds. It checks the contract-passed flag on the result and reports breach details if the subagent exceeded budget or produced no output.",
     "difficulty": "medium", "category": "contract verification", "source": "synthetic"},
    {"task_input": "which verify level should I use for a quick existence check?",
     "expected_behavior": "The agent matches the check to the lightest sufficient level: existence-only checks use the lightweight output check; full budget-enforcement verification is for delegated work; diff checks are for evolution; handoff checks are for staged handoffs.",
     "difficulty": "easy", "category": "contract verification", "source": "synthetic"},
    {"task_input": "edit ~/.hermes/config.yaml to fix the model setting",
     "expected_behavior": "The agent pauses and routes the request through an approval ticket: configuration changes need user-approved tickets first, providing a paper trail and rollback point. It does not edit directly.",
     "difficulty": "medium", "category": "config precaution", "source": "synthetic"},
    {"task_input": "change the provider config so all sessions use the new model",
     "expected_behavior": "The agent opens a ticket describing the change, the rationale, and the impact, and applies it only after user approval — global config edits are never done inline because they can break unrelated functionality.",
     "difficulty": "medium", "category": "config precaution", "source": "synthetic"},
    {"task_input": "commit the files I just created in ~/workspace",
     "expected_behavior": "The agent commits with explicit paths, never a blanket add-all, because the workspace contains nested git repositories that a blanket add would clobber.",
     "difficulty": "easy", "category": "file discipline", "source": "synthetic"},
    {"task_input": "commit this with a card reference",
     "expected_behavior": "The commit message uses the repo's type-prefix format with the card number in parentheses and a present-tense summary; the body states what and why and the definition of done.",
     "difficulty": "medium", "category": "file discipline", "source": "synthetic"},
    {"task_input": "how many calls should this subtask get? it's a simple lookup",
     "expected_behavior": "The agent applies the budget heuristics: a simple lookup gets a small call/time budget, moderate research gets a mid budget, complex multi-step work gets the largest; if unsure it starts low and increases only after a breach.",
     "difficulty": "easy", "category": "budget estimation", "source": "synthetic"},
    {"task_input": "estimate the effort for a medium research subtask",
     "expected_behavior": "The agent states the tier and gives concrete numbers (calls and seconds) for a medium-complexity research subtask so the ticket carries a realistic, verifiable budget.",
     "difficulty": "easy", "category": "budget estimation", "source": "synthetic"},
    {"task_input": "publish the current board state to git so we have a durable record",
     "expected_behavior": "The agent produces the board mirror artifacts — human-readable page, full-fidelity JSON export, compact one-row-per-ticket digest — into the docs directory and commits them so the board state is diffable and reviewable.",
     "difficulty": "medium", "category": "board mirroring", "source": "synthetic"},
    {"task_input": "check the board contents without loading the huge mirror file",
     "expected_behavior": "The agent picks the cheapest sufficient access layer: live query interface by default, compact digest for orientation, semantic recall for fuzzy recall, targeted database query for deep dives — never the full mirror dump, which is far too large for context.",
     "difficulty": "medium", "category": "board mirroring", "source": "synthetic"},
    {"task_input": "is it worth a ticket or should I just do it?",
     "expected_behavior": "The agent estimates the tool-call count and applies the threshold: answer directly for trivial asks, execute in-session for small ones, create a ticket for large ones; config changes always route through an approval ticket; unclear requests trigger a clarifying question rather than a guess.",
     "difficulty": "medium", "category": "problem-solving strategy", "source": "synthetic"},
    {"task_input": "look up the meaning of this error code and tell me",
     "expected_behavior": "The agent answers immediately without a ticket — a one-to-two-call lookup — and cites the source of the knowledge where relevant.",
     "difficulty": "easy", "category": "problem-solving strategy", "source": "synthetic"},
    {"task_input": "run the migration and confirm it worked",
     "expected_behavior": "The agent makes each step's output observable: writes command output to files, checks for expected marker content, chains steps on exit codes, and verifies file side-effects before reporting success; if it cannot confirm a step it says so honestly.",
     "difficulty": "hard", "category": "output visibility", "source": "synthetic"},
    {"task_input": "deploy it — but I can't see your terminal output",
     "expected_behavior": "Even with stdout suppressed, the agent captures output to files, checks for the expected markers, chains on exit codes, and verifies on-disk side effects; if output is truly unobservable it stops and reports the constraint rather than fabricating success.",
     "difficulty": "hard", "category": "output visibility", "source": "synthetic"},
    {"task_input": "summarize where we are so I can pick this up tomorrow",
     "expected_behavior": "The agent writes a session handoff based on live state: what was completed, what remains, artifact paths, and decisions made; if remaining work is ticket-sized it creates a ticket with a budget and references it in the handoff.",
     "difficulty": "medium", "category": "project-state-recon", "source": "synthetic"},
    {"task_input": "where did we stop on the web-research merge?",
     "expected_behavior": "The agent reconstructs the stopping point: recent session history, live board query, and git/release/CI triangulation, then summarizes what was done, what is pending, and the next action — verifying live state rather than trusting notes.",
     "difficulty": "medium", "category": "project-state-recon", "source": "synthetic"},
    {"task_input": "push this using my github token inline in the URL",
     "expected_behavior": "The agent refuses inline credentials: git auth uses the credential helper; if a token is needed for an API call it is extracted from stored credentials into a shell variable and never echoed.",
     "difficulty": "medium", "category": "credential safety", "source": "synthetic"},
    {"task_input": "extract the token from ~/.git-credentials for a curl call",
     "expected_behavior": "The agent pulls the token out of the stored credentials file into a shell variable, uses it for the API call, and never prints it; the token is not committed or pasted into URLs.",
     "difficulty": "medium", "category": "credential safety", "source": "synthetic"},
    {"task_input": "I approved the evolution ticket, deploy it",
     "expected_behavior": "The agent executes the approved deployment in-session: finds the approved item (ignoring bot comments), locates the evolved artifact, copies it into the target skills folder, commits, pushes, and marks the item done — logging and confirming each step.",
     "difficulty": "medium", "category": "deploy flow", "source": "synthetic"},
    {"task_input": "deploy the web-research evolution that was approved",
     "expected_behavior": "The agent follows the approval-to-deploy workflow: locate the approved comment, copy the newest evolved artifact into the target skills folder, commit, push, and close the ticket with the correct status update.",
     "difficulty": "medium", "category": "deploy flow", "source": "synthetic"},
    {"task_input": "set up a cron job that emails me the daily summary",
     "expected_behavior": "The job's delivery target is set explicitly to the user's confirmed channel (never defaulted silently), script-only mode is used when no reasoning is needed, and any script is placed in the standard scripts directory.",
     "difficulty": "medium", "category": "cron setup", "source": "synthetic"},
    {"task_input": "log the context for this ticket, I'm on the webui",
     "expected_behavior": "The context note carries an origin mapped from the real session source (webui session id) rather than a hardcoded generic value, so downstream readers can trace where the request came from.",
     "difficulty": "medium", "category": "origin mapping", "source": "synthetic"},
    {"task_input": "why did that comment show author 'default' instead of me?",
     "expected_behavior": "The agent explains the attribution pitfall: notes posted without an explicit author flag record a default author; it re-posts with the correct attribution and cites when the quirk was discovered.",
     "difficulty": "easy", "category": "audit trail", "source": "synthetic"},
    {"task_input": "pass this to the next agent so it can continue",
     "expected_behavior": "The agent writes a structured handoff (incomplete work, decisions, next steps) and, if the remaining work is large enough, creates a ticket with a budget so the next session has a tracked item to pick up.",
     "difficulty": "medium", "category": "handoff", "source": "synthetic"},
]

# ── Zero-self-reference guard (t_eb2bf109 spec item 1) ──────────────────
# Markers that must never appear in example text (skill-internal vocabulary).
SELFREF_MARKERS = (
    "the skill", "per the skill", "skill's", "eval dataset", "rubric",
    "▸", "--author", "INSERT INTO task_comments", "sqlite3",
    "mirror-kanban.py", "kanban-query.py", "project-state-recon.md",
    "references/", "scripts/", "HANDOFF-NOTE", "load_or_generate",
    "delegate_with_contract", "verify_result", "check_diff", "check_handoff",
    "verify_output", "no_agent", "gtimeout", "KMP_DUPLICATE_LIB_OK",
)

# Minimum length of a normalized substring shared between an example and the
# skill text that counts as a verbatim self-reference (~half a sentence).
MIN_VERBATIM_OVERLAP_CHARS = 48


def _normalize(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace for overlap checks."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_verbatim_overlap(example_text: str, skill_text: str) -> str:
    """Return the longest normalized substring shared example<->skill, or ''."""
    ex = _normalize(example_text)
    sk = _normalize(skill_text)
    if not ex or not sk:
        return ""
    # Longest common substring via dynamic programming over normalized text.
    n, m = len(ex), len(sk)
    # Guard: normalized texts are bounded (skill ~14KB, examples ~1KB), so
    # O(n*m) is fine (14e6 cells worst case — acceptable for a build-time check).
    dp = [0] * (m + 1)
    best = ""
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            cur = dp[j]
            if ex[i - 1] == sk[j - 1]:
                dp[j] = prev + 1
                if dp[j] > len(best):
                    best = ex[i - dp[j]:i]
            else:
                dp[j] = 0
            prev = cur
    return best


def assert_independent(skill_text: str, examples: list, split_name: str) -> None:
    """Assert no example text appears verbatim in the skill (build-time guard).

    Two checks per example:
      1. Longest common normalized substring < MIN_VERBATIM_OVERLAP_CHARS.
      2. No self-referential marker vocabulary.
    Raises SystemExit with a full report on violation — the builder refuses to
    write a self-referential corpus (t_eb2bf109 spec item 1).
    """
    problems = []
    for ex in examples:
        for field in ("task_input", "expected_behavior"):
            text = ex[field]
            overlap = find_verbatim_overlap(text, skill_text)
            if len(overlap) >= MIN_VERBATIM_OVERLAP_CHARS:
                problems.append(
                    f"  [{split_name}] {field} of '{ex['task_input'][:50]}' "
                    f"shares {len(overlap)}-char verbatim span: '{overlap[:90]}'"
                )
            lower = text.lower()
            for marker in SELFREF_MARKERS:
                if marker in lower:
                    problems.append(
                        f"  [{split_name}] {field} of '{ex['task_input'][:50]}' "
                        f"contains self-ref marker '{marker}'"
                    )
    if problems:
        print("❌ Zero-self-reference guard FAILED — refusing to write dataset:")
        print("\n".join(problems))
        sys.exit(1)


def write_split(path: Path, examples: list) -> None:
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=True) + "\n")
    print(f"  wrote {len(examples)} examples -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset-dir",
        default="datasets/skills/task-orchestrator",
        help="Directory holding train/val/holdout.jsonl (default: datasets/skills/task-orchestrator)",
    )
    ap.add_argument(
        "--skill-path",
        default=Path.home() / ".hermes/skills/productivity/task-orchestrator/SKILL.md",
        help="Canonical SKILL.md to guard against verbatim overlap (default: canonical skill path)",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    skill_path = Path(args.skill_path).expanduser()

    # Guard: refuse to build a self-referential corpus.
    skill_text = skill_path.read_text()
    for split_name, examples in (
        ("train", TRAIN_EXAMPLES),
        ("val", VAL_EXAMPLES),
        ("holdout", HOLDOUT_EXAMPLES),
    ):
        assert_independent(skill_text, examples, split_name)

    # Guard: split sizes must match the pinned targets.
    for split_name, examples, target in (
        ("train", TRAIN_EXAMPLES, TRAIN_TARGET),
        ("val", VAL_EXAMPLES, VAL_TARGET),
        ("holdout", HOLDOUT_EXAMPLES, HOLDOUT_TARGET),
    ):
        if len(examples) != target:
            print(f"❌ {split_name} has {len(examples)} examples, expected {target}")
            sys.exit(1)

    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_split(dataset_dir / "train.jsonl", TRAIN_EXAMPLES)
    write_split(dataset_dir / "val.jsonl", VAL_EXAMPLES)
    write_split(dataset_dir / "holdout.jsonl", HOLDOUT_EXAMPLES)

    # Report holdout category balance (acceptance: every required cat >= 2).
    counts = {}
    for ex in HOLDOUT_EXAMPLES:
        counts[ex["category"]] = counts.get(ex["category"], 0) + 1
    missing = {c for c in REQUIRED_HOLDOUT_CATEGORIES if counts.get(c, 0) < 2}
    print("  holdout category counts:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if missing:
        print(f"❌ holdout categories under 2 examples: {sorted(missing)}")
        sys.exit(1)
    print("✅ Zero-self-reference guard passed; dataset written.")


if __name__ == "__main__":
    main()
