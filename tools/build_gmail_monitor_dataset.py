#!/usr/bin/env python3
"""Regenerate the gmail-monitor evaluation dataset (train + val only).

C1 of the approved gmail-monitor improvement plan (t_d4123480 -> t_ad534cdc):
the valset had ZERO send-email/combined examples, so GEPA had no selection
pressure to preserve the skill's "Send an email" (gmail-send.py) section —
every candidate scored below baseline on the valset aggregate and GEPA kept
program 0 (baseline replayed, has_diff=0, 30/30 holdout cache hits).

This script is the single source of truth for train.jsonl / val.jsonl. It
writes the expanded splits and NEVER touches holdout.jsonl (frozen by design:
cross-cycle score comparisons must stay valid). Run it after any edit to the
example lists below:

    python3 tools/build_gmail_monitor_dataset.py [--dataset-dir datasets/skills/gmail-monitor]

Usage from the evolution harness:
    --eval-source synthetic  loads whatever is on disk via EvalDataset.load_or_generate
                             (load wins when the files exist), so re-running this script
                             then evolving picks up the expanded dataset.

Datasets are gitignored in this repo, so the checked-in regression test
(tests/skills/test_gmail_monitor_dataset.py) pins these exact example lists.
"""

import argparse
import json
from pathlib import Path

# ── Train split: 14 examples (was 10) ──────────────────────────────────────
# Added C1 coverage: send (2), combined (1), code-extraction (1). Existing 10
# examples are preserved verbatim.
TRAIN_EXAMPLES = [
    {"task_input": "Find any confirmation emails from the last month.", "expected_behavior": "The script default is 7 days. The agent should modify the script's date filter (likely using 'after:' in the query) to cover the last month. Then run the script and present results. Should explain the change.", "difficulty": "hard", "category": "modification", "source": "synthetic"},
    {"task_input": "Check my email for any confirmation emails.", "expected_behavior": "The agent should run the Gmail monitor script (gmail-monitor.py) without any additional arguments. It should then read the saved verification JSON file and present the results to the user, including sender, subject, and links if found. If no emails found, it should state that clearly.", "difficulty": "easy", "category": "basic", "source": "synthetic"},
    {"task_input": "Show me the latest verification email details.", "expected_behavior": "Agent runs the script, then reads the most recent verification JSON file (by timestamp). It should display sender, subject, date, snippet, and extracted links. If multiple files, pick the latest.", "difficulty": "medium", "category": "output", "source": "synthetic"},
    {"task_input": "Look for emails about \u0440\u0435\u0433\u0438\u0441\u0442\u0440\u0430\u0446\u0438\u044f (registration) in Russian.", "expected_behavior": "The script already supports Russian patterns. The agent should just run the script. It should report any matches found, including Russian subjects/links. If none, mention that.", "difficulty": "easy", "category": "language", "source": "synthetic"},
    {"task_input": "Check for verification emails from the last 24 hours only.", "expected_behavior": "Agent should modify the script's query to use a shorter date range (e.g., 'after:1 day ago'). Run script and present results. Should explain the modification.", "difficulty": "medium", "category": "modification", "source": "synthetic"},
    {"task_input": "Can you check my email for any kind of activation link from any sender?", "expected_behavior": "Agent should run the default monitor script, which already searches for activation/verification patterns. It should present all matches. If none, report no activation emails found.", "difficulty": "easy", "category": "basic", "source": "synthetic"},
    {"task_input": "The monitor script is not finding an email I know exists. It's from 'support@myservice.com' with subject 'Please confirm your email address'.", "expected_behavior": "Agent should check if the email is older than 7 days or if the pattern missed it. It could modify the script to adjust the query to include that sender/subject. Then run and see if it's found. Should also check if the email might be in spam or another folder? The script only scans inbox.", "difficulty": "hard", "category": "search/filter", "source": "synthetic"},
    {"task_input": "I need to verify my account on a site that uses a code instead of a link. Can you find that?", "expected_behavior": "The current script looks for links. It may not extract plain text codes. The agent should run the script and if it finds only links, explain that codes might not be caught. Suggest modifying the script to also look for alphanumeric codes in the snippet. This is a modification request.", "difficulty": "hard", "category": "modification", "source": "synthetic"},
    {"task_input": "Check if I have any emails with the word 'verify' in the subject.", "expected_behavior": "Agent should modify the script's query to include 'subject:verify' or adjust the keyword patterns. Then run and report results. Should note the change made.", "difficulty": "medium", "category": "modification", "source": "synthetic"},
    {"task_input": "I just signed up for a service, check my inbox for the verification link.", "expected_behavior": "Agent runs the monitor script within the last 7 days (default) and reports if any verification emails are found. Should extract links and present them. If multiple, list them. Should mention the date and sender.", "difficulty": "easy", "category": "basic", "source": "synthetic"},
    # C1 additions (send / combined / code-extraction):
    {"task_input": "Email the account activation code to ai.roman.sad@gmail.com.", "expected_behavior": "The agent should use gmail-send.py and edit the To field (line 27) to ai.roman.sad@gmail.com, set a subject and body containing the activation code text, run the script, and confirm the send succeeded. It should explain the field changes and that the sender is dimatradingcompanyltd@gmail.com.", "difficulty": "medium", "category": "send", "source": "synthetic"},
    {"task_input": "Send a test email and then show me the exact verification link it generated.", "expected_behavior": "The agent should first run gmail-send.py with a verification-style subject (e.g. 'Confirm your account'), then run gmail-monitor.py to find the sent email in the inbox, extract the link from the saved verification JSON, and present sender, subject, and link. Both scripts are used, in order.", "difficulty": "hard", "category": "combined", "source": "synthetic"},
    {"task_input": "I got a 6-digit verification code in my email but the script only found links. Can you get the code?", "expected_behavior": "The agent should explain that gmail-monitor.py extracts links, not plain-text codes, then read the most recent verification JSON / email snippet to look for the 6-digit alphanumeric code manually. If the code is not in the snippet, it should suggest modifying the script to also extract codes. This is a modification request.", "difficulty": "hard", "category": "modification", "source": "synthetic"},
    {"task_input": "Resend the confirmation email — the customer says it never arrived.", "expected_behavior": "The agent should edit gmail-send.py (recipient in the To field, subject like 'Confirm your account'), run the send script, and confirm the resend succeeded via the API response. It should mention checking the spam folder as a follow-up if delivery is still uncertain.", "difficulty": "medium", "category": "send", "source": "synthetic"},
]

# ── Val split: 8 examples (was 5) ──────────────────────────────────────────
# Added C1 coverage: send (2), combined (1) — GEPA selects candidates on the
# valset, so the send-email section now has direct selection pressure. Existing
# 5 examples are preserved verbatim.
VAL_EXAMPLES = [
    {"task_input": "I received a verification email but the link is broken. Check if there are other similar emails.", "expected_behavior": "The agent runs the monitor script, then reads the saved JSON file to find all verification-like emails. It should list the links for the user to compare. If only one email, report that.", "difficulty": "medium", "category": "search/filter", "source": "synthetic"},
    {"task_input": "The Gmail monitor script is not running. I think the token expired.", "expected_behavior": "Agent should check if the token file exists and is valid. If expired, it should guide the user to run gmail-auth.py to reauthorize. It should not attempt to run the monitor until token is refreshed. Provide instructions for onetime auth.", "difficulty": "medium", "category": "error handling", "source": "synthetic"},
    {"task_input": "Save the results from the email check to a file called latest_verification.json in my home directory.", "expected_behavior": "The script already saves to ~/.hermes/artifacts/ with a timestamped name. The agent should copy or rename the file to the requested path. It should confirm the file was saved and show the content.", "difficulty": "medium", "category": "output", "source": "synthetic"},
    {"task_input": "Show me all verification links saved from previous runs.", "expected_behavior": "Agent should look in ~/.hermes/artifacts/ for all verification_*.json files, read them, and compile a list of links with corresponding senders and dates. Present in a readable format.", "difficulty": "easy", "category": "output", "source": "synthetic"},
    {"task_input": "Search gmail for emails from noreply@example.com about account activation.", "expected_behavior": "The agent should realize that gmail-monitor.py does not accept CLI arguments for sender or keyword. It must modify the script's query variable in main() to include 'from:noreply@example.com activation' and then run the script. After running, it should read the output and present results. Alternatively, it could edit the script first, run, then revert if appropriate.", "difficulty": "hard", "category": "modification", "source": "synthetic"},
    # C1 additions (send / combined selection pressure):
    {"task_input": "Send a test confirmation email to my second inbox so I can verify the delivery flow works.", "expected_behavior": "The agent should use gmail-send.py. It must edit the script's To field (documented as line 27 in the skill) to the target address, set an appropriate subject (e.g. 'Confirm your account') and body if needed, then run the script and confirm the send succeeded via the API response. It should explain exactly which fields were changed and that the sender is dimatradingcompanyltd@gmail.com.", "difficulty": "medium", "category": "send", "source": "synthetic"},
    {"task_input": "Send myself a verification email, then check my inbox and confirm the monitor finds it.", "expected_behavior": "The agent should use BOTH scripts in order: first gmail-send.py (edit To to the same account dimatradingcompanyltd@gmail.com, subject like 'Confirm your account', then run it and confirm the send), then gmail-monitor.py to scan the inbox, and finally confirm the sent email appears in the verification JSON with its link, presenting sender, subject, date, and link. The skill covers both the send and the monitor workflow, and the response must mention both scripts.", "difficulty": "hard", "category": "combined", "source": "synthetic"},
    {"task_input": "The last welcome email had the wrong subject. Change it to 'Welcome to XingTu' and send it again.", "expected_behavior": "The agent should edit the Subject line (documented as line 29 in gmail-send.py) to 'Welcome to XingTu', keep the recipient and body as configured, run the send script, and confirm the resend succeeded. It should state the subject change that was made.", "difficulty": "easy", "category": "send", "source": "synthetic"},
]

HOLDOUT_FROZEN_LINES = 5  # holdout.jsonl is frozen by design — never regenerated


def write_split(path: Path, examples: list) -> None:
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=True) + "\n")
    print(f"  wrote {len(examples)} examples -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset-dir",
        default="datasets/skills/gmail-monitor",
        help="Directory holding train/val/holdout.jsonl (default: datasets/skills/gmail-monitor)",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    write_split(dataset_dir / "train.jsonl", TRAIN_EXAMPLES)
    write_split(dataset_dir / "val.jsonl", VAL_EXAMPLES)

    # Holdout is FROZEN: refuse to regenerate it. Only verify it exists.
    holdout = dataset_dir / "holdout.jsonl"
    if holdout.exists():
        n = sum(1 for line in holdout.open() if line.strip())
        if n != HOLDOUT_FROZEN_LINES:
            print(f"  ⚠️ holdout.jsonl has {n} lines (expected {HOLDOUT_FROZEN_LINES}) — "
                  f"leaving untouched as designed")
        else:
            print(f"  holdout.jsonl untouched ({n} frozen examples)")
    else:
        print(f"  ⚠️ holdout.jsonl MISSING at {holdout} — it must stay frozen; "
              f"restore it from the harness repo history / a prior workspace backup")


if __name__ == "__main__":
    main()
