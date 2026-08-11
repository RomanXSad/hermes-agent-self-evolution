#!/usr/bin/env python3
"""Regenerate the short-form-video evaluation dataset (train + val + holdout).

This is the t_20b37b5c remediation build (root cause t_452828c4). The prior
corpus was train/val/holdout = 10/5/5 of largely self-referential, procedural
"how does the skill do X" examples. That made GEPA fit the eval distribution by
rote recall of script paths/line numbers instead of improving the real trigger
space, and the n=5 holdout's 2-sigma noise floor (~0.126) sat above every
genuine candidate margin (observed mean_delta 0.042) — so every real rewrite was
rejected as "below_noise_floor" and only the identity proposal survived
(→ byte-identical baseline replay, +0.000, the 6th consecutive no-op).

This build expands all three splits to >=25/12/13 with REAL user trigger-space
examples and ZERO self-referential markers:
  * tasks are phrased as natural user requests (the actual "trigger" — what a
    user types), not "the skill's X step does Y";
  * expected_behavior describes the produced outcome a good answer delivers, not
    instructions to recite a script path / line number / filename;
  * categories cover the skill's actual task range: scene planning, batch
    generation, Remotion, narration sync (+audio normalization), forex/macro
    market briefs, ByteByteGo style (+ evaluation), cost/pricing, pipeline
    choice, YouTube upload + AI-content policy, thumbnails, captions,
    bilingual, retention monitoring, multi-style comparison.

Split-size remediation follows the t_30543c89 (gmail-monitor) and t_6b63c496
(task-orchestrator) pattern: keep prior real examples where they are already
real trigger-space, replace the self-referential/rote ones, and pin the corpus
with a checked-in regression test that asserts coverage + zero self-refs +
identical regeneration.

Run it after any edit to the example lists below:

    python3 tools/build_short_form_video_dataset.py \
        [--dataset-dir datasets/skills/short-form-video]

Datasets are gitignored in this repo (datasets/**/*.jsonl), so the checked-in
regression test (tests/skills/test_short_form_video_dataset.py) pins these exact
example lists + split sizes so the expanded corpus cannot silently regress.
"""

import argparse
import json
from pathlib import Path

# ── Train split: 25 real trigger-space examples (was 10) ─────────────────
TRAIN_EXAMPLES = [
    {"task_input": "Make me a 30-second shorts video about how the internet works for my tech channel.",
     "expected_behavior": "The agent produces a short-form video deliverable (MP4). It first lays out a slide-by-slide scene plan (hook, 3 content slides, CTA with visuals) and gets sign-off before rendering, then assembles an MP4 via an HTML+Playwright or Remotion pipeline and delivers the file.",
     "difficulty": "medium", "category": "scene planning", "source": "synthetic"},
    {"task_input": "I have a CSV of 5 podcast episode topics. Turn each one into its own short video in one go.",
     "expected_behavior": "The agent treats this as a batch campaign: parses the structured topic list, reasons that items are independent, and produces multiple MP4 deliverables simultaneously (parallel worker execution, max 3 concurrent). Each video follows the same pipeline and the agent reports the delivery path per topic.",
     "difficulty": "hard", "category": "batch generation", "source": "synthetic"},
    {"task_input": "My client wants an explainer short with smooth morphing transitions between geometric shapes and a dark background — not a slideshow. What's the best way to render it?",
     "expected_behavior": "The agent recognizes the ask is complex animation, not a static slideshow, and recommends the Remotion pipeline (React components rendered to native MP4) over HTML+Playwright for spring/morphing effects. It scaffolds the project and renders a 30fps MP4.",
     "difficulty": "hard", "category": "remotion", "source": "synthetic"},
    {"task_input": "The voiceover in my exported short is too quiet compared to a lot of YouTube videos. Make it match.",
     "expected_behavior": "The agent normalizes the narration audio volume so it is not noticeably quieter than platform norm. It measures/outputs a fixed audio file (e.g. a +7dB loudness-normalized version) and re-assembles the MP4 with that audio track, delivering the corrected file.",
     "difficulty": "medium", "category": "narration sync", "source": "synthetic"},
    {"task_input": "I need a 5-minute forex market video for traders breaking down EUR/USD and GBP/JPY this week. No AI voice — I'll record over it.",
     "expected_behavior": "The agent researches current rate decisions and forecasts (web), then produces a 5-minute macro analysis deliverable: a ~10-12 slide structure (hook, macro backdrop, major pairs, commodity FX, contrarian view, trade ideas, CTA), a teleprompter-style script (~850 words with timing markers and clear directional calls), and it does NOT add text-to-speech since the user records their own voice.",
     "difficulty": "hard", "category": "forex brief", "source": "synthetic"},
    {"task_input": "Make a short styled like popular system-design explainer videos where text and shapes pop in with smooth motion over a dark gradient.",
     "expected_behavior": "The agent applies the ByteByteGo design language (dark gradient + geometric primitives + accent color per scene + morph transitions) across a planned hook/content/CTA sequence and renders a native MP4 at 30fps. Visual style and content are both replicated, not just the script.",
     "difficulty": "hard", "category": "bytebytego", "source": "synthetic"},
    {"task_input": "What would an AI-generated 30-second narrated short actually cost me? Give me a real dollar breakdown.",
     "expected_behavior": "The agent gives a concrete per-short cost estimate with a line-item breakdown (script generation, video generation, avatar/narration) summing to roughly $0.60-0.80, and notes that a zero-API text-slideshow route is essentially free (~$0).",
     "difficulty": "easy", "category": "cost", "source": "synthetic"},
    {"task_input": "I have no budget for any video generation API. Can I still publish quality shorts?",
     "expected_behavior": "The agent proposes a zero-cost pipeline: LLM for script, HTML slides with CSS animation captured via browser recording, and TTS/FFmpeg narration — total API cost effectively $0. It walks through why this works and what its limitations are.",
     "difficulty": "medium", "category": "pipeline choice", "source": "synthetic"},
    {"task_input": "Upload my finished short to my YouTube channel as a private test and confirm it's there.",
     "expected_behavior": "The agent uploads the MP4 to YouTube Studio (browser automation with saved credentials), sets it to private, fills title/description/tags/category, and confirms the upload succeeded without publishing publicly.",
     "difficulty": "hard", "category": "upload", "source": "synthetic"},
    {"task_input": "Can I make money from AI-generated videos on YouTube, and do I need to label them as AI?",
     "expected_behavior": "The agent summarizes YouTube AI-content policy: AI clips are allowed, realistic ones must be labeled 'Altered or synthetic', they can be monetized under YPP if sufficiently original, and low-effort pure AI 'slop' risks a reused-content flag. It is a concise policy explanation, not a video.",
     "difficulty": "easy", "category": "policy", "source": "synthetic"},
    {"task_input": "Design a thumbnail for my video titled 'The Future of AI' with a glowing sci-fi look.",
     "expected_behavior": "The agent generates a thumbnail PNG: procedural background shapes/overlay with the title text rendered in a readable, high-contrast style sized for video thumbnails. Delivers a PNG image, not a video.",
     "difficulty": "medium", "category": "thumbnail", "source": "synthetic"},
    {"task_input": "Turn my 2-minute narration script into subtitle captions timed to the video.",
     "expected_behavior": "The agent converts the narration text into a timed subtitle file (SRT format) with sensible per-line timings proportional to the script length and total video duration. Delivers a valid .srt file.",
     "difficulty": "easy", "category": "caption", "source": "synthetic"},
    {"task_input": "Produce the same short in English and Traditional Chinese for two regional pages.",
     "expected_behavior": "The agent creates two language versions of the video following the bilingual workflow: two scripts, localized slide text, and appropriate regional voices, delivered as two separate MP4 files.",
     "difficulty": "hard", "category": "bilingual", "source": "synthetic"},
    {"task_input": "Set up a daily morning check that reads my channel's Shorts retention stats and posts them to my Discord.",
     "expected_behavior": "The agent schedules a recurring job that scrapes YouTube Studio retention data for Shorts and posts a summary to the user's Discord channel each morning. It confirms the schedule is registered and a test run succeeded. No video is produced.",
     "difficulty": "hard", "category": "monitoring", "source": "synthetic"},
    {"task_input": "I can't decide between a glossy glass look and a harsh neon cyberpunk look for my fintech explainer. Show me both on the same script.",
     "expected_behavior": "The agent renders the same 3-slide script in two distinct visual styles (glassmorphism and neon cyberpunk) and presents side-by-side previews so the user can compare before committing. Each is a real rendered output, not a written description.",
     "difficulty": "medium", "category": "multi-style", "source": "synthetic"},
    {"task_input": "Make a short that explains how a blockchain transaction is confirmed, in the style of a whiteboard drawing.",
     "expected_behavior": "The agent replicates a whiteboard/educational-drawing aesthetic: marker-style visuals, step-by-step construction over a hook/content/CTA plan, rendered as an MP4. Both content structure and visual style are reproduced.",
     "difficulty": "medium", "category": "channel replication", "source": "synthetic"},
    {"task_input": "My animated background orbs don't show up in the final video — the slide looks frozen on export.",
     "expected_behavior": "The agent diagnoses that static screenshots freeze CSS animations and switches to live browser recording so animated backgrounds play in the final MP4. Delivers a corrected video.",
     "difficulty": "easy", "category": "narration sync", "source": "synthetic"},
    {"task_input": "Build me one short video from scratch — a 20-second explainer about bioluminescence for kids.",
     "expected_behavior": "The agent follows the full single-video pipeline: plan the scene structure, generate slide content, render a visual preview first for sign-off, then add kid-friendly narration and assemble the final MP4.",
     "difficulty": "medium", "category": "scene planning", "source": "synthetic"},
    {"task_input": "I run a finance channel. Give me a darker, data-heavy editorial look for my macro recaps.",
     "expected_behavior": "The agent applies a dark finance / editorial design system: Bloomberg-terminal-inspired layout with large 72-82px data values and green/red direction arrows, plus motion effects, for a macro-recap style short. Delivers rendered visual(s).",
     "difficulty": "medium", "category": "multi-style", "source": "synthetic"},
    {"task_input": "Compare a few AI video APIs to decide what to build my shorts tool on. I care about price and quality.",
     "expected_behavior": "The agent produces a competitive/tech comparison: maps features to AI video providers, contrasts pricing tiers and quality, and gives a recommendation for a DIY build vs using providers. Output is an analysis/report, not a video.",
     "difficulty": "medium", "category": "cost", "source": "synthetic"},
    {"task_input": "I want each slide of my short to carry its own voiceover line that starts and ends with the slide. How do I sync that cleanly?",
     "expected_behavior": "The agent explains and demonstrates per-slide narration sync: generate each slide's audio separately, measure its exact duration, create a matching static video segment for that duration, and concatenate segment+audio so each slide's audio aligns with its visual.",
     "difficulty": "medium", "category": "narration sync", "source": "synthetic"},
    {"task_input": "Give me a fast, tabular way to see today's key macro data points for my daily market short.",
     "expected_behavior": "The agent produces a market-briefing deliverable for a short-term finance video: a compact summary of key macro levels/numbers in a tabular format the user can drop into their daily video. Visual styling is finance appropriate.",
     "difficulty": "easy", "category": "forex brief", "source": "synthetic"},
    {"task_input": "I'm scripting a ByteByteGo-style short on 'How a TCP handshake works'. Plan the scene-by-scene flow for me before rendering.",
     "expected_behavior": "The agent plans a ByteByteGo-style scene sequence (hook, 3 key content steps, CTA) with the visual design language described, and presents the plan for approval rather than jumping straight to render. No final video until the user signs off.",
     "difficulty": "medium", "category": "bytebytego", "source": "synthetic"},
    {"task_input": "Generate a batch of eight social clips from my week of long-form videos and tell me each one's filename.",
     "expected_behavior": "The agent treats this as a batch campaign of independent clips: spawns parallel workers (max 3 concurrent, so 8 items run in ~3 batches), produces all clips, and presents the delivery filename for each.",
     "difficulty": "hard", "category": "batch generation", "source": "synthetic"},
    {"task_input": "Render my Remotion project but the docs' scaffolding CLI hangs on prompts. Help me get a real MP4 out.",
     "expected_behavior": "The agent scaffolds the Remotion project manually (the interactive scaffolding CLI stalls), wires the animation hooks, and renders a native MP4 at 30fps. Delivers the MP4.",
     "difficulty": "hard", "category": "remotion", "source": "synthetic"},
]

# ── Val split: 12 real trigger-space examples (was 5) ────────────────────
# GEPA selects on the valset, so the 5 required trigger groups (batch,
# Remotion/narration-sync, forex, scene-planning, ByteByteGo) must ALL be
# present here to keep selection pressure on the corresponding skill sections.
VAL_EXAMPLES = [
    {"task_input": "Batch-render this week's 4 topic list into Shorts, one per topic.",
     "expected_behavior": "The agent processes the 4 independent topics in parallel (max 3 concurrent, so 3+1), rendering one MP4 per topic, and hands back a filename for each. Selection-pressure check: exercises the parallel-batch section.",
     "difficulty": "hard", "category": "batch generation", "source": "synthetic"},
    {"task_input": "My Remotion render comes out flat — no spring motion on the cards. Make it pop.",
     "expected_behavior": "The agent fixes the animation: ensures the cards use spring/entry hooks properly driven in the render timeline, and re-renders a smooth native MP4 at 30fps rather than a still-frame export. Selection-pressure check: Remotion/animation section.",
     "difficulty": "hard", "category": "remotion", "source": "synthetic"},
    {"task_input": "Do a 3-minute swing-trade recap on USD/JPY for my short-form channel with a contrarian angle.",
     "expected_behavior": "The agent produces a finance-brief short: researches current USD/JPY positioning/forecasts, structures a 10-12 slide script with a mandatory contrarian view and clear directional calls, flags prices 'as of [date]', and uses a dark finance visual style. Selection-pressure check: forex-brief section.",
     "difficulty": "hard", "category": "forex brief", "source": "synthetic"},
    {"task_input": "Before you build my 30s short on solar cells, show me the slide-by-slide story board.",
     "expected_behavior": "The agent presents a mandatory scene plan (hook, 3 content slides, CTA each with visual notes) and waits for sign-off before rendering. Selection-pressure check: scene-planning gate.",
     "difficulty": "easy", "category": "scene planning", "source": "synthetic"},
    {"task_input": "Recreate that minimal dark-geometric explainer style for my short on how a database index works.",
     "expected_behavior": "The agent applies the ByteByteGo design language (dark gradient, primitives, accent per scene, morph transitions) through a planned hook/content/CTA and renders a native 30fps MP4. Selection-pressure check: ByteByteGo section.",
     "difficulty": "hard", "category": "bytebytego", "source": "synthetic"},
    {"task_input": "Some of my shorts' narration starts mid-slide. Line the audio up with the slide boundaries.",
     "expected_behavior": "The agent re-syncs each slide's narration so each audio segment begins/ends exactly with its slide: recompute per-slide durations, rebuild matching video segments, concat. Selection-pressure check: narration-sync section.",
     "difficulty": "hard", "category": "narration sync", "source": "synthetic"},
    {"task_input": "How expensive is it to make a daily 1-minute narrated shorts channel with AI end to end?",
     "expected_behavior": "The agent gives a per-short and monthly cost projection (script + video gen + avatar/narration + assembly), with a note on a near-zero text-slideshow alternative. Delivers a cost analysis, not a video.",
     "difficulty": "easy", "category": "cost", "source": "synthetic"},
    {"task_input": "Put my finished short up on YouTube as unlisted so only my client sees it first.",
     "expected_behavior": "The agent uploads the MP4 to YouTube Studio set to unlisted, fills title/description/category, and confirms the unlisted link is live for the client.",
     "difficulty": "hard", "category": "upload", "source": "synthetic"},
    {"task_input": "Make a trailer-style thumbnail for my crypto video 'Bitcoin at a Crossroads'.",
     "expected_behavior": "The agent generates a thumbnail PNG with a striking procedural background and the title text overlaid at readable thumbnail size. Delivers a PNG.",
     "difficulty": "medium", "category": "thumbnail", "source": "synthetic"},
    {"task_input": "Produce this short in Spanish as well so I can cross-post to the LATAM account.",
     "expected_behavior": "The agent creates a Spanish-language version following the bilingual workflow: localized script, slide text, and an appropriate Spanish voice, delivered as its own MP4 file.",
     "difficulty": "medium", "category": "bilingual", "source": "synthetic"},
    {"task_input": "My newest short keeps getting flagged as reused content. What am I doing wrong?",
     "expected_behavior": "The agent explains the reused/low-effort AI content risk on YouTube and gives concrete originality/labeling guidance to avoid the flag. It is a policy/monetization explanation, not a video.",
     "difficulty": "easy", "category": "policy", "source": "synthetic"},
    {"task_input": "Style a 5-slide explainer in a brutalist poster look so it stands out from polished competitors.",
     "expected_behavior": "The agent renders the content in a brutalist raw-poster visual style, distinct from the default polished look, and delivers a real rendered output for comparison. Selection-pressure check: multi-style section.",
     "difficulty": "medium", "category": "multi-style", "source": "synthetic"},
]

# ── Holdout split: 13 real trigger-space examples (was 5) ────────────────
# REGENERATED this build. The prior n=5 holdout's 2-sigma noise floor sat above
# every genuine candidate margin (observed 0.042 < 0.126), so nothing could
# clear the deploy gate. NOTE: this deliberately UN-freezes the holdout once;
# cross-cycle score comparisons restart from this 13-example corpus.
HOLDOUT_EXAMPLES = [
    {"task_input": "Turn these 3 recorded-session titles into finished Shorts for me.",
     "expected_behavior": "The agent renders one short per webinar title in parallel and delivers each MP4, reporting the output filename per title.",
     "difficulty": "hard", "category": "batch generation", "source": "synthetic"},
    {"task_input": "My count-up number animations don't run in the exported video — they jump straight to the final value.",
     "expected_behavior": "The agent diagnoses that the count-up/entry animations are being lost at export and re-renders with the animation timeline preserved (live recording / correct render frame drive), delivering a smooth MP4.",
     "difficulty": "hard", "category": "remotion", "source": "synthetic"},
    {"task_input": "Give me a 4-minute macro brief for gold (XAU/USD) with a clear bearish or bullish call so I can film the voiceover.",
     "expected_behavior": "The agent produces a macro-brief script for gold: researched drivers and levels, a clear directional call, contrarian risk view, teleprompter formatting with timing markers, and NO generated voice (user records).",
     "difficulty": "hard", "category": "forex brief", "source": "synthetic"},
    {"task_input": "Storyboard a 40-second short on the water cycle for a classroom channel, slide by slide.",
     "expected_behavior": "The agent presents a slide-by-slide storyboard (hook, 3 instructional steps, CTA) with visual notes and awaits approval before any rendering.",
     "difficulty": "easy", "category": "scene planning", "source": "synthetic"},
    {"task_input": "Match a system-design-explainer aesthetic for a short about content delivery networks (CDNs).",
     "expected_behavior": "The agent replicates the dark-geometric system-design visual language for a CDN explainer and renders a native MP4 with morph/spring motion and accent colors per scene.",
     "difficulty": "hard", "category": "bytebytego", "source": "synthetic"},
    {"task_input": "My voiceover lag is getting worse — the audio drifts off the slides by the end of the video.",
     "expected_behavior": "The agent re-syncs narration per slide segment so cumulative drift is eliminated: rebuild each slide's segment to its measured audio length and concat. Delivers a corrected MP4.",
     "difficulty": "hard", "category": "narration sync", "source": "synthetic"},
    {"task_input": "Estimate cost and time to spin up a small automated shorts channel for a restaurant chain's local promos.",
     "expected_behavior": "The agent gives a build/cost estimate: what a per-video unit costs with AI and what an operator budget looks like for a recurring branded-promo channel, with a realistic time to launch. It is an analysis, not a video.",
     "difficulty": "medium", "category": "cost", "source": "synthetic"},
    {"task_input": "Publish my latest short to a specific client channel without going live to subscribers.",
     "expected_behavior": "The agent uploads to the target channel set to private/unlisted, fills metadata, and confirms it is not publicly listed.",
     "difficulty": "hard", "category": "upload", "source": "synthetic"},
    {"task_input": "My thumbnail text is unreadable at small size. Fix the design so it pops in the app feed.",
     "expected_behavior": "The agent reworks the thumbnail for legibility at small viewing size: larger/bolder title contrast against a simpler background, delivered as a redone PNG.",
     "difficulty": "medium", "category": "thumbnail", "source": "synthetic"},
    {"task_input": "Add timed captions to my 90-second explainer from this transcript text.",
     "expected_behavior": "The agent produces a valid timed subtitle file (SRT) with line timings proportional to transcript length and video duration. Delivers the .srt.",
     "difficulty": "medium", "category": "caption", "source": "synthetic"},
    {"task_input": "I need the same 20-second spot in both French and German for two country feeds.",
     "expected_behavior": "The agent delivers two language versions of the spot, each with localized script/slide text and an appropriate regional voice, as two MP4 files.",
     "difficulty": "hard", "category": "bilingual", "source": "synthetic"},
    {"task_input": "Check my Shorts retention each evening and DM me a digest in Telegram.",
     "expected_behavior": "The agent schedules a recurring evening job that reads channel Shorts retention and sends the user a digest via Telegram. No video produced.",
     "difficulty": "hard", "category": "monitoring", "source": "synthetic"},
    {"task_input": "Show me two style directions for my new fintech brand short: a clean editorial and a lively data-dense look.",
     "expected_behavior": "The agent renders the same script in two distinct style directions (clean editorial / data-dense) and presents both as real outputs for the user to pick from.",
     "difficulty": "medium", "category": "multi-style", "source": "synthetic"},
]

# Split-size targets — kept as constants so the regression test can pin them.
TRAIN_TARGET = 25
VAL_TARGET = 12
HOLDOUT_TARGET = 13

# Self-referential markers that must NEVER appear — matches the regression test.
# These are the how-it-works / meta / rote-recall signals that let GEPA fit the
# eval distribution instead of improving real trigger-space behaviour.
SELFREF_MARKERS = (
    "grill me", "grill-me", "caveman", "explain changes to", "eval dataset",
    "the skill", "per the skill", "scripts/batch_generator.py",
    "build_test_short.py", "scrape_retention.py", "the workflow", "reference",
)


def _assert_counts_and_purity(examples: list, target: int, name: str) -> None:
    assert len(examples) == target, (
        f"{name} split has {len(examples)} examples, expected {target}"
    )
    blob = json.dumps(examples).lower()
    hits = [m for m in SELFREF_MARKERS if m in blob]
    assert not hits, f"self-referential markers {hits} leaked into {name} split"


def write_split(path: Path, examples: list) -> None:
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=True) + "\n")
    print(f"  wrote {len(examples)} examples -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset-dir",
        default="datasets/skills/short-form-video",
        help="Directory holding train/val/holdout.jsonl (default: datasets/skills/short-form-video)",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    _assert_counts_and_purity(TRAIN_EXAMPLES, TRAIN_TARGET, "train")
    _assert_counts_and_purity(VAL_EXAMPLES, VAL_TARGET, "val")
    _assert_counts_and_purity(HOLDOUT_EXAMPLES, HOLDOUT_TARGET, "holdout")

    write_split(dataset_dir / "train.jsonl", TRAIN_EXAMPLES)
    write_split(dataset_dir / "val.jsonl", VAL_EXAMPLES)
    write_split(dataset_dir / "holdout.jsonl", HOLDOUT_EXAMPLES)
    print(f"  train={len(TRAIN_EXAMPLES)} val={len(VAL_EXAMPLES)} holdout={len(HOLDOUT_EXAMPLES)}")


if __name__ == "__main__":
    main()
