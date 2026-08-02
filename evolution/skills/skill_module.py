"""Wraps a SKILL.md file as a DSPy module for optimization.

The key abstraction: a skill file becomes a parameterized DSPy module
where the skill text is the optimizable parameter. GEPA can then
mutate the skill text and evaluate the results.
"""

import re
from pathlib import Path
from typing import Optional

import dspy


def load_skill(skill_path: Path) -> dict:
    """Load a skill file and parse its frontmatter + body.

    Returns:
        {
            "path": Path,
            "raw": str (full file content),
            "frontmatter": str (YAML between --- markers),
            "body": str (markdown after frontmatter),
            "name": str,
            "description": str,
        }
    """
    raw = skill_path.read_text()

    # Parse YAML frontmatter
    frontmatter = ""
    body = raw
    if raw.strip().startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            frontmatter = parts[1].strip()
            body = parts[2].strip()

    # Extract name and description from frontmatter
    name = ""
    description = ""
    for line in frontmatter.split("\n"):
        if line.strip().startswith("name:"):
            name = line.split(":", 1)[1].strip().strip("'\"")
        elif line.strip().startswith("description:"):
            description = line.split(":", 1)[1].strip().strip("'\"")

    return {
        "path": skill_path,
        "raw": raw,
        "frontmatter": frontmatter,
        "body": body,
        "name": name,
        "description": description,
    }


def find_skill(skill_name: str, hermes_agent_path: Path) -> Optional[Path]:
    """Find a skill by name in the hermes-agent skills directory.

    Searches recursively for a SKILL.md in a directory matching the skill name.
    """
    skills_dir = hermes_agent_path / "skills"
    if not skills_dir.exists():
        return None

    # Direct match: skills/<category>/<skill_name>/SKILL.md
    for skill_md in skills_dir.rglob("SKILL.md"):
        if skill_md.parent.name == skill_name:
            return skill_md

    # Fuzzy match: check the name field in frontmatter
    for skill_md in skills_dir.rglob("SKILL.md"):
        try:
            content = skill_md.read_text()[:500]
            if f"name: {skill_name}" in content or f'name: "{skill_name}"' in content:
                return skill_md
        except Exception:
            continue

    return None


class SkillModule(dspy.Module):
    """A DSPy module that wraps a skill file for optimization.

    The skill text is injected into the predictor's *signature instructions*
    — making it a DSPy-optimizable parameter that GEPA/MIPROv2 can mutate
    during compilation. After evolution, the optimized instructions are
    extracted as the evolved skill body.

    Previously, skill_text was stored as a plain Python attribute, so
    GEPA never touched it — all evolved files were MD5-identical to
    their baselines. Fix: seed ``predictor.predict.signature.instructions``
    with the skill body, then read it back after compilation.
    """

    class TaskWithSkill(dspy.Signature):
        """{skill_text}"""
        task_input: str = dspy.InputField(desc="The task to complete")
        output: str = dspy.OutputField(desc="Your response following the skill instructions")

    def __init__(self, skill_text: str):
        super().__init__()
        self.predictor = dspy.ChainOfThought(self.TaskWithSkill)
        # Seed the predictor's signature instructions with the skill body.
        # This makes every word of the skill an optimizable DSPy parameter
        # that GEPA can mutate via its reflection/optimization loop.
        self.predictor.predict.signature.instructions = skill_text

    def forward(self, task_input: str) -> dspy.Prediction:
        # skill_text is baked into predictor instructions; no need to
        # pass it as an input field.
        result = self.predictor(task_input=task_input)
        prediction = dspy.Prediction(output=result.output)
        # Expose the current (possibly evolved) body to the metric so the
        # compactness penalty can measure growth vs baseline
        # (esc-20260803-041142-7c0d). GEPA's main eval path calls the metric
        # as metric(example, prediction), so the live body must ride on the
        # prediction itself — the trace is not available there.
        prediction.skill_text = self.skill_text
        return prediction

    @property
    def skill_text(self) -> str:
        """Return the current (possibly evolved) skill text.

        After GEPA compilation, the predictor's signature instructions
        contain the evolved skill body.
        """
        return self.predictor.predict.signature.instructions


def reassemble_skill(frontmatter: str, evolved_body: str) -> str:
    """Reassemble a skill file from frontmatter and evolved body.

    Preserves the original YAML frontmatter (name, description, metadata)
    and replaces only the body with the evolved version.
    """
    return f"---\n{frontmatter}\n---\n\n{evolved_body}\n"
