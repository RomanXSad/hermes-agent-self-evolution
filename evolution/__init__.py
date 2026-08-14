"""Hermes Agent Self-Evolution — Evolutionary self-improvement for Hermes Agent."""

__version__ = "0.1.0"

# ── DeepSeek /v1 structured-output compatibility shim (verified 2026-08-15) ──
# litellm advertises `supports_response_schema=True` for deepseek models, so
# dspy's JSONAdapter sends `response_format={"type": "json_schema", ...}`.
# DeepSeek's /v1 endpoint rejects that ("This response_format type is
# unavailable now") — it only accepts `{"type": "json_object"}`. dspy >= 3.3.0
# propagates the provider error instead of falling back to JSON mode, which
# killed every evolution run after the Hermes 2026.8.3_1 upgrade replaced the
# site-packages with a fresh dspy 3.3.0 (pre-upgrade dspy fell back cleanly).
# Forcing the property to False routes the JSONAdapter into its json_object
# branch (`_json_adapter_call_common`), which DeepSeek /v1 accepts.
import dspy as _dspy

_orig_supports_response_schema = _dspy.LM.supports_response_schema.fget


def _supports_response_schema(self):
    model = getattr(self, "model", "")
    if isinstance(model, str) and "deepseek" in model:
        return False
    return _orig_supports_response_schema(self)


_dspy.LM.supports_response_schema = property(_supports_response_schema)
