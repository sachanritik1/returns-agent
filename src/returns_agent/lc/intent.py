"""Challenge 03: LCEL, prompt templates, structured output, retries and fallbacks.

Replace "handoff detection by regex" (see the README's trade-offs) with an LLM classifier,
and keep the regex as the safety net. Read challenges/03_lcel_structured_output/README.md first.
Tests: uv run pytest challenges/03_lcel_structured_output -v
"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field


class HandoffIntent(BaseModel):
    """Does the customer want to talk to a person? (Provided: this is the contract.)"""

    wants_human: bool = Field(description="True only if the customer asks to talk to a person now")
    confidence: float = Field(ge=0, le=1, description="How sure you are, from 0 to 1")
    reason: str = Field(description="One short sentence explaining the decision")


def build_intent_prompt() -> ChatPromptTemplate:
    """A chat prompt with one input variable, `message`.

    A system message explaining the task, with few-shot examples (include a negation like
    "I don't want a human, just refund me"), then the customer's message as the human message.
    """
    raise NotImplementedError("Challenge 03")


def build_intent_classifier(model: BaseChatModel) -> Runnable[dict[str, Any], HandoffIntent]:
    """prompt | model-with-structured-output. Input {"message": str}, output a HandoffIntent."""
    raise NotImplementedError("Challenge 03")


def regex_intent(inputs: dict[str, Any]) -> HandoffIntent:
    """The fallback: handoff.detection.wants_human on inputs["message"], as a HandoffIntent.

    When the regex matches, be confident enough to pass the detector's threshold.
    """
    raise NotImplementedError("Challenge 03")


def build_handoff_detector(model: BaseChatModel, threshold: float = 0.7) -> Runnable[dict[str, Any], bool]:
    """{"message": str} -> True if we should hand off to a person.

    - Retry the classifier once if the model call fails.
    - If it still fails, fall back to regex_intent.
    - True only when wants_human AND confidence >= threshold.
    Build it by composing runnables (|, .with_retry, .with_fallbacks, RunnableLambda), not with
    try/except: that way .batch, .stream and tracing keep working.
    """
    raise NotImplementedError("Challenge 03")
