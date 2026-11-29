"""Write question-answer pairs from one parsed paper with Gemini, for fine-tuning the SLM."""

import asyncio
import re
import unicodedata

from google.adk.agents import LlmAgent
from google.adk.runners import Runner

from steel_slag_slm.agents.runner import (
    StructuredAnswer,
    build_structured_agent,
    run_structured_with_usage,
)
from steel_slag_slm.config import PaperQaSettings
from steel_slag_slm.exceptions import AgentOutputError
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.schemas import PaperQuestionSet, TokenUsage

AGENT_NAME = "paper_qa_writer"
# A malformed or cut-off answer is asked once more before the paper is left for a rerun
MAX_ATTEMPTS = 2
# Control characters copied from a PDF would make Gemini's JSON answer invalid
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Markdown marks and table pipes Gemini may drop or keep when it copies a passage
_MARKUP = re.compile(r"[|*_#`]")
_DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "‐": "-"})


def build_paper_qa_agent(settings: PaperQaSettings, prompt: PromptTemplate) -> LlmAgent:
    """Create the question-writing agent from its settings and prompt."""
    return build_structured_agent(AGENT_NAME, settings, prompt.instruction, PaperQuestionSet)


async def write_paper_qa(
    runner: Runner,
    prompt: PromptTemplate,
    fields: dict[str, str],
    timeout_s: float,
) -> StructuredAnswer[PaperQuestionSet]:
    """Ask Gemini for one paper's question-answer pairs; fields fill the prompt's variables.

    A malformed answer, or none within timeout_s, is asked again once.

    Raises:
        AgentOutputError: If no attempt gives a valid answer; usage counts every attempt.
        TimeoutError: If the last attempt took longer than timeout_s.
    """
    message = prompt.render_input(
        **{name: _CONTROL_CHARACTERS.sub("", value) for name, value in fields.items()}
    )
    usage = TokenUsage()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            answer = await asyncio.wait_for(
                run_structured_with_usage(runner, message, PaperQuestionSet), timeout_s
            )
        except AgentOutputError as error:
            usage += error.usage or TokenUsage()
            if attempt == MAX_ATTEMPTS:
                raise AgentOutputError(str(error), error.answer, error.cut_off, usage) from error
            continue
        except TimeoutError:
            if attempt == MAX_ATTEMPTS:
                raise
            continue
        return StructuredAnswer(answer.result, usage + answer.usage)
    raise AssertionError("unreachable")  # the loop always returns or raises


def normalize_passage(text: str) -> str:
    """Reduce text to what a copied passage must match: no markup, case or spacing changes."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES)  # "CO₂" and "CO2" match
    return " ".join(_MARKUP.sub(" ", text).lower().split())


def evidence_found(evidence: list[str], normalized_source: str) -> list[bool]:
    """Say, for each evidence passage, whether the paper's (normalized) text contains it."""
    return [
        bool(passage.strip()) and normalize_passage(passage) in normalized_source
        for passage in evidence
    ]
