"""Write question-answer pairs from one parsed paper with Gemini, for fine-tuning the SLM,
and rewrite paper-specific pairs as general knowledge."""

import re
import unicodedata
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from pydantic import BaseModel

from steel_slag_slm.agents.runner import (
    StructuredAnswer,
    build_structured_agent,
    run_structured_with_retry,
)
from steel_slag_slm.config import PaperQaGeneralSettings, PaperQaSettings
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.schemas import GeneralizedPairSet, PaperQuestionSet

AGENT_NAME = "paper_qa_writer"
GENERALIZER_NAME = "paper_qa_generalizer"
# Markdown marks and table pipes Gemini may drop or keep when it copies a passage
_MARKUP = re.compile(r"[|*_#`]")
_DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "‐": "-"})


def build_paper_qa_agent(
    settings: PaperQaSettings,
    prompt: PromptTemplate,
    schema: type[BaseModel] = PaperQuestionSet,
) -> LlmAgent:
    """Create the question-writing agent; schema is the shape its prompt asks for."""
    return build_structured_agent(AGENT_NAME, settings, prompt.instruction, schema)


async def write_paper_qa(
    runner: Runner,
    prompt: PromptTemplate,
    fields: dict[str, str],
    timeout_s: float,
    schema: type[BaseModel] = PaperQuestionSet,
) -> StructuredAnswer[Any]:
    """Ask Gemini for one paper's question-answer pairs; fields fill the prompt's variables.

    Raises:
        AgentOutputError: If no attempt gives a valid answer; usage counts every attempt.
        TimeoutError: If the last attempt took longer than timeout_s.
    """
    message = prompt.render_input(**fields)
    return await run_structured_with_retry(runner, message, schema, timeout_s)


def build_qa_generalizer_agent(
    settings: PaperQaGeneralSettings, prompt: PromptTemplate
) -> LlmAgent:
    """Create the agent that rewrites paper-specific pairs as general knowledge."""
    return build_structured_agent(
        GENERALIZER_NAME, settings, prompt.instruction, GeneralizedPairSet
    )


async def generalize_paper_qa(
    runner: Runner, prompt: PromptTemplate, fields: dict[str, str], timeout_s: float
) -> StructuredAnswer[GeneralizedPairSet]:
    """Ask Gemini to rewrite one paper's pairs; fields fill the prompt's variables.

    Raises:
        AgentOutputError: If no attempt gives a valid answer; usage counts every attempt.
        TimeoutError: If the last attempt took longer than timeout_s.
    """
    message = prompt.render_input(**fields)
    return await run_structured_with_retry(runner, message, GeneralizedPairSet, timeout_s)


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
