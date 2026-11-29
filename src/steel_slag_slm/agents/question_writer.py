"""Write one search question that a passage answers, with Gemini, to train the reranker."""

import asyncio
from dataclasses import dataclass

from google.adk.agents import LlmAgent
from google.adk.runners import Runner

from steel_slag_slm.agents.runner import build_structured_agent, run_structured_with_usage
from steel_slag_slm.config import AgentSettings
from steel_slag_slm.exceptions import AgentOutputError
from steel_slag_slm.llm.prompts import PromptTemplate, without_control_characters
from steel_slag_slm.schemas import ChunkKind, SearchQuestion, TokenUsage

AGENT_NAME = "question_writer"
MISSING_FIELD = "(none)"


@dataclass(frozen=True, slots=True)
class PassageToAsk:
    """A passage in the paper's own words, with what Gemini needs to name its study."""

    paper_title: str
    section: str
    kind: ChunkKind
    passage: str


@dataclass(frozen=True, slots=True)
class WrittenQuestion:
    """Gemini's question for a passage, or None and why, plus the tokens the call used."""

    question: SearchQuestion | None
    usage: TokenUsage
    problem: str | None = None


def build_question_writer_agent(settings: AgentSettings, prompt: PromptTemplate) -> LlmAgent:
    """Create the question-writing agent from its settings and prompt."""
    return build_structured_agent(AGENT_NAME, settings, prompt.instruction, SearchQuestion)


async def write_question(
    runner: Runner, prompt: PromptTemplate, passage: PassageToAsk, timeout_s: float
) -> WrittenQuestion:
    """Ask Gemini for one question the passage answers.

    A malformed or late answer gives no question rather than an error: passages are
    plentiful, so one is skipped instead of asked again. Errors reaching Gemini itself
    (login, quota, outage) are raised.
    """
    try:
        answer = await asyncio.wait_for(
            run_structured_with_usage(runner, _render(prompt, passage), SearchQuestion),
            timeout_s,
        )
    except AgentOutputError as error:
        return WrittenQuestion(None, error.usage or TokenUsage(), str(error))
    except TimeoutError:
        return WrittenQuestion(None, TokenUsage(), f"no answer within {timeout_s:g} s")
    return WrittenQuestion(answer.result, answer.usage)


def _render(prompt: PromptTemplate, passage: PassageToAsk) -> str:
    fields = {
        "paper_title": passage.paper_title or MISSING_FIELD,
        "section": passage.section or MISSING_FIELD,
        "kind": passage.kind,
        "passage": passage.passage,
    }
    return prompt.render_input(
        **{name: without_control_characters(value) for name, value in fields.items()}
    )
