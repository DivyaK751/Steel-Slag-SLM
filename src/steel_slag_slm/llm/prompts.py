"""Load versioned prompt templates from prompts/<name>.yaml."""

import re
import string
from dataclasses import dataclass
from pathlib import Path

import yaml

from steel_slag_slm.config import PROJECT_ROOT

PROMPTS_DIR = PROJECT_ROOT / "prompts"
# Control characters copied from a PDF would make a model's JSON answer invalid
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A fixed instruction plus a per-item input template with named variables."""

    name: str
    version: int
    description: str
    instruction: str
    input_template: str
    variables: tuple[str, ...]
    # How the answer is laid out, for prompts that support more than one (e.g. "rows")
    output_format: str = "default"

    def render_input(self, **values: object) -> str:
        """Fill the input template; every declared variable must be given, and no others.

        Raises:
            ValueError: If values are missing or not declared by the prompt.
        """
        missing = set(self.variables) - values.keys()
        extra = values.keys() - set(self.variables)
        if missing or extra:
            raise ValueError(
                f"Prompt {self.name}: missing {sorted(missing)}, unexpected {sorted(extra)}"
            )
        return self.input_template.format(**values)


def _placeholders(template: str) -> set[str]:
    return {field for _, field, _, _ in string.Formatter().parse(template) if field}


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> PromptTemplate:
    """Read prompts/<name>.yaml and check its placeholders match its declared variables.

    Raises:
        ValueError: If the template uses a variable it doesn't declare, or the reverse.
    """
    raw = yaml.safe_load((prompts_dir / f"{name}.yaml").read_text())
    prompt = PromptTemplate(
        name=raw["name"],
        version=int(raw["version"]),
        description=raw["description"],
        instruction=raw["instruction"],
        input_template=raw["input_template"],
        variables=tuple(raw["variables"]),
        output_format=raw.get("output_format", "default"),
    )
    if _placeholders(prompt.input_template) != set(prompt.variables):
        raise ValueError(
            f"Prompt {name}: template placeholders {sorted(_placeholders(prompt.input_template))} "
            f"don't match declared variables {sorted(prompt.variables)}"
        )
    return prompt


def without_control_characters(text: str) -> str:
    """Return text without the control characters (tabs and newlines stay) a PDF can carry."""
    return _CONTROL_CHARACTERS.sub("", text)
