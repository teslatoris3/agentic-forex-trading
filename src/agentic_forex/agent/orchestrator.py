"""Anthropic tool_use loop: the model picks tools, we execute them against
the ToolBox, feed results back, and iterate until it gives a final thesis.
"""
from __future__ import annotations

import json

from agentic_forex.agent.prompts import FINAL_ANSWER_INSTRUCTION, SYSTEM_PROMPT
from agentic_forex.config import settings
from agentic_forex.tools.registry import TOOL_SCHEMAS, ToolBox


class LlmOrchestrator:
    def __init__(self, toolbox: ToolBox, model: str | None = None, max_turns: int = 8):
        import anthropic  # lazy import: only required on the live-LLM path

        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.toolbox = toolbox
        self.model = model or settings.anthropic_model
        self.max_turns = max_turns

    def analyze(self, pair: str) -> str:
        messages: list[dict] = [
            {"role": "user", "content": f"Analyze {pair} and give me a trade thesis."}
        ]

        for _ in range(self.max_turns):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                return _extract_text(response.content)

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = self.toolbox.dispatch(block.name, **block.input)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result, default=str),
                        }
                    )
            messages.append({"role": "user", "content": tool_results})

        messages.append({"role": "user", "content": FINAL_ANSWER_INSTRUCTION.format(pair=pair)})
        response = self.client.messages.create(
            model=self.model, max_tokens=1024, system=SYSTEM_PROMPT, messages=messages
        )
        return _extract_text(response.content)


def _extract_text(content) -> str:
    return "\n".join(block.text for block in content if getattr(block, "type", None) == "text")
