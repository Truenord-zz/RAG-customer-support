import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

CLAUDE_MODEL = "claude-haiku-5-5"
LARGER_CLAUDE_MODEL = "claude-sonnet-5-6"
GPT_MODEL = "gpt-4o-2024-08-06"
NEWER_GPT_MODEL = "gpt-6.2-sol"
CACHE_FOLDER = Path("cache/llm")
MAX_OUTPUT_TOKENS = 8192

# USD per million tokens (input, output), checked 25 December 2026.
PRICES = {
    CLAUDE_MODEL: (0.10, 0.50),
    LARGER_CLAUDE_MODEL: (2.00, 10.00),
    GPT_MODEL: (2.50, 10.00),
    NEWER_GPT_MODEL: (2.00, 10.00),
}


class LLMError(Exception):
    """The model refused, ran out of tokens or returned something that does not fit the format."""


@dataclass
class LLMResult:
    output: BaseModel
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    from_cache: bool = False

    @property
    def cost_in_usd(self):
        input_price, output_price = PRICES[self.model]
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1_000_000


class CachedLLM:
    """Asks one model for JSON in a fixed format and saves every answer, so reruns are free."""

    def __init__(self, model, cache_folder=CACHE_FOLDER):
        load_dotenv()
        self.model = model
        self.cache_folder = Path(cache_folder)
        if model in (GPT_MODEL, NEWER_GPT_MODEL):
            from openai import OpenAI

            self.client = OpenAI(max_retries=8)
            self._call = self._call_gpt
        else:
            from anthropic import Anthropic

            self.client = Anthropic(max_retries=8)
            self._call = self._call_claude

    def ask(self, instructions, prompt, output_type):
        request = [self.model, instructions, prompt, output_type.model_json_schema()]
        request_hash = hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()
        cache_path = self.cache_folder / f"{request_hash}.json"

        if cache_path.exists():
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            output = output_type.model_validate(saved.pop("output"))
            return LLMResult(output=output, model=self.model, from_cache=True, **saved)

        start_time = time.perf_counter()
        try:
            output, input_tokens, output_tokens = self._call(instructions, prompt, output_type)
        except ValidationError as error:
            raise LLMError(f"{self.model} returned an invalid format") from error
        seconds = time.perf_counter() - start_time

        saved = {
            "output": output.model_dump(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "seconds": seconds,
        }
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        return LLMResult(output, self.model, input_tokens, output_tokens, seconds)

    def _call_claude(self, instructions, prompt, output_type):
        # These models take no temperature. The cache is what makes a run repeatable.
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=instructions,
            messages=[{"role": "user", "content": prompt}],
            output_format=output_type,
        )
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise LLMError(f"{self.model} stopped with {response.stop_reason}")
        return response.parsed_output, response.usage.input_tokens, response.usage.output_tokens

    def _call_gpt(self, instructions, prompt, output_type):
        if self.model == GPT_MODEL:
            settings = {"temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS}
        else:  # models that reason first use another name for the limit and choose their own temperature
            settings = {"max_completion_tokens": MAX_OUTPUT_TOKENS}
        response = self.client.chat.completions.parse(
            model=self.model,
            **settings,
            messages=[{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
            response_format=output_type,
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or choice.message.parsed is None:
            raise LLMError(f"{self.model} stopped with {choice.finish_reason}")
        return choice.message.parsed, response.usage.prompt_tokens, response.usage.completion_tokens
