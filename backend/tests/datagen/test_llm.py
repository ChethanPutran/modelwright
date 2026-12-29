"""The LLM text kind and its clients (D25 phase 2) with fake models and transports, no network: rows and labels from
the prompt grid, the cost cap, the response cache, rejected answers, the network policy for base URLs, and the
OpenAI-compatible and Anthropic clients' requests and errors."""

from __future__ import annotations

import json
import re
import sys
import types
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import httpx
import pytest
from modelwright_datagen.llm import openai_compatible
from modelwright_datagen.llm.base import Budget, Completion, LLMError, Pricing
from modelwright_datagen.llm.endpoint import check_base_url
from modelwright_datagen.llm.openai_compatible import OpenAICompatibleClient
from modelwright_datagen.llm_text import LLMTextSettings, estimate, make_client, parse_rows

from backend.core.engines.data_generation import GENERATOR_KINDS, GenerationContext, default_document, generate, parse
from backend.core.engines.data_generation.records import GeneratorError

needs_anthropic = pytest.mark.skipif(find_spec("anthropic") is None, reason="needs the package anthropic")

COUNT = re.compile(r"Write (\d+) different")
LABEL = re.compile(r"whose label is '([\w-]+)'")


class FakeModel:
    """Answers each prompt with the asked number of rows naming the request; can refuse, fail or talk nonsense."""

    def __init__(self, answers: list[str | Exception] | None = None, tokens: tuple[int, int] = (100, 500)) -> None:
        self.calls: list[dict[str, Any]] = []
        self.answers = list(answers or [])
        self.tokens = tokens
        self.closed = False

    def complete(self, system: str, user: str, max_tokens: int, json_schema: dict[str, object] | None) -> Completion:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens, "schema": json_schema})
        if self.answers:
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return Completion(answer, *self.tokens)
        count = int(COUNT.search(user).group(1))  # type: ignore[union-attr]
        label = (LABEL.search(user) or re.search("()", "")).group(1)  # type: ignore[union-attr]
        rows = [{"text": f"{label} example {len(self.calls)}.{i} about something"} for i in range(count)]
        return Completion(json.dumps({"rows": rows}), *self.tokens, stop_reason="end_turn")

    def close(self) -> None:
        self.closed = True


def _parsed(**settings: Any) -> Any:
    document = default_document(GENERATOR_KINDS["text.llm"])
    document["settings"].update({"api_key": "secret://ANTHROPIC_KEY", "concurrency": 1, "requests_per_minute": 600})
    document["settings"].update(settings)
    document["verifiers"] = []
    return parse(document)


def _ctx(model: FakeModel, tmp_path: Path | None = None, **extra: Any) -> GenerationContext:
    return GenerationContext(seed=3, llm_client=lambda s: model, cache_dir=tmp_path, **extra)


def test_rows_take_their_label_from_the_prompt_grid_and_are_reproducible() -> None:
    model = FakeModel()
    ctx = _ctx(model)
    result = generate(_parsed(rows_per_request=5), 23, ctx)
    assert len(result.records) == 23 and len(model.calls) == 5 and model.closed
    labels = {record.fields["label"] for record in result.records}
    assert labels <= {"billing", "bug", "feature"} and len(labels) > 1
    for record in result.records:  # the model wrote each row for the label its request asked for
        assert record.fields["text"].startswith(record.fields["label"])
    assert result.generation["requests"] == 5 and result.generation["cost"] == pytest.approx(
        5 * (100 * 4 + 500 * 20) / 1e6
    )
    assert model.calls[0]["schema"]["properties"]["rows"]["items"]["required"] == ["text"]  # type: ignore[index]
    again = FakeModel()
    generate(_parsed(rows_per_request=5), 23, _ctx(again))
    assert [c["user"] for c in again.calls] == [c["user"] for c in model.calls]  # same seed, same prompts


def test_the_cost_cap_stops_before_overspending_and_keeps_the_rows() -> None:
    model = FakeModel(tokens=(1000, 1000))
    # Worst case per request: (~200 prompt + 1000 max tokens) tokens at $1/M in and out, about $0.0012; cap $0.003.
    parsed = _parsed(rows_per_request=4, max_tokens=1000, price_input=1.0, price_output=1.0, max_cost=0.003)
    result = generate(parsed, 40, _ctx(model))
    assert 0 < len(result.records) < 40
    assert result.generation["stopped"] == "cost_cap" and result.generation["cost"] <= 0.003
    tighter = generate(parsed, 40, _ctx(FakeModel(tokens=(1000, 1000)), max_cost=0.0013))  # the run's own cap is lower
    assert len(tighter.records) == 4 and tighter.generation["cost_cap"] == 0.0013


def test_answers_are_cached_so_the_same_run_does_not_pay_twice(tmp_path: Path) -> None:
    first = FakeModel()
    generate(_parsed(rows_per_request=10), 30, _ctx(first, tmp_path))
    again = FakeModel()
    result = generate(_parsed(rows_per_request=10), 30, _ctx(again, tmp_path))
    assert len(result.records) == 30 and again.calls == []
    assert result.generation["cached"] == 3 and result.generation["cost"] == 0
    other_seed = FakeModel()
    generate(
        _parsed(rows_per_request=10), 10, GenerationContext(seed=4, llm_client=lambda s: other_seed, cache_dir=tmp_path)
    )
    assert len(other_seed.calls) == 1


def test_unusable_answers_are_counted_and_skipped() -> None:
    good = json.dumps({"rows": [{"text": "fine one"}, {"text": ""}, {"nope": 1}, "x"]})
    model = FakeModel(["not json at all", Completion("", stop_reason="refusal"), good])  # type: ignore[list-item]
    model.answers[1] = "```json\n" + good + "\n```"
    result = generate(_parsed(rows_per_request=4), 2, _ctx(model))
    assert [r.fields["text"] for r in result.records] == ["fine one", "fine one"]
    assert result.generation["unparseable_answer"] == 1
    assert result.dropped == {"generator:bad_row": 6} and result.generated == 8


def test_a_failing_model_fails_at_once_but_a_later_failure_keeps_the_rows() -> None:
    with pytest.raises(LLMError, match="rejected the key"):
        generate(_parsed(), 10, _ctx(FakeModel([LLMError("The Claude API rejected the key", "settings.api_key")])))
    ok = json.dumps({"rows": [{"text": f"t{i}"} for i in range(10)]})
    model = FakeModel([ok, LLMError("timed out", "settings.model"), ok])
    result = generate(_parsed(rows_per_request=10), 30, _ctx(model))
    # The failed request is made up by another, within the run's allowance of attempts.
    assert len(result.records) == 30 and result.generation["failed_requests"] == 1 and len(model.calls) == 4


def test_instruction_rows_and_settings_checks() -> None:
    answer = json.dumps({"rows": [{"prompt": "How do I export?", "response": "Open Reports, then Export."}]})
    result = generate(_parsed(task="instruction", rows_per_request=1), 1, _ctx(FakeModel([answer])))
    assert result.records[0].fields == {"prompt": "How do I export?", "response": "Open Reports, then Export."}
    with pytest.raises(GeneratorError) as raw_key:
        _parsed(api_key="sk-ant-real-key")
    assert raw_key.value.field == "settings" and "secret://" in str(raw_key.value)
    with pytest.raises(GeneratorError, match="at least two labels"):
        _parsed(labels=["only"])
    with pytest.raises(GeneratorError) as no_key:
        make_client(LLMTextSettings(), GenerationContext(seed=0))
    assert no_key.value.field == "settings.api_key"


def test_the_estimate_gives_requests_and_the_worst_case_cost() -> None:
    s = LLMTextSettings(rows_per_request=10, max_tokens=1000, price_input=1.0, price_output=2.0, max_cost=3.0)
    found = estimate(s, 95)
    assert found["requests"] == 10 and found["max_output_tokens"] == 10_000 and found["cost_cap"] == 3.0
    assert found["max_cost"] == pytest.approx((found["input_tokens"] * 1.0 + 10_000 * 2.0) / 1e6, abs=1e-4)


def test_budget_holds_the_worst_case_and_charges_what_was_used() -> None:
    budget = Budget(Pricing(1.0, 1.0), limit=0.002)
    held = budget.reserve(500, 1000)
    assert held == pytest.approx(0.0015) and budget.reserve(500, 1000) is None
    assert budget.settle(held, Completion("x", 100, 100)) == pytest.approx(0.0002)  # type: ignore[arg-type]
    assert budget.reserve(500, 1000) is not None


def test_parse_rows_reads_plain_fenced_and_bare_json() -> None:
    assert parse_rows('{"rows": [{"text": "a"}]}') == [{"text": "a"}]
    assert parse_rows('Sure!\n```json\n{"rows": [1]}\n```') == [1]
    assert parse_rows('Here: {"rows": [2]} done') == [2]
    assert parse_rows("[3]") == [3]
    assert parse_rows("nothing") is None


def test_base_urls_are_public_https_or_listed_by_an_operator() -> None:
    public = lambda host: ["93.184.216.34"]
    private = lambda host: ["10.0.0.5"]
    assert check_base_url("https://api.example.com/v1/", [], public) == "https://api.example.com/v1"
    for url, resolve, message in [
        ("http://api.example.com/v1", public, "must use https"),
        ("https://models.internal/v1", private, "private network"),
        ("https://user:pw@api.example.com/v1", public, "not in the base URL"),
        ("ftp://api.example.com", public, "http"),
        ("http://169.254.169.254/latest", public, "must use https"),
    ]:
        with pytest.raises(LLMError, match=message) as caught:
            check_base_url(url, [], resolve)
        assert caught.value.field == "settings.base_url"
    assert (
        check_base_url("http://localhost:8001/v1", ["http://localhost:8001/v1"], private) == "http://localhost:8001/v1"
    )
    with pytest.raises(LLMError):  # a listed prefix does not cover a sibling path
        check_base_url("http://localhost:8001/v10", ["http://localhost:8001/v1"], private)


def test_the_openai_compatible_client_sends_json_mode_retries_and_names_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(openai_compatible.time, "sleep", lambda seconds: None)
    seen: list[dict[str, Any]] = []
    statuses = [429, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {"url": str(request.url), "auth": request.headers.get("authorization"), **json.loads(request.content)}
        )
        status = statuses.pop(0)
        if status != 200:
            return httpx.Response(status, headers={"retry-after": "1"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"rows": []}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 34},
            },
        )

    client = OpenAICompatibleClient(
        "https://api.example.com/v1", "m", "k", 0.7, True, 5.0, transport=httpx.MockTransport(handler)
    )
    answer = client.complete("sys", "user", 99, None)
    assert answer == Completion('{"rows": []}', 12, 34, "stop") and len(seen) == 2
    assert seen[1]["url"] == "https://api.example.com/v1/chat/completions" and seen[1]["auth"] == "Bearer k"
    assert seen[1]["response_format"] == {"type": "json_object"} and seen[1]["temperature"] == 0.7
    for status, field in [(401, "settings.api_key"), (404, "settings.model"), (302, "settings.base_url")]:
        failing = OpenAICompatibleClient(
            "https://api.example.com/v1",
            "m",
            "",
            1.0,
            False,
            5.0,
            retries=0,
            transport=httpx.MockTransport(
                lambda r, s=status: httpx.Response(s, headers={"location": "http://10.0.0.1/"})
            ),
        )
        with pytest.raises(LLMError) as caught:
            failing.complete("s", "u", 10, None)
        assert caught.value.field == field


@needs_anthropic
def test_the_anthropic_client_asks_for_json_rows_at_low_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    class Messages:
        def create(self, **params: Any) -> Any:
            sent.update(params)
            usage = types.SimpleNamespace(input_tokens=7, output_tokens=9)
            text = types.SimpleNamespace(type="text", text='{"rows": []}')
            thinking = types.SimpleNamespace(type="thinking", thinking="")
            return types.SimpleNamespace(content=[thinking, text], usage=usage, stop_reason="end_turn")

    class FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            sent["client"] = kwargs
            self.beta = types.SimpleNamespace(messages=Messages())

        def close(self) -> None:
            sent["closed"] = True

    import anthropic

    fake = types.ModuleType("anthropic")
    for name in dir(anthropic):
        if name.endswith("Error"):
            setattr(fake, name, getattr(anthropic, name))
    fake.Anthropic = FakeAnthropic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    s = LLMTextSettings(api_key="secret://ANTHROPIC_KEY")
    client = make_client(s, GenerationContext(seed=0, secret=lambda name: f"value-of-{name}"))
    answer = client.complete("sys", "user", 123, {"type": "object"})
    client.close()
    assert answer == Completion('{"rows": []}', 7, 9, "end_turn") and sent["closed"]
    assert sent["client"]["api_key"] == "value-of-ANTHROPIC_KEY"
    assert sent["model"] == "claude-opus-5-6" and "temperature" not in sent
    assert sent["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert sent["fallbacks"] == "default" and sent["betas"] == ["server-side-fallback-2026-07-01"]
