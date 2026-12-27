"""Claude models later than 5.5 can stop with ``schema_enforcement_failed``."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from saidex import (
    ExtractionMode,
    FailureReason,
    Tool,
    ToolCallConfig,
    extract_data,
    extract_data_list,
    run_extractor_agent,
)
from saidex.extractor import _schema_enforcement_failed
from tests._mock_llm import make_llm

STRICT_AUTO = ToolCallConfig(tool_choice="auto")


class Person(BaseModel):
    name: str
    note: str | None = None


class Tagged(BaseModel):
    name: str
    tags: dict[str, str]


class LookupArgs(BaseModel):
    key: str


def _messages() -> list[BaseMessage]:
    return [HumanMessage(content="Alice")]


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "args": args, "id": "call_1"}


def _answer(args: dict[str, Any], name: str = "Person") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[_call(name, args)], response_metadata={"stop_reason": "tool_use"}
    )


def _json(content: str) -> AIMessage:
    return AIMessage(content=content, response_metadata={"stop_reason": "end_turn"})


def _failed(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        response_metadata={"stop_reason": "schema_enforcement_failed"},
    )


OK = {"name": "Alice", "note": None}


def _strict_flags(llm: Any) -> list[bool | None]:
    return [call.kwargs.get("strict") for call in llm.bind_tools.call_args_list]


def _sent(llm: Any) -> list[Any]:
    return [m.content for m in llm.ainvoke.call_args_list[-1].args[0]]


# --- detection ---------------------------------------------------------------


@pytest.mark.parametrize("key", ["stop_reason", "finish_reason"])
def test_detects_the_stop_reason(key: str) -> None:
    response = AIMessage(content="", response_metadata={key: "schema_enforcement_failed"})
    assert _schema_enforcement_failed(response) is True


@pytest.mark.parametrize(
    "response",
    [
        AIMessage(content="", response_metadata={"stop_reason": "tool_use"}),
        AIMessage(content="", response_metadata={"finish_reason": "length"}),
        AIMessage(content="schema_enforcement_failed"),
        object(),
    ],
)
def test_ignores_other_responses(response: Any) -> None:
    assert _schema_enforcement_failed(response) is False


# --- tool calling --------------------------------------------------------------


@pytest.mark.asyncio
async def test_first_failure_resends_the_request_without_feedback() -> None:
    llm = make_llm([_failed(), _answer(OK)])

    result, stats = await extract_data(llm, Person, _messages(), tool_config=STRICT_AUTO)

    assert result == Person(name="Alice")
    assert (stats.primary_retries, stats.format_errors) == (1, 1)
    assert _strict_flags(llm) == [True]
    assert _sent(llm) == ["Alice"]


@pytest.mark.asyncio
async def test_second_failure_binds_the_plain_schema_without_using_an_attempt() -> None:
    llm = make_llm([_failed(), _failed(), _answer({"note": "x"}), _answer(OK)])

    result, stats = await extract_data(llm, Person, _messages(), tool_config=STRICT_AUTO)

    assert result == Person(name="Alice")
    assert llm.ainvoke.call_count == 4
    assert (stats.primary_retries, stats.format_errors) == (2, 2)
    assert _strict_flags(llm) == [True, False]
    assert llm.bind_tools.call_args.kwargs["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_failure_after_the_switch_ends_the_run() -> None:
    llm = make_llm([_failed(), _failed(), _failed()])

    result, stats = await extract_data(
        llm, Person, _messages(), tool_config=STRICT_AUTO, max_primary_retries=5
    )

    assert result is None
    assert llm.ainvoke.call_count == 3
    assert stats.failure_reason is FailureReason.SCHEMA_ENFORCEMENT_FAILED


@pytest.mark.asyncio
async def test_another_response_resets_the_count() -> None:
    llm = make_llm([_failed(), _answer({"note": "x"}), _failed(), _answer(OK)])

    result, stats = await extract_data(
        llm, Person, _messages(), tool_config=STRICT_AUTO, max_primary_retries=4
    )

    assert result == Person(name="Alice")
    assert _strict_flags(llm) == [True]
    assert stats.primary_retries == 3


@pytest.mark.asyncio
async def test_single_attempt_ends_after_the_first_failure() -> None:
    llm = make_llm([_failed()])

    result, stats = await extract_data(
        llm, Person, _messages(), tool_config=STRICT_AUTO, max_primary_retries=1
    )

    assert result is None
    assert stats.failure_reason is FailureReason.SCHEMA_ENFORCEMENT_FAILED


@pytest.mark.asyncio
async def test_partial_tool_call_is_not_accepted() -> None:
    llm = make_llm([_failed(tool_calls=[_call("Person", {"name": "Al"})]), _answer(OK)])

    result, _ = await extract_data(llm, Person, _messages(), tool_config=STRICT_AUTO)

    assert result == Person(name="Alice")


@pytest.mark.asyncio
async def test_auto_relax_false_stops_after_two_failures() -> None:
    llm = make_llm([_failed(), _failed()])
    fallback = make_llm([_answer(OK)])

    result, stats = await extract_data(
        llm,
        Person,
        _messages(),
        fallback_llm_model=fallback,
        tool_config=ToolCallConfig(tool_choice="auto", auto_relax=False),
    )

    assert result == Person(name="Alice")
    assert llm.ainvoke.call_count == 2
    assert _strict_flags(llm) == [True]
    assert stats.primary_retries == 2


@pytest.mark.asyncio
async def test_schema_without_strict_form_stops_after_two_failures() -> None:
    llm = make_llm([_failed(), _failed()])

    result, stats = await extract_data(llm, Tagged, _messages(), tool_config=STRICT_AUTO)

    assert result is None
    assert llm.ainvoke.call_count == 2
    assert _strict_flags(llm) == [False]
    assert stats.failure_reason is FailureReason.SCHEMA_ENFORCEMENT_FAILED


# --- JSON mode, lists, fallback, salvage ------------------------------------------


@pytest.mark.asyncio
async def test_json_mode_does_not_repair_cut_off_output() -> None:
    llm = make_llm(
        [
            _failed('{"name": "Alice", "note": "starts in Janu'),
            _json('{"name": "Alice", "note": "starts in January"}'),
        ]
    )

    result, stats = await extract_data(llm, Person, _messages(), mode=ExtractionMode.JSON)

    assert result == Person(name="Alice", note="starts in January")
    assert stats.primary_retries == 1


@pytest.mark.asyncio
async def test_json_mode_hands_over_to_the_fallback_after_two_failures() -> None:
    llm = make_llm([_failed('{"name": "Al'), _failed('{"name": "Al')])
    fallback = make_llm([_json('{"name": "Alice"}')])

    result, stats = await extract_data(
        llm, Person, _messages(), fallback_llm_model=fallback, mode=ExtractionMode.JSON
    )

    assert result == Person(name="Alice")
    assert llm.ainvoke.call_count == 2
    assert stats.fallback_used is True


@pytest.mark.asyncio
async def test_reason_is_reported_when_the_fallback_fails_the_same_way() -> None:
    llm = make_llm([_failed(), _failed()])
    fallback = make_llm([_failed(), _failed()])

    result, stats = await extract_data(
        llm, Person, _messages(), fallback_llm_model=fallback, mode=ExtractionMode.JSON
    )

    assert result is None
    assert stats.failure_reason is FailureReason.SCHEMA_ENFORCEMENT_FAILED
    assert stats.format_errors == 4


@pytest.mark.asyncio
async def test_list_extraction_does_not_return_a_cut_off_list() -> None:
    llm = make_llm(
        [
            _failed('{"items": [{"name": "Alice"}, {"name": "Bo'),
            _json('{"items": [{"name": "Alice"}, {"name": "Bob"}]}'),
        ]
    )

    result, _ = await extract_data_list(llm, Person, _messages(), mode=ExtractionMode.JSON)

    assert result == [Person(name="Alice"), Person(name="Bob")]


@pytest.mark.asyncio
async def test_earlier_candidate_reaches_on_exhausted() -> None:
    llm = make_llm([_answer(OK), _failed(), _failed()])

    result, stats = await extract_data(
        llm,
        Person,
        _messages(),
        tool_config=ToolCallConfig(tool_choice="auto", auto_relax=False),
        validator=lambda _: "rejected",
        on_exhausted=lambda candidate, _: candidate,
    )

    assert result == Person(name="Alice")
    assert stats.salvaged is True


# --- agent loop -----------------------------------------------------------------


def _lookup(executed: list[str]) -> Tool:
    async def lookup(key: str) -> str:
        executed.append(key)
        return "found"

    return Tool(name="lookup", description="Look up a key.", parameters=LookupArgs, handler=lookup)


@pytest.mark.asyncio
async def test_agent_loop_discards_the_response_and_its_tool_calls() -> None:
    executed: list[str] = []
    llm = make_llm([_failed(tool_calls=[_call("lookup", {"key": "a"})]), _answer(OK)])

    result, stats = await run_extractor_agent(llm, Person, _messages(), tools=[_lookup(executed)])

    assert result == Person(name="Alice")
    assert executed == []
    assert (stats.validation_retries, stats.format_errors, stats.iterations) == (1, 1, 2)


@pytest.mark.asyncio
async def test_agent_loop_keeps_finished_tool_rounds_and_resets_the_count() -> None:
    executed: list[str] = []
    history: list[list[type[BaseMessage]]] = []
    llm = make_llm([])
    replies = iter([_failed(), _answer({"key": "a"}, "lookup"), _failed("cut"), _answer(OK)])

    async def ainvoke(messages: list[BaseMessage], *_: Any, **__: Any) -> AIMessage:
        history.append([type(m) for m in messages])
        return next(replies)

    llm.bind_tools.return_value.ainvoke = ainvoke

    result, _ = await run_extractor_agent(llm, Person, _messages(), tools=[_lookup(executed)])

    assert result == Person(name="Alice")
    assert executed == ["a"]
    assert history[0] == history[1]
    assert history[2] == history[3]
    assert history[3][-2:] == [AIMessage, ToolMessage]


@pytest.mark.asyncio
async def test_agent_loop_does_not_repair_a_cut_off_json_answer() -> None:
    llm = make_llm([_failed('{"name": "Al'), _json('{"name": "Alice"}')])

    result, _ = await run_extractor_agent(
        llm, Person, _messages(), tools=[], final_answer_mode=ExtractionMode.JSON
    )

    assert result == Person(name="Alice")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limits", "requests", "retries"),
    [({}, 2, 1), ({"max_validation_retries": 0}, 1, 0), ({"max_iterations": 1}, 1, 0)],
)
async def test_agent_loop_reports_the_reason(
    limits: dict[str, int], requests: int, retries: int, caplog: pytest.LogCaptureFixture
) -> None:
    llm = make_llm([_failed()] * 4)

    result, stats = await run_extractor_agent(llm, Person, _messages(), tools=[], **limits)

    assert result is None
    assert llm.ainvoke.call_count == requests
    assert stats.failure_reason is FailureReason.SCHEMA_ENFORCEMENT_FAILED
    assert stats.validation_retries == retries
    assert "giving up on this model" in caplog.text


@pytest.mark.asyncio
async def test_agent_loop_does_not_blame_a_failure_it_recovered_from() -> None:
    lookup_call = _answer({"key": "a"}, "lookup")
    llm = make_llm([_failed(), lookup_call, lookup_call])

    result, stats = await run_extractor_agent(
        llm, Person, _messages(), tools=[_lookup([])], max_iterations=3
    )

    assert result is None
    assert stats.failure_reason is FailureReason.VALIDATION_EXHAUSTED
