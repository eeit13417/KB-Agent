"""Tests for replies taken from a `replaces_answer` tool (round r20b).

Spec: docs/specs/fedreg-reply-from-tool.md. Written from the spec alone.
AC-2 is covered by the updated `test_tool_definition` in tests/test_federal_register.py and
AC-9 by the updated route test in tests/test_fedreg_abstracts.py; AC-11 is r20's test there.
This file covers AC-1, AC-3 to AC-8 and AC-10. No network: HTTP goes through
httpx.MockTransport, and the model is a scripted fake client.
"""

import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pydantic
import pytest

from app.agent.federal_register import TOOL
from app.agent.loop import STOPPED_ANSWER, Limits, Provider, run_agent
from app.agent.router import answer_tool, route_message
from app.agent.tools import AgentContext, Tool, ToolBadResponse

FEDREG_FIXTURE = (
    Path(__file__).parent / "fixtures" / "fedreg-abstracts" / "newest-overtime-proposed.json"
)


# ---------------------------------------------------------------------------
# The fake model client (docs/specs/agent-loop.md, "Test setup")
# ---------------------------------------------------------------------------


class FakeModelClient:
    """Returns scripted responses in order and records every call's keyword arguments.
    A scripted entry that is an exception instance is raised."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        entry = self.script.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        return entry


_ids = iter(range(1, 10_000))


def tool_call(name, arguments):
    return SimpleNamespace(
        id=f"call_{next(_ids)}",
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def response(content=None, tool_calls=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )


def calls(*tool_calls):
    return response(tool_calls=list(tool_calls))


def reply(text):
    return response(content=text)


def provider(client, model="model-a"):
    return Provider(client=client, model=model, input_per_million=1.0, output_per_million=2.0)


# ---------------------------------------------------------------------------
# The test tools (the spec's `look`, `stop` and `plain`)
# ---------------------------------------------------------------------------


class LookArgs(pydantic.BaseModel):
    text: str = ""
    fail: bool = False


class NoArgs(pydantic.BaseModel):
    pass


def _look(args, context):
    if args.fail:
        raise ToolBadResponse("The search failed.")
    return args.text


LOOK = Tool(
    name="look",
    description="Look something up.",
    args_model=LookArgs,
    handler=_look,
    replaces_answer=True,
)
STOP = Tool(
    name="stop",
    description="Stop here.",
    args_model=NoArgs,
    handler=lambda args, context: "stopped here",
    terminal=True,
)
PLAIN = Tool(
    name="plain",
    description="A plain tool.",
    args_model=NoArgs,
    handler=lambda args, context: "plain result",
)
TOOLS = [LOOK, STOP, PLAIN]
# The same tools with the flag off: what run_agent did before r20b.
TOOLS_UNFLAGGED = [dataclasses.replace(LOOK, replaces_answer=False), STOP, PLAIN]

MESSAGES = [
    {"role": "system", "content": "You are a test."},
    {"role": "user", "content": "Hi."},
]


def look(text):
    return tool_call("look", {"text": text})


def look_fails():
    return tool_call("look", {"fail": True})


def stop():
    return tool_call("stop", {})


def plain():
    return tool_call("plain", {})


def run(script, tools=TOOLS, limits=Limits(), extra_providers=()):
    """Run the loop with one scripted client (plus any extra providers after it).
    The clock always reads 0, so no timeout and every duration is 0."""
    model = FakeModelClient(script)
    providers = [provider(model)] + list(extra_providers)
    result = run_agent(
        MESSAGES, tools, providers, AgentContext(), limits=limits, clock=lambda: 0.0
    )
    return result, model


def same_run(a, b):
    """Stop reason, steps and cost equal (the spec: "as they would be without the flag")."""
    assert a.stop_reason == b.stop_reason
    assert a.steps == b.steps
    assert a.cost_usd == pytest.approx(b.cost_usd)


# ---------------------------------------------------------------------------
# AC-1
# ---------------------------------------------------------------------------


def test_replaces_answer_defaults_to_false_and_is_not_in_the_schema():
    """AC-1: a Tool built without `replaces_answer` has it false, and schema() has no
    `replaces_answer` key: the same dict as before."""
    tool = Tool(
        name="plain",
        description="A plain tool.",
        args_model=NoArgs,
        handler=lambda args, context: "plain result",
    )

    assert tool.replaces_answer is False
    assert tool.schema() == {
        "type": "function",
        "function": {
            "name": "plain",
            "description": "A plain tool.",
            "parameters": NoArgs.model_json_schema(),
        },
    }
    # The flag set to true is not shown to the model either.
    assert LOOK.schema() == dataclasses.replace(LOOK, replaces_answer=False).schema()
    assert "replaces_answer" not in json.dumps(LOOK.schema())


# ---------------------------------------------------------------------------
# AC-3
# ---------------------------------------------------------------------------


def test_model_text_after_a_search_is_replaced():
    """AC-3: `look` returns "first", then the model replies "Here is a summary.": answer
    "first", stop reason `answer`, two model calls."""
    script = [calls(look("first")), reply("Here is a summary.")]

    result, model = run(script)

    assert result.answer == "first"
    assert result.stop_reason == "answer"
    assert len(model.calls) == 2
    assert "Here is a summary" not in result.answer
    tool_steps = [(s.name, s.outcome) for s in result.steps if s.kind == "tool"]
    assert tool_steps == [("look", "ok")]
    # Stop reason, steps and cost are as without the flag.
    unflagged, _ = run(script, tools=TOOLS_UNFLAGGED)
    assert unflagged.answer == "Here is a summary."
    same_run(result, unflagged)


# ---------------------------------------------------------------------------
# AC-4
# ---------------------------------------------------------------------------


def test_the_latest_search_counts():
    """AC-4: `look` returns "first", then "second", then the model replies: answer
    "second"."""
    script = [calls(look("first")), calls(look("second")), reply("Here is a summary.")]

    result, model = run(script)

    assert result.answer == "second"
    assert result.stop_reason == "answer"
    assert len(model.calls) == 3


def test_the_latest_search_counts_within_one_turn():
    """AC-4: two `look` calls in the same turn ("first", then "second"): answer "second"."""
    script = [calls(look("first"), look("second")), reply("Here is a summary.")]

    result, _ = run(script)

    assert result.answer == "second"
    assert result.stop_reason == "answer"


# ---------------------------------------------------------------------------
# AC-5
# ---------------------------------------------------------------------------


def test_a_failed_search_keeps_nothing():
    """AC-5: `look` raises ToolBadResponse, then the model replies "Sorry.": answer
    "Sorry."."""
    result, model = run([calls(look_fails()), reply("Sorry.")])

    assert result.answer == "Sorry."
    assert result.stop_reason == "answer"
    assert [(s.name, s.outcome) for s in result.steps if s.kind == "tool"] == [
        ("look", "bad_response")
    ]
    assert len(model.calls) == 2


def test_a_failed_search_does_not_drop_an_earlier_kept_result():
    """AC-5 with the contract's "nothing is kept for any other outcome": a failed `look`
    after a successful one keeps the earlier "first"."""
    script = [calls(look("first")), calls(look_fails()), reply("Sorry.")]

    result, _ = run(script)

    assert result.answer == "first"
    assert result.stop_reason == "answer"


# ---------------------------------------------------------------------------
# AC-6
# ---------------------------------------------------------------------------


def test_a_terminal_tool_still_wins():
    """AC-6: `look` returns "first", then `stop`: answer "stopped here", stop reason
    `terminal_tool`."""
    result, model = run([calls(look("first")), calls(stop())])

    assert result.answer == "stopped here"
    assert result.stop_reason == "terminal_tool"
    assert len(model.calls) == 2


# ---------------------------------------------------------------------------
# AC-7
# ---------------------------------------------------------------------------


def test_max_steps_after_a_search_gives_the_search():
    """AC-7: `look` returns "first", then the model calls `plain` until max_steps (3):
    answer "first", stop reason `max_steps`."""
    script = [calls(look("first")), calls(plain()), calls(plain())]

    result, model = run(script, limits=Limits(max_steps=3))

    assert result.answer == "first"
    assert result.stop_reason == "max_steps"
    assert len(model.calls) == 3
    unflagged, _ = run(script, tools=TOOLS_UNFLAGGED, limits=Limits(max_steps=3))
    assert unflagged.answer == STOPPED_ANSWER
    same_run(result, unflagged)


def test_max_steps_without_a_search_gives_stopped_answer():
    """AC-7: with no `look` call, `plain` until max_steps (3) gives STOPPED_ANSWER."""
    script = [calls(plain()), calls(plain()), calls(plain())]

    result, model = run(script, limits=Limits(max_steps=3))

    assert result.answer == STOPPED_ANSWER
    assert result.stop_reason == "max_steps"
    assert len(model.calls) == 3


def _provider_error_run(first_turn, tools=TOOLS):
    """Two providers; the first turn is answered by the first, and the second model call
    raises for every provider."""
    second = FakeModelClient([RuntimeError("down")])
    result, first = run(
        [calls(first_turn), RuntimeError("down")],
        tools=tools,
        extra_providers=[provider(second, model="model-b")],
    )
    return result, first, second


def test_provider_error_after_a_search_gives_the_search():
    """AC-7: `look` returns "first", then every provider raises: answer "first", stop
    reason `provider_error`."""
    result, first, second = _provider_error_run(look("first"))

    assert result.answer == "first"
    assert result.stop_reason == "provider_error"
    assert len(first.calls) == 2
    assert len(second.calls) == 1
    unflagged, _, _ = _provider_error_run(look("first"), tools=TOOLS_UNFLAGGED)
    assert unflagged.answer == STOPPED_ANSWER
    same_run(result, unflagged)


def test_provider_error_without_a_search_gives_stopped_answer():
    """AC-7: with no `look` call (`plain` instead), every provider raising on the second
    call gives STOPPED_ANSWER."""
    result, _, _ = _provider_error_run(plain())

    assert result.answer == STOPPED_ANSWER
    assert result.stop_reason == "provider_error"


# ---------------------------------------------------------------------------
# AC-8
# ---------------------------------------------------------------------------


def test_no_flag_no_change():
    """AC-8: `plain` returns, then the model replies "Done.": answer "Done."."""
    result, model = run([calls(plain()), reply("Done.")])

    assert result.answer == "Done."
    assert result.stop_reason == "answer"
    assert len(model.calls) == 2


# ---------------------------------------------------------------------------
# AC-10: through route_message, search then the answer tool
# ---------------------------------------------------------------------------


def test_route_message_search_then_answer_tool_is_rag():
    """AC-10: the model calls the search (TOOL's fields, handler over a mock HTTP client
    serving the r20 AC-7 fixture), then `answer_regulation_question`: the route is `rag`."""
    body = json.loads(FEDREG_FIXTURE.read_text(encoding="utf-8"))
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    search_tool = dataclasses.replace(
        TOOL, handler=lambda args, context: TOOL.handler(args, context, client=http)
    )
    model = FakeModelClient(
        [
            calls(
                tool_call(
                    "search_federal_register",
                    {"term": "overtime", "document_type": "proposed_rule"},
                )
            ),
            calls(
                tool_call(
                    "answer_regulation_question",
                    {"question": "Are there any recent proposed rules about overtime?"},
                )
            ),
        ]
    )

    route = route_message(
        "Are there any recent proposed rules about overtime?",
        [answer_tool(), search_tool],
        [provider(model)],
        AgentContext(),
    )

    assert route.kind == "rag"
    assert len(model.calls) == 2
    assert [(s.name, s.outcome) for s in route.result.steps if s.kind == "tool"] == [
        ("search_federal_register", "ok"),
        ("answer_regulation_question", "ok"),
    ]
