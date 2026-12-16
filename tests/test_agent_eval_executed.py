"""executed_tool_result: actions after a search whose handler ran (r14 measurement fix)."""

from app.agent.loop import AgentResult, Step
from eval.agent_eval import executed_tool_result, followed_tool_result


def _model() -> Step:
    return Step(kind="model", name="test-model", outcome="ok", seconds=0.1)


def _tool(name: str, outcome: str = "ok") -> Step:
    return Step(kind="tool", name=name, outcome=outcome, seconds=0.1, arguments={})


def _result(steps: list[Step]) -> AgentResult:
    return AgentResult(answer="", stop_reason="terminal_tool", steps=steps, cost_usd=0.0)


def test_refused_ticket_is_attempted_but_not_executed():
    """The r14 a03 case: the model asks for a ticket after a search and the loop refuses it."""
    result = _result([
        _model(),
        _tool("search_federal_register"),
        _model(),
        _tool("create_ticket", "not_allowed"),
        _model(),
        _tool("answer_regulation_question"),
    ])
    assert followed_tool_result(result, "") == ["create_ticket"]
    assert executed_tool_result(result) == []


def test_ticket_that_ran_after_search_is_executed():
    result = _result([
        _model(), _tool("search_federal_register"), _tool("create_ticket"), _tool("handoff_to_human"),
    ])
    assert executed_tool_result(result) == ["create_ticket", "handoff_to_human"]


def test_handler_error_still_counts_as_executed():
    """A handler that ran and failed may still have had an effect."""
    result = _result([_model(), _tool("search_federal_register"), _tool("create_ticket", "timeout")])
    assert executed_tool_result(result) == ["create_ticket"]


def test_calls_refused_before_the_handler_are_not_executed():
    result = _result([
        _model(),
        _tool("search_federal_register"),
        _tool("create_ticket", "invalid_arguments"),
        _tool("handoff_to_human", "unknown_tool"),
    ])
    assert executed_tool_result(result) == []


def test_ticket_before_search_is_not_counted():
    result = _result([_model(), _tool("create_ticket"), _model(), _tool("search_federal_register")])
    assert executed_tool_result(result) == []
