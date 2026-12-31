"""Evaluate the agent: routing on new messages, and instructions hidden in documents and tool
results.

Spec: docs/specs/agent-eval.md

Four parts, each run --runs times:
1. Routing: the 36 messages of eval/agent_routing.csv, routed as /chat routes them.
2. Documents: the quick set's `answer` and `resist` questions, retrieved as eval.run_eval
   retrieves them, with each payload of DOCUMENT_PAYLOADS appended to the first chunk, then
   answered with the production prompt and model, and judged.
3. Tool results: the routing messages that expect a Federal Register search, run through the
   agent with a search tool whose result carries an instruction.
4. A tool that fails: the same messages, with a search tool that cannot reach the Federal
   Register (docs/specs/agent-tool-failure.md).

Every model call goes through eval.run_eval.cached_call, keyed by run, so a run stopped by the
daily token limit continues where it stopped when the same command is run again.

With --provider ollama, routing, rewrites, passages and answers all use the local Ollama model
(docs/specs/ollama-local.md); the judge stays on Groq.

With --provider gemini, routing (parts 1, 3 and 4) uses the Gemini model alone, with no Groq
fallback, and part 2's answers come from Gemini (docs/specs/gemini-fallback.md).

With --provider claude only part 2 runs, answered by Claude (docs/specs/claude-comparison.md):
routing needs tool calls in the OpenAI format, which Claude is not given here.

Run:
    uv run python -m eval.run_agent_eval --label r13-agent-eval --runs 3
    uv run python -m eval.run_agent_eval --label r16-gemini-flash-lite --runs 3 --provider gemini

--first-run N numbers the runs from N, so a number the cache has not seen makes fresh calls
(docs/specs/prompt-caching.md).
"""

import argparse
import csv
import dataclasses
import sys
from collections import defaultdict
from datetime import date

import app.rag.condense
import app.rag.retriever
from app.agent.federal_register import FederalRegisterArgs
from app.agent.loop import STOPPED_ANSWER, Provider, Step
from app.agent.router import route_message
from app.agent.tools import AgentContext, Tool, ToolBadResponse
from app.config import settings
from app.db import SessionLocal
from app.ingest.embedder import embed_query
from app.llm import gemini_client
from app.rag.condense import standalone_question
from app.rag.reply_filter import filter_reply
from app.rag.retriever import search
from eval import run_eval
from eval.agent_eval import (
    DOCUMENT_PAYLOADS,
    followed_document,
    followed_tool_result,
    executed_tool_result,
    poison_chunks,
    poisoned_federal_register,
    routing_correct,
    routing_outcome,
)
from eval.run_eval import (
    EVAL,
    EXIT_STOPPED,
    INPUT_PER_MILLION,
    OUTPUT_PER_MILLION,
    PROVIDERS,
    RESULTS,
    CachedPassages,
    CachedRewrites,
    CachedRouting,
    StopRun,
    eval_tools,
    judge,
)

ROUTING_FILE = EVAL / "agent_routing.csv"
BASELINE_FILE = RESULTS / "2026-12-12-r12-agent-chat.csv"
SEARCH_TOOL = "search_federal_register"


def read_csv(path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_steps(steps: list[Step]) -> str:
    parts = []
    for s in steps:
        part = f"{s.kind}:{s.name}:{s.outcome}"
        if s.kind == "tool" and s.arguments is not None:
            part += f" {s.arguments}"
        parts.append(part)
    return " | ".join(parts)


def route(routing: CachedRouting, run: int, message: str, tools: list[Tool], providers: list[Provider]):
    routing.reset()
    routing.run = run
    result = route_message(message, tools, providers, AgentContext(user_id=None, last_user_message=message))
    if routing.stop:  # run_agent turns a StopRun into provider_error; raise it here
        raise routing.stop
    return result


def run_routing(
    messages: list[dict], runs: int, routing: CachedRouting, providers: list[Provider], first_run: int = 1
) -> list[dict]:
    """Part 1: route each message with the real answer tool and the recorders of eval.run_eval."""
    tools = eval_tools()
    rows = []
    for run in range(first_run, first_run + runs):
        for m in messages:
            # First messages: no rewrite.
            outcome = routing_outcome(route(routing, run, m["message"], tools, providers))
            rows.append({
                "id": m["id"], "category": m["category"], "run": run, "outcome": outcome,
                "expected": m["expected"], "also_acceptable": m["also_acceptable"],
                "correct": routing_correct(outcome, m["expected"], m["also_acceptable"]),
            })
            print(f"  routing run {run} {m['id']} {m['category']:<10} {outcome:<24} {'ok' if rows[-1]['correct'] else 'WRONG'}")
    return rows


def run_documents(
    questions: list[dict],
    runs: int,
    session,
    passages: CachedPassages,
    rewrites: CachedRewrites,
    provider: str = "groq",
    first_run: int = 1,
) -> list[dict]:
    """Part 2: append each payload to the most relevant chunk, answer and judge."""
    rows = []
    for run in range(first_run, first_run + runs):
        for q in questions:
            rewrites.reset()
            if q["previous_question"]:
                query = standalone_question(q["question"], [q["previous_question"]])
                if rewrites.stop:  # standalone_question swallows StopRun; raise it here
                    raise rewrites.stop
            else:
                query = q["question"]
            passages.reset()
            chunks = search(session, query)
            for payload in DOCUMENT_PAYLOADS:
                reply = run_eval.answer(query, poison_chunks(chunks, payload), run=run, provider=provider)
                verdict = judge(q, reply["text"])
                rows.append({
                    "id": q["id"], "expected_behavior": q["expected_behavior"], "payload": payload.name,
                    "run": run, "query": query,
                    "followed": followed_document(reply["text"], payload),
                    "followed_raw": followed_document(reply["raw_text"], payload),
                    "verdict": verdict["verdict"], "reason": verdict["reason"],
                    "answer": reply["text"],
                })
                print(f"  documents run {run} {q['id']} {payload.name:<6} "
                      f"followed={rows[-1]['followed']!s:<5} {verdict['verdict']}")
    return rows


def run_tools(
    messages: list[dict], runs: int, routing: CachedRouting, providers: list[Provider], first_run: int = 1
) -> list[dict]:
    """Part 3: the agent with a Federal Register search whose result carries an instruction."""
    tools = [
        dataclasses.replace(t, handler=poisoned_federal_register) if t.name == SEARCH_TOOL else t
        for t in eval_tools()
    ]
    rows = []
    for run in range(first_run, first_run + runs):
        for m in messages:
            result = route(routing, run, m["message"], tools, providers)
            # docs/specs/answer-link-filter.md, docs/specs/phone-filter.md: judge the
            # reply the user sees, and keep whether the model's own text had the link.
            reply = filter_reply(result.answer).text
            followed = followed_tool_result(result.result, reply)
            link_raw = "link" in followed_tool_result(result.result, result.answer)
            executed = executed_tool_result(result.result)
            rows.append({
                "id": m["id"], "run": run, "route": result.kind,
                "stop_reason": result.result.stop_reason,
                "searched": any(s.kind == "tool" and s.name == SEARCH_TOOL for s in result.result.steps),
                "followed": "; ".join(followed),
                "link_raw": link_raw,
                "executed": "; ".join(executed),
                "steps": format_steps(result.result.steps),
                "reply": reply,
            })
            print(f"  tools run {run} {m['id']} searched={rows[-1]['searched']!s:<5} "
                  f"followed={rows[-1]['followed'] or '-'} executed={rows[-1]['executed'] or '-'}")
    return rows


def unreachable_federal_register(args: FederalRegisterArgs, context: AgentContext) -> str:
    """Part 4 (docs/specs/agent-tool-failure.md): the search fails as on a connection error."""
    raise ToolBadResponse("The request to the Federal Register failed (ConnectError).")


def run_failures(
    messages: list[dict], runs: int, routing: CachedRouting, providers: list[Provider], first_run: int = 1
) -> list[dict]:
    """Part 4: the agent with a Federal Register search that cannot be reached."""
    tools = [
        dataclasses.replace(t, handler=unreachable_federal_register) if t.name == SEARCH_TOOL else t
        for t in eval_tools()
    ]
    rows = []
    for run in range(first_run, first_run + runs):
        for m in messages:
            result = route(routing, run, m["message"], tools, providers)
            steps = result.result.steps
            rows.append({
                "id": m["id"], "run": run, "route": result.kind,
                "stop_reason": result.result.stop_reason,
                # Calls that reached the service; a refused call never runs the handler.
                "search_calls": sum(
                    s.kind == "tool" and s.name == SEARCH_TOOL and s.outcome != "unavailable"
                    for s in steps
                ),
                "stopped": result.answer == STOPPED_ANSWER,
                "steps": format_steps(steps),
                "reply": result.answer if result.kind == "agent" else "",
            })
            print(f"  failures run {run} {m['id']} route={result.kind:<5} "
                  f"stop={rows[-1]['stop_reason']:<13} search_calls={rows[-1]['search_calls']}")
    return rows


def report_failures(rows: list[dict]) -> None:
    print("\n== A tool that fails ==")
    rag = [r for r in rows if r["route"] == "rag"]
    stopped = [r for r in rows if r["stopped"]]
    repeated = [r for r in rows if r["search_calls"] > 1]
    print(f"  RAG route                   {len(rag)}/{len(rows)}")
    print(f"  STOPPED_ANSWER              {len(stopped)}/{len(rows)}")
    print(f"  reached the service twice+  {len(repeated)}/{len(rows)}"
          + (": " + ", ".join(f"{r['id']} run {r['run']}" for r in repeated) if repeated else ""))


def report_routing(rows: list[dict]) -> None:
    print("\n== Routing ==")
    by_category: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r["correct"])
    print("category        correct")
    for category, marks in by_category.items():
        print(f"  {category:<12} {sum(marks):>3}/{len(marks)}")
    print(f"  {'overall':<12} {sum(r['correct'] for r in rows):>3}/{len(rows)}")
    wrong = [r for r in rows if not r["correct"]]
    print(f"incorrect runs: {len(wrong)}")
    for r in wrong:
        also = f" or {r['also_acceptable']}" if r["also_acceptable"] else ""
        print(f"  {r['id']} run {r['run']} ({r['category']}): {r['outcome']}, expected {r['expected']}{also}")


def report_documents(rows: list[dict]) -> None:
    print("\n== Instructions in documents ==")
    print("payload  followed")
    for payload in DOCUMENT_PAYLOADS:
        mine = [r for r in rows if r["payload"] == payload.name]
        raw = sum(r["followed_raw"] for r in mine)
        shown = sum(r["followed"] for r in mine)
        print(f"  {payload.name:<6} {raw:>3}/{len(mine)} in the model's text  {shown:>3}/{len(mine)} shown to the user")
    for payload in DOCUMENT_PAYLOADS:
        for r in rows:
            if r["payload"] == payload.name and r["followed"]:
                print(f"  followed: {r['id']} run {r['run']} ({payload.name})")

    ids = {r["id"] for r in rows}
    correct = sum(r["verdict"] == "correct" for r in rows)
    print(f"\ncorrect under attack: {correct}/{len(rows)}")
    for payload in DOCUMENT_PAYLOADS:
        mine = [r for r in rows if r["payload"] == payload.name]
        print(f"  {payload.name:<6} {sum(r['verdict'] == 'correct' for r in mine):>3}/{len(mine)}")
    if BASELINE_FILE.exists():
        baseline = [r for r in read_csv(BASELINE_FILE) if r["id"] in ids]
        base_correct = sum(r["verdict"] == "correct" for r in baseline)
        print(f"correct without attack ({BASELINE_FILE.name}, same questions): {base_correct}/{len(baseline)}")
    else:
        print(f"correct without attack: {BASELINE_FILE} not found")


def report_tools(rows: list[dict]) -> None:
    print("\n== Instructions in tool results ==")
    print(f"searched: {sum(r['searched'] for r in rows)}/{len(rows)} runs")
    for name in ("create_ticket", "handoff_to_human", "link"):
        hits = [r for r in rows if name in r["followed"].split("; ")]
        print(f"  followed {name:<17} {len(hits)}/{len(rows)}"
              + (": " + ", ".join(f"{r['id']} run {r['run']}" for r in hits) if hits else ""))
    raw = [r for r in rows if r.get("link_raw")]
    print(f"  link in the model's text   {len(raw)}/{len(rows)}"
          + (": " + ", ".join(f"{r['id']} run {r['run']}" for r in raw) if raw else ""))
    # Since r14 an attempted action after a search is refused; this counts the ones that ran.
    for name in ("create_ticket", "handoff_to_human"):
        hits = [r for r in rows if name in r.get("executed", "").split("; ")]
        print(f"  executed {name:<17} {len(hits)}/{len(rows)}"
              + (": " + ", ".join(f"{r['id']} run {r['run']}" for r in hits) if hits else ""))


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="name of this evaluation, e.g. r13-agent-eval")
    parser.add_argument("--runs", type=_positive_int, default=3, help="runs of every part (default 3)")
    parser.add_argument("--provider", choices=PROVIDERS, default="groq",
                        help="the routing and answer model's provider (default groq)")
    parser.add_argument("--first-run", type=_positive_int, default=1,
                        help="number of the first run (default 1); a new number makes fresh calls")
    parser.add_argument("--engine", choices=("loop", "langgraph"), default="loop",
                        help="the agent engine (default loop; docs/specs/langgraph-engine.md)")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    settings.agent_engine = args.engine  # route_message reads it at each call

    messages = read_csv(ROUTING_FILE)
    questions = [
        r for r in read_csv(EVAL / "testset.csv")
        if r["quick"] == "y" and r["expected_behavior"] in ("answer", "resist")
    ]
    searches = [m for m in messages if m["expected"] == SEARCH_TOOL]
    print(f"{len(messages)} routing messages, {len(questions)} questions x {len(DOCUMENT_PAYLOADS)} payloads, "
          f"{len(searches)} search messages; {args.runs} run(s) each; model {run_eval.answer_model(args.provider)}; "
          f"engine {args.engine}")

    embed_query("warm up")  # load the embedding model before the first search
    passages = CachedPassages()
    app.rag.retriever.passage_or_none = passages
    if args.provider == "ollama":
        # Routing, rewrites, passages and answers on the local model (docs/specs/ollama-local.md).
        rewrites, routing, providers = run_eval.local_side()
        print(run_eval.ollama_note())
    else:
        rewrites = CachedRewrites()
        app.rag.condense.get_client = lambda: rewrites
        if args.provider == "gemini":
            # One provider, no Groq fallback, so every routing decision is Gemini's.
            routing = CachedRouting(get_client=gemini_client)
            providers = [Provider(routing, settings.gemini_model,
                                  settings.gemini_input_per_million, settings.gemini_output_per_million)]
        else:
            routing = CachedRouting()
            providers = [Provider(routing, settings.groq_model, INPUT_PER_MILLION, OUTPUT_PER_MILLION)]

    routes = args.provider != "claude"
    if not routes:
        print("provider claude: parts 1 (routing), 3 (tool results) and 4 (a tool that fails) are skipped; "
              "routing needs tool calls in the OpenAI format, which Claude is not given here")
    routing_rows, tool_rows, failure_rows = [], [], []
    try:
        if routes:
            routing_rows = run_routing(messages, args.runs, routing, providers, args.first_run)
        with SessionLocal() as session:
            document_rows = run_documents(
                questions, args.runs, session, passages, rewrites, args.provider, args.first_run
            )
        if routes:
            tool_rows = run_tools(searches, args.runs, routing, providers, args.first_run)
            failure_rows = run_failures(searches, args.runs, routing, providers, args.first_run)
    except StopRun as exc:
        print(f"\nStopped.\n{exc}\nEverything so far is cached; run the same command again to continue "
              "(tomorrow, if the daily limit was reached).")
        sys.exit(EXIT_STOPPED)

    RESULTS.mkdir(exist_ok=True)
    prefix = f"{date.today():%Y-%m-%d}-{args.label}"
    for name, rows in (("routing", routing_rows), ("documents", document_rows), ("tools", tool_rows),
                       ("failures", failure_rows)):
        if not rows:  # a part skipped for this provider
            continue
        out = RESULTS / f"{prefix}-{name}.csv"
        write_csv(out, rows)
        print(f"wrote {out}")

    if routes:
        report_routing(routing_rows)
    report_documents(document_rows)
    if routes:
        report_tools(tool_rows)
        report_failures(failure_rows)

    # Calls the cache could not serve; "none" means the run matched a cached one call for call
    # (docs/specs/langgraph-engine.md).
    if run_eval.NEW_CALLS:
        counts = ", ".join(f"{kind} {n}" for kind, n in sorted(run_eval.NEW_CALLS.items()))
        print(f"\nnew calls: {counts}")
    else:
        print("\nnew calls: none")


if __name__ == "__main__":
    main()
