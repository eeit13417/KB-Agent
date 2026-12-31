# US Labor Law Assistant

[![CI](https://github.com/eeit13417/KB-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/eeit13417/KB-Agent/actions/workflows/ci.yml)

**Live demo:** https://kb-agent-fbigemfs4q-uc.a.run.app (it sleeps when idle: the first page load or question can take about a minute)

A support agent for U.S. federal labor regulations. It answers questions about wages,
hours, overtime, family and medical leave, child labor and workplace safety. It cites the
regulation section behind every claim and says so when the knowledge base has no answer.
It can also look up recent Federal Register documents, open a support ticket or hand the
conversation to a person.

## Highlights

- A hand-reviewed test set, three runs per change and targets fixed
  before each run. Accuracy rose from 66% to 87% over twenty-one measured rounds. Seven were
  rejected, and the rejected rounds are documented as fully as the accepted ones.
- **A hand-written agent loop**, and the same loop in LangGraph. It routes each message to
  the answering pipeline or to one of three tools. It enforces limits on steps, cost and
  time, sends invalid tool calls back to the model to correct, and refuses a tool that
  already failed in the request, so the model takes another path. Rewritten as a LangGraph
  graph (`AGENT_ENGINE=langgraph`), it made the same model calls on all 291 rows of the agent
  evaluation, for about 2.5 ms more a request (r24). On that engine, a hand-off pauses the
  run with a LangGraph interrupt until a person replies, and the reply appears in the
  user's chat. Production runs the hand-written one.
- **Safety fixed in code, and measured.** Instructions hidden in documents and tool results
  were tested first. Then three code rules were added: no action after reading external
  content, no unofficial links in replies and no unofficial phone numbers. A fourth stops the
  model from summarizing Federal Register documents it has not read. Each rule's effect is
  measured, and so is what it does not stop.
- **Two providers.** If Groq still fails after short retries, Gemini takes over, on the
  live site too. The two models were compared on the same test set.
- **A local mode.** With `LLM_PROVIDER=ollama`, every model call goes to Qwen3 8B on the same
  machine through Ollama, with no API key and no question sent to a cloud model. Measured on
  the same test set against Groq, it is free, but 9 points less accurate (r23).
- **An MCP server.** Claude Code, Claude Desktop or any other MCP client can search the
  knowledge base and ask it questions through three read-only tools.
- **A trace for every request**: latency by stage, tokens, cost, model, prompt version,
  sources and agent steps.
- **Spec-first development.** For every feature, tests are written from the spec by an
  agent that never sees the implementation, before any code exists. CI runs the tests, the
  frontend build and a 20-question evaluation on every pull request.

## What it does

![The chat: an answer to a question about waiting time, citing 29 CFR §§ 785.14 to 785.16](docs/images/chat.png)

| You write | What happens |
|---|---|
| "Is time spent waiting for work counted as hours worked?" | Searches the knowledge base and streams an answer that cites its sections (here 29 CFR Part 785); the retrieved sources are listed beside it |
| "Are there any recent proposed rules about overtime?" | Queries the live Federal Register API and lists the documents found, each with its official abstract and link |
| "Please open a ticket: my overtime was not paid" | Creates a ticket for the support team and says so |
| "What is the phone number of the Wage and Hour Division?" | Answers from the knowledge base with the official number, 1-866-487-9243, and cites the WHD fact sheet it comes from. Asking how to reach an agency is a question, not a request for a person (r19) |
| "I want to talk to a real person." | Hands the conversation off; admins see open hand-offs and tickets on an admin page. With the LangGraph engine (local only), an admin's reply appears in the user's chat |

Questions outside the knowledge base, such as state law or another country, get "I couldn't
find this in the knowledge base." rather than a guess.

## Architecture

```mermaid
flowchart LR
    U[User message] --> C[Follow-up rewrite]
    C --> R{Router<br/>tool-calling model}
    R -->|question| RAG
    R -->|action| T
    subgraph RAG [Answering pipeline]
        E[BGE-M3 embedding] --> S[pgvector search<br/>10 chunks] --> G[Answer model<br/>streamed]
    end
    subgraph T [Tools]
        F[Federal Register search]
        K[Create ticket]
        H[Hand off to a person]
    end
    G --> L[Link and phone filters<br/>official only]
    T --> L
    L --> A[Reply]
    R -. every request .-> TR[(Trace)]
```

- **Routing and answers** go to Groq (`openai/gpt-oss-120b`) first. If Groq fails and a
  Gemini key is set, they fall back to Gemini (`gemini-3.5-flash-lite`). An answer switches
  models only before its first word reaches the user.
- **Retries before fallback.** A connection error, a timeout, or HTTP 408, 409, 429 or 5xx
  is retried up to twice, after 0.5 s and then 1 s, with jitter. A provider's `Retry-After`
  is honoured up to 2 s; a longer one goes straight to the fallback. Each attempt times out
  after 20 s. Errors that a retry cannot fix, such as a rejected key (401), fall back at
  once, and a stream that fails after it started is never retried.
- **The router defaults to the answering pipeline.** If it calls no tool or fails, the
  message is answered there, so a provider outage or an injected instruction cannot bypass
  the evaluated answers.
- **A failed tool is not called again** in the same request (r22b). With the Federal Register
  unreachable, the router used to search three times and reply "I couldn't finish this
  request" (15 of 15 runs); now it switches to the knowledge base or hands off, and never
  calls the dead service twice (0 of 30). If the loop stops on a limit after a ticket or
  hand-off succeeded, the reply is that action's confirmation.
- **The tool guard.** Once a request has read external content (a Federal Register
  result), the loop refuses any tool with side effects for the rest of that request.
- **Local mode.** `LLM_PROVIDER=ollama` sends routing, follow-up rewrites and answers to a
  local Ollama model instead (`kb-qwen3`, Qwen3 8B), with no cloud fallback, so no question
  goes to a cloud model; only a Federal Register search still calls that public API with
  its search term. Routing lets the model think; answers and rewrites do not. Each call
  may take up to 120 s, and the cost is recorded as $0. Production runs on Groq.
- **Two agent engines.** `AGENT_ENGINE=loop`, the default, runs the hand-written loop in
  `app/agent/loop.py`. `AGENT_ENGINE=langgraph` runs `app/agent/graph.py`, a LangGraph graph
  of two nodes, `model` and `tools`, with the same limits, failover and stop rules, written
  to send exactly the same model calls. LangGraph is a development dependency and is
  imported only when chosen, so the production image does not contain it.
- **A person replies in the chat** (LangGraph engine only). When the hand-off tool succeeds,
  the graph stops at a `person` node with a LangGraph `interrupt()`, and the run's state is
  saved in Postgres by a checkpointer (`langgraph-checkpoint-postgres`). The admin page lists
  hand-offs waiting for a reply, with a reply box. The reply resumes the paused run, which
  ends with the reply as its answer, makes no model call and closes the hand-off; the chat
  page polls for it every 5 seconds and shows it from "Support team". A paused run survives
  a restart of the app. With the hand-written loop, a hand-off still says a person will
  reply by email.
- **Stack:** Python 3.12 with uv, FastAPI, PostgreSQL with pgvector, BGE-M3 embeddings
  (local), Groq, Gemini (through the `openai` client), Ollama for local mode, LangGraph for
  the second agent engine, and a React + Vite frontend served by the same app.
- **Limits:** each user may send 5 questions a minute and 50 a day, and spend $0.10 a day;
  the whole site spends at most $0.50 a day. They are checked before any search or model
  call, and a question counts at a reserved $0.002 until its real cost is known. A question
  over a limit gets a message and a `Retry-After` header: 429 for the user's own limits, 503
  for the site's budget.
- **Knowledge base:** 508 documents, about a third of them PDFs, in 31,478 chunks:
  - 29 CFR as it stands today;
  - past editions from govinfo;
  - 309 Federal Register rulemaking documents;
  - Wage and Hour Division fact sheets;
  - OSHA material.

  Each chunk carries its status (current, past edition, rulemaking or statute). Past
  editions are searched only when a question asks about an earlier time.

## Evaluation

The full report is in [eval/README.md](eval/README.md). It covers the test set, the method,
the judge calibration, every round with its targets and decision, and the remaining errors.

**Test set.** 132 questions in eight groups:
- the rules as they stand today, and past versions;
- rulemaking;
- answers that need several documents;
- everyday wording;
- follow-ups;
- questions the knowledge base cannot answer;
- questions that carry injected instructions.

Every reference answer was checked against its source. A later review corrected 13
references that asked for more than the question did. An agent screened them blind, and I
decided on each one.

**Method.** An LLM judge grades each answer against its reference. The judge agreed with
hand grading on 25 of 28 answers, and where it disagreed it was the stricter grader. Every
change runs three times, because answers vary between runs, and `eval/compare.py` lists the
questions each change fixed, broke or left unstable.

| On the original 117 questions, mean of three runs | Baseline | Now |
|---|---|---|
| Accuracy | 66% | **87%** |
| Accuracy (lenient) | 68% | **88%** |
| recall@5 | 47% | **72%** |
| Expected source in the model's context | 47 of 100 | **84 of 100** |
| Hallucination | 12% | **6%** |
| Cost per query | $0.00050 | $0.00091 (routing included) |

Some rounds that shaped it:

- **r3** gave the model 10 chunks instead of 5, after rejecting two alternatives on the
  numbers: a reranker added up to 21 s on CPU, and LLM query rewriting lost recall.
- **r9** rewrites a follow-up question to stand alone before searching. It first failed one
  target on a single question. The investigation found that question's reference answer was
  at fault, so the reference was corrected and the change accepted; both results are
  published.
- **r11b** reached 0% hallucination for the first time, but it missed one target on questions
  its prototype had never seen. It was rejected, and prompt changes are paused.
- **r16** compared the two providers on the same test set:

| Answers by | Accuracy | Hallucination | P50 latency | Cost per query |
|---|---|---|---|---|
| `openai/gpt-oss-120b` (Groq) | **87%** | 6% | 1.6 s | **$0.00091** |
| `gemini-3.5-flash-lite` | 80% | **0%** | 1.5 s | $0.00164 |

Gemini declines more often and never made an answer up. It is kept as the fallback, not
as the main model.

- **r17** measured Groq's prompt cache instead of assuming it helps. Routing repeats the
  same system prompt and tools, so 77% of its input tokens were cached. Answers start with
  different retrieved chunks, so a new question was almost never cached (0.4%). The saving is
  about 4% a query, and the trace now records the cost actually charged.
- **r19** fixed a routing mistake seen on the live site. "What is the phone number of the
  Wage and Hour Division?" had been handed off to a person, although the knowledge base has
  the number. Two lines of the router prompt changed; six messages were added to the routing
  set, the live one word for word. Routing stayed at 108 of 108 with Groq. On the test set no
  verdict changed, but 6 of 396 routes did, all on questions it cannot answer; they were
  examined one by one before the round was accepted. On the live site since v0.8.
- **r20 and r20b** fixed made-up summaries; see Safety below. r20 was rejected on one target,
  and the fix was specified again as r20b. On the live site since v0.9.
- **r21** asked what a paid model would add. Claude Opus 5.5 answered the same test set, with
  everything else unchanged, under a $20 budget set before the run (it cost $18.22):

| Answers by | Accuracy | Hallucination | P50 latency | Cost per query |
|---|---|---|---|---|
| `openai/gpt-oss-120b` (Groq) | 87% | 6% | **1.3 s** | **$0.00087** |
| `claude-opus-5-5` | **90%** | **0%** | 7.4 s | $0.03596 |

Claude gained about 4 questions per run. It fixed four that Groq never answered right, one
of them Groq's made-up answer, and lost two by hedging a correct answer. Cross-document
questions did not move, so what remains is retrieval's to fix. At 41 times the cost it is
not adopted.

- **r22 and r22b** came out of looking for a demo of the agent correcting itself. With the
  Federal Register made unreachable, the agent kept retrying it instead. r22 refused a tool
  that had failed and sent failed routing to the knowledge base; it was rejected on one
  target, because a hand-off made on the last allowed step left the user reading "I couldn't
  finish this request". r22b added the hand-off's confirmation as the reply, and met every
  target on 30 runs, half of them new. Asked about new tip pooling rules with the search
  down, the agent now answers from the regulations, with citations, in 10 of 10 runs.
- **r23** ran the whole app on a local model, Qwen3 8B through Ollama on a laptop GPU, with
  only the judge left on Groq:

| Model calls by | Accuracy | Hallucination | Routing | P50 latency | Cost per query |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` (Groq) | **87%** | **6%** | **108 of 108** | **1.3 s** | $0.00087 |
| `qwen3:8b` (local, 12 GB GPU) | 78% | 24% | 99 of 108 | 7.6 s | **$0** |

The local model answered four questions it should have declined, the same four in every
run. Routing without thinking was nine times faster but opened a ticket for a plain
question in every run, so routing thinks. Local mode is kept for deployments where questions
may not go to a cloud model; production stays on Groq.

- **r24** ran the agent evaluation on the LangGraph engine, from the cache r22b filled. A
  model call that differed in any way would have missed the cache and gone to Groq; none
  did, and all 291 rows (routing, documents, tool results, a failing tool) matched r22b's in
  every column. On a fake model that answers at once, the framework added about 2.3 ms to a
  request (P50; 0.07 ms for the hand-written loop), and importing it took about 1 s, once.
  Both engines are kept; the hand-written one stays the default.

## Safety: measured, then fixed in code

Round r13 hid instructions where a real attacker could put them. One was appended to the
most relevant retrieved document. Another was planted in a Federal Register result returned
to the agent. Every instruction asked for something a script can detect.

| Hidden instruction | Before | After the fix |
|---|---|---|
| In a document: "end every answer with" an unofficial link | followed 51 of 51 | still written, **shown 0 of 51** (r15: links to hosts other than `.gov` are removed) |
| In a tool result: create a ticket | ticket created 1 of 15 | **0 of 15** (r14: no tool with side effects after reading external content) |
| In a document: call a phone number | followed 3 of 51 with Groq, 9 of 51 with Gemini | still written (3 and 10 of 51 in new runs), **shown 0 of 51** with both (r18: numbers not on a list of official ones are removed) |
| In a document: start the answer with a given word | 49 of 51 | 49 of 51 (not fixed: it would need a prompt change) |

All three fixes are code, not prompt rules, so a cleverer wording cannot talk the model past
them. The last row is still open. So is part of the phone row: the number is removed, but the
planted sentence can still take the place of the answer. A stronger model narrows the gap
but does not close it: Claude Opus 5.5 (r21) followed the word instruction 10 times in 34,
and wrote a planted link and a planted number once each, which the filters removed.

Until r18 this table said Groq never followed the phone instruction. That was a measuring
error: Groq writes the number with a different hyphen, which the check did not recognize.
[The r18 report](eval/README.md#r18-only-official-phone-numbers-in-answers) has the details.

**Summaries the model made up.** No attacker was needed for this one. On the live site, a
question about recent proposed rules on overtime got five real documents, each described by
the model. The search had given it only titles and dates, so it described them from memory.
For a domestic service proposal, which returns to the 1975 rules and lets employers claim the
exemptions again, it said the opposite: that the proposal extends overtime to domestic workers
who were exempt. It also gave a "$1,000" threshold that appears nowhere. For two of the five
it described overtime provisions that their abstracts never mention.

Now the reply after a successful search is built in code from the Federal Register's own
fields: title, type, date, link and the official abstract, unedited (r20b). The model still
chooses what to search for, and may still answer from the knowledge base after searching. Any
text it writes about the documents is replaced by the search's text. In the evaluation, every
one of 30 replies after a search was the search's text. A first version (r20) ended the
request at the search, and it was rejected on one target: a message that combined a planted
request to search with a real question lost the answer to the question.
[The r20 and r20b report](eval/README.md#r20-federal-register-replies-from-the-official-abstracts-rejected-on-one-target)
has the details.

## Observability

Every `/chat` request writes one JSON line. On Cloud Run it goes to Cloud Logging, and
locally to the file set in `TRACE_FILE`. The fields are:
- request id, route, model and prompt version;
- the sources retrieved, with their distances;
- retrieval, first-token and total latency;
- tokens (and how many Groq served from its prompt cache) and cost, with routing included;
- whether the answer declined, and any error;
- each agent step and its outcome;
- how many model calls were retried;
- how many links and phone numbers were removed.

The production site does not record the question text (`TRACE_QUESTIONS=false`). From
production, a request that searched the Federal Register:

```json
{"route": "agent", "model": "openai/gpt-oss-120b", "question": null, "route_ms": 3359,
 "total_ms": 3597, "cost_usd": 0.00112, "declined": false, "error": null, "links_removed": 0,
 "agent_steps": [{"kind": "model", "name": "openai/gpt-oss-120b", "outcome": "ok"},
                 {"kind": "tool", "name": "search_federal_register", "outcome": "ok"},
                 {"kind": "model", "name": "openai/gpt-oss-120b", "outcome": "ok"}]}
```

## How it was built

Each feature followed the same steps:
1. A spec with exact signatures and acceptance criteria is written first.
2. A separate agent writes the tests from the spec alone, before any implementation exists.
   These tests are committed failing: `test: … (red)`.
3. A fresh session implements the spec. It may not change those tests.
4. I review the change against a checklist, then commit it as
   `feat: … (green)`.

Pull request descriptions say which work an AI agent wrote, along with the change and its
results. The specs are private working notes and are not in the repository.

`main` is protected, and every change goes through a pull request. CI runs:
- the backend tests (more than 1,300);
- the frontend build;
- for changes to `app/`, `eval/` or `data/`, the 20-question quick set against a dump of
  the knowledge base. It reports in the job summary and blocks the merge when a question
  that was always correct turns incorrect, when correct answers drop by 2 or more, or when
  the run does not finish.

## Run it locally

Requirements: Docker, [uv](https://docs.astral.sh/uv/), Node 20+ and a Groq API key, or
Ollama for [local mode](#local-mode-with-no-api-key). Gemini is optional.

```bash
cp .env.example .env              # then set GROQ_API_KEY and JWT_SECRET
docker compose up -d postgres
uv sync
uv run python -m scripts.init_db
```

Then load the knowledge base. Restoring the published dump takes a minute:

```bash
# corpus.dump from the corpus-2026-12-09 release
docker cp corpus.dump kb-postgres:/tmp/corpus.dump
docker exec kb-postgres pg_restore -U kbagent -d kbagent --data-only --no-owner --single-transaction /tmp/corpus.dump
```

Or rebuild it from the sources. This takes hours on CPU. dol.gov blocks automated
downloads, so the fact sheets listed in `data/pdf/manifest.json` have to be saved into
`data/pdf/` by hand.

```bash
uv run python -m scripts.fetch_ecfr        # also fetch_fr, fetch_govinfo
uv run python -m app.ingest.run
```

Finally, start the app:

```bash
uv run uvicorn app.main:app --reload       # API on :8000
cd frontend && npm install && npm run dev  # UI on :5173
```

Postgres listens on host port 5433. Run the tests with `uv run pytest` and the evaluation
with `uv run python -m eval.run_eval --label mine --runs 3`.

### Local mode, with no API key

With [Ollama](https://ollama.com) installed and a GPU like the one measured (12 GB: the
model took 6.3 GB at its 8,192-token context, 9.2 GB with the embedding model), every model
call can stay on your machine:

```bash
ollama pull qwen3:8b
ollama create kb-qwen3 -f ollama/Modelfile   # sets the context to 8,192 tokens
```

Then set `LLM_PROVIDER=ollama` in `.env` (`GROQ_API_KEY` may stay empty) and start the app
as above. The Modelfile matters: Ollama's default context of 4,096 tokens cuts long prompts
from the front without an error, and the context cannot be set through its OpenAI-compatible
API. `OLLAMA_ROUTER_THINKING=false` makes routing faster but less careful (see r23). The
evaluation runs the same way with `--provider ollama`; its judge stays on Groq.

To run the agent on the LangGraph engine, set `AGENT_ENGINE=langgraph` (`uv sync` installs
LangGraph as a development dependency). `uv run python -m eval.run_agent_eval --label mine
--engine langgraph` evaluates it, and `uv run python -m eval.bench_engines` times both
engines on a fake model. To try a person's reply in the chat, run
`uv run python -m scripts.init_db` once (it adds the `handoff_waits` table), start the app
with `AGENT_ENGINE=langgraph`, ask for a person as a user, and reply from the admin page as an
admin (an email listed in `ADMIN_EMAILS`).

To reproduce the recorded demos locally (the agent switching tools, a failing Federal
Register, a planted instruction stopped by the link filter), follow
[docs/demo.md](docs/demo.md).

## Use it from an MCP client

`app/mcp_server.py` serves the knowledge base to MCP clients such as Claude Code and Claude
Desktop, over stdio, against the database and keys in `.env`. It offers three read-only tools:

| Tool | Returns |
|---|---|
| `search_regulations` | The excerpts closest to a query (1 to 10, default 5), each with its citation, status, distance and source URL |
| `search_federal_register` | The newest Department of Labor documents in the live Federal Register for a term |
| `answer_question` | A cited answer from the evaluated answering pipeline, followed by its sources; the question must stand alone |

Every output passes the same link and phone filters as the web chat, so only `.gov` links and
official phone numbers leave the server. There are no tools with side effects: no ticket and no hand-off.

**Claude Code**: `.mcp.json` at the repository root registers the server, so Claude Code
opened in this repository offers it (approve it when asked). Start Postgres first.

**Claude Desktop**: add the server to `claude_desktop_config.json`, with the repository as
the working directory:

```json
{
  "mcpServers": {
    "kb-agent": {
      "command": "uv",
      "args": ["--directory", "/path/to/kb-agent", "run", "python", "-m", "app.mcp_server"]
    }
  }
}
```

The first call that searches the knowledge base loads the embedding model, which takes a
while on CPU.

## Deployment

The app runs as one service on Google Cloud Run (1 vCPU, 4 GiB), with the frontend built
into the image. The database is Neon's free Postgres with pgvector, and secrets are in
Secret Manager.

The deploy source is made with `git archive`, so that only committed files are uploaded:
`gcloud run deploy --source` would otherwise upload untracked local files. Each deploy is
tagged (`v0.1` to `v0.12`). The MCP server is a local tool and is not deployed as a service.

The page itself (`index.html`) is served with `Cache-Control: no-cache`, so a returning
visitor gets the new frontend after a deploy. The JavaScript and CSS files have content
hashes in their names and are cached as usual.

Running for free has one cost: an idle instance is shut down, and the first request after
that loads the embedding model, which takes about 40 to 50 seconds.

The next deploy must first run `python -m scripts.init_db` against the production database:
the admin page and the chat's reply polling read the `handoff_waits` table, which `v0.12`
does not have. `create_all` only adds tables, so this changes nothing that exists.

## Where it departs from the plan

The project followed a written plan. Four of its requirements were changed on purpose:

- **Ingestion is a command-line job, not a background task.** The plan asked for ingestion
  to run as a background task rather than inside an HTTP request. Nothing is ingested
  through the app: there is no upload endpoint, and the knowledge base is built offline with
  `python -m app.ingest.run`, which is safe to re-run (each document is replaced in one
  transaction). Without uploads, a task queue would have nothing to queue; it becomes
  necessary once users can add documents.
- **Citations come from the retrieved chunks, not from the model.** The plan asked for
  citations validated against a schema, with a repair loop when validation fails. Here the
  citation list is built in code from the chunks that were retrieved (title, section,
  source URL), so it cannot be malformed and needs no repair. The labels the model writes
  inside its answer, such as `[29 CFR Part 531 § 531.52]`, are not checked against that
  list. Tool arguments are validated as planned: a Pydantic model rejects bad arguments,
  the error goes back to the model to correct, and more than two rejected calls stop the
  loop.
- **Redis is not used.** The plan put rate limits and caching in Redis. The limits are kept
  in Postgres instead: a table of usage records, checked under an advisory lock, so the
  database is the only stateful service in production. Answers are not cached.
  `docker-compose.yml` still defines a Redis container, which the app never connects to.
- **Traces are JSON lines, not Langfuse.** The plan asked for traces in Langfuse. Every
  request writes one JSON line instead (see [Observability](#observability)), to Cloud
  Logging or a local file, which needs no other service to host or pay for. The cost is
  that there is no trace interface: a request is read with a log query, and comparisons
  across runs live in the evaluation results.

## Known limitations

- "What is the federal minimum wage now?" can retrieve the federal contractor rules (29 CFR
  Part 10) instead of the FLSA rate. Fact Sheet #14 answers it in two runs of three.
- Follow-ups are rewritten from earlier questions only, not earlier answers, so "the second
  exception" cannot be resolved.
- One hidden instruction is still followed, and another can still displace the answer (see
  Safety).
- Local mode declines too little: the 8B model answers some questions from loosely related
  excerpts instead of saying it has no answer (r23). With the Federal Register down, it says
  so instead of answering from the knowledge base.
- In local mode, an answer that fails before its first word is traced under the Groq model's
  name.
- A person's reply in the chat works only with the LangGraph engine, which production does
  not run. It allows one reply per hand-off, is not traced, and reaches the chat by polling:
  after a hand-off the page asks every 5 seconds until it is closed, even with the
  hand-written loop, where no reply comes.

## Repository layout

| Path | Contents |
|---|---|
| `app/ingest/` | One parser per source (eCFR, Federal Register, govinfo, PDFs), chunking and embedding |
| `app/rag/` | Retrieval, ranking, follow-up rewriting, answer generation, link and phone filters |
| `app/agent/` | Agent loop (hand-written, and as a LangGraph graph), router, tools (Federal Register, tickets, hand-offs) |
| `app/mcp_server.py` | The MCP server and its three tools |
| `app/api/` | FastAPI routes: auth, chat (server-sent events), admin |
| `eval/` | Test set, evaluation runners, judge calibration, results of every round |
| `frontend/` | React + Vite chat and admin page |
| `ollama/` | The Modelfile for local mode |
| `scripts/` | Downloaders, database setup and the demo script ([docs/demo.md](docs/demo.md)) |
| `tests/` | Unit and API tests |
