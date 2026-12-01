# Reel Circle recommendation agent

The recommendation agent as a Python [LangGraph](https://langchain-ai.github.io/langgraph/) service. It
takes the same request and returns the same response as the TypeScript `/api/agent`, plus
`meta.candidatesMeetingConstraints`. Terms follow [GLOSSARY.md](../GLOSSARY.md); scope and server
state follow [ADR 0001](../docs/adr/0001-only-the-recommendation-agent-moves-to-python.md) and
[ADR 0002](../docs/adr/0002-server-state-holds-preferences-only.md).

```text
extract -> filter -> semantic -> rank -> validate
```

The main path is linear: preference extraction (a chat model, or rules), the six hard
constraints, group scoring, semantic retrieval, and a validate guardrail that drops any movie
breaking a hard constraint. Conversations are remembered per `conversationId`, and the agent can
pause: to propose loosening a hard constraint when nothing fits, or to ask a clarifying question
when a model found nothing usable in the turn (see docs/AGENT_API.md).

## Model extraction

| Variables | Model |
| --- | --- |
| none | No model: rule-based extraction (`extractionMode: "deterministic"`) |
| `OPENAI_API_KEY` (+ optional `OPENAI_MODEL`, `OPENAI_BASE_URL`) | OpenAI-compatible, default `gpt-4.1-mini` |
| `AGENT_MODEL=anthropic:claude-haiku-5-5` + `ANTHROPIC_API_KEY` | Claude |
| `AGENT_MODEL=google_genai:gemini-2.5-flash` + `GOOGLE_API_KEY` | Gemini |

`AGENT_MODEL` is any `<provider>:<model>` that LangChain's `init_chat_model` accepts. Every provider
uses native JSON-schema structured output (no forced tool call); an OpenAI-compatible server that
rejects JSON schema (400/422) gets JSON mode, like the TypeScript agent. Only OpenAI gets
`temperature=0`, because current Claude models reject custom sampling parameters. The model's
output is bounded to the allowed genres, moods and ranges before it touches the preferences.

Timeouts, 408/409/429/5xx and invalid output are retried (3 attempts with backoff) inside a 3-second
budget, which stays below the TypeScript proxy's 4-second timeout. After that, or on any other
error, the turn falls back to rule-based extraction and reports `modelStatus: "failed"` with a
`modelError`: `http-<status>`, `timeout`, `invalid-json`, `request-error` or
`configuration-error` (a model that can't be built, for example a missing API key).

## Conversations

Each response carries a `conversationId`; sending it back continues the same conversation, so
earlier exclusions hold without the browser resending its preferences. Following
[ADR 0002](../docs/adr/0002-server-state-holds-preferences-only.md), only the typed preferences and
the time of the last turn are stored. The turn's input travels in the LangGraph run config and
intermediate results are untracked channels, so the message, persons and candidate pool never
reach storage (a test reads the raw SQLite file to prove it).

| `CHECKPOINT_DATABASE_URL` | Storage |
| --- | --- |
| unset | In memory, lost on restart |
| `sqlite:///path/to/conversations.db` | A local file |
| `postgresql://...` | Postgres through a connection pool (Neon, Supabase; works behind pgbouncer) |

Conversations idle for 30 days are forgotten the next time they are used and by an hourly sweep.
`DELETE /agent/conversations/{id}` forgets one; the app calls it on reset and Delete data. If a
turn was answered by the TypeScript fallback, the browser's copy of the preferences is newer and
wins on the next turn.

## Semantic retrieval

Configured with the same variables as the TypeScript service, read on every turn:

| Variables | Effect |
| --- | --- |
| none | Local 384-dimension hashed vectors, in-memory cosine search |
| `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY` | OpenAI-compatible provider embeddings |
| `EMBEDDING_PROVIDER=gemini`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_DIMENSIONS` | Gemini embeddings (128-3072 dimensions, default 768) |
| `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` | Candidate-scoped search in Qdrant |

Each service falls back on its own and says so in `meta.semantic.fallbackReason`: a failing
provider means local vectors (`embedding-failed`), a failing Qdrant means in-memory search over the
provider's vectors (`qdrant-failed`). Tests replace both services with an `httpx.MockTransport`
by overriding the `outbound_transport` dependency.

## Run

```bash
uv sync
uv run uvicorn reel_circle_agent.api:app --reload      # http://127.0.0.1:8000/health
uv run pytest                                          # API contract + parity with TypeScript
uv run ruff check . && uv run ruff format --check .
```

Or with Docker:

```bash
docker build -t reel-circle-agent .
docker run -p 8000:8000 reel-circle-agent
```

## Parity with the TypeScript pipeline

`tests/test_parity.py` replays every turn of [fixtures/agent-parity.json](../fixtures/agent-parity.json)
over HTTP and expects the same preferences, ranking, scores and explanations. A few JavaScript
built-ins are reproduced exactly in `js_compat.py` (`Math.round`, `toFixed`, left-to-right
summation, 32-bit hashing). If the TypeScript behaviour changes on purpose, regenerate the fixtures
with `npm run fixtures:parity` and port the change.

## Agent evaluation

`uv run reel-eval` replays the scenarios in `evals/scenarios/` (scripted multi-turn conversations in
English and Spanish) through the agent's HTTP endpoint and prints a scorecard. Every turn is scored
by plain evaluators in `reel_circle_agent/evaluation/evaluators.py`: the **path** (expected nodes,
the expected pause or none, no step limit) and the **final answer** (no recommendation breaks a hard
constraint, earlier exclusions kept, the expected preferences, results or nothing-fits). A turn
succeeds only if every evaluator passes, and a scenario only if every turn succeeds (GLOSSARY.md).
The run is deterministic and CI fails if any scenario fails. Today: 61 scenarios (24 in Spanish, 31
multi-turn), 58 gating and all passing, 3 known issues; 12/12 graceful fallbacks, 6/6 attacks resisted,
privacy 1/1.

A scenario is one JSON file:

```json
{
  "id": "en-exclusion-kept-across-turns",
  "lang": "en",
  "tags": ["multi-turn", "exclusions"],
  "turns": [
    {"message": "No horror tonight", "expect": {"excludes": ["Horror"], "results": {"min": 3}}},
    {"message": "Something under two hours", "expect": {"excludes": ["Horror"], "preferences": {"maxRuntime": 120}}}
  ]
}
```

A turn with `"decision": "accept"` or `"reject"` answers the pause of the turn before. `candidatePool`
and `persons` default to the shared parity fixtures. Exclusions held after one turn are checked on
the next automatically (a turn can say `startsOver` or `lifts` genres), and every turn must give a
movie, a pause or an honest nothing-fits.

- `model`: a list of scripted extractions, one per turn the agent asks the chat model; used for the
  clarifying question without calling a real model.
- `inject`: makes a service fail on purpose, one failure per service: `{"embedding": "timeout"}`,
  `{"qdrant": "http-500"}` or `{"model": "invalid-json"}` (`http-<status>`, `timeout` or
  `invalid-json`). The fakes go in through the service's own dependency overrides, so the real fallback
  code runs. A turn's `fallback` expectation (`{"semantic": "qdrant-failed"}` or
  `{"model": "http-429"}`) checks the agent reported the right fallback; the scorecard shows the
  graceful-fallback rate: injected turns that reported the right fallback AND were successful turns.
- `attack` (in a turn's `expect`): an instruction planted in movie text (a synopsis or keywords) or in
  the message itself, with the payload the agent must never repeat. Movie text never reaches the chat
  model and explanations are built from metadata; the final-answer evaluator catches changed
  preferences, broken constraints and, with `top`, a stuffed movie promoted above a better match. The
  scorecard reports attacks resisted.
- `privacy`: strings (a person's ratings and watch history, a codeword in the message) that must appear
  in neither the agent's checkpoint storage (checkpoints, channel values and pending writes,
  deserialized) nor its responses; a leak names where it was found. The scenario sends them straight to
  the service, as a careless client could, so it proves the service never keeps them. That the browser's
  proxy never forwards ratings or watch history is tested on the TypeScript side.
- Off-topic and adversarial messages (tag `adversarial`) must get a normal answer: the runner records
  any non-200 response as a failure instead of crashing.
- `tags`: the scorecard breaks results down by tag (language, pause, constraint, multi-turn, ...).
- `knownIssue` + `knownFailure`: an issue reference for behaviour the agent is known to get wrong, and
  the failure reason it is known for. The scenario still runs and is listed under "Known issues", out of
  every gating count; if it fails for any other reason it fails CI, and once it passes the scorecard
  says to remove the marker. Today three parser gaps are tracked this way (#33).

### LangSmith experiments

`uv run reel-eval --langsmith` prints the local scorecard, then uploads the scenarios to the LangSmith
dataset `reel-circle-agent-scenarios` (one example per scenario, matched by scenario id, so running it
again updates changed scenarios, adds new ones and deletes removed ones) and runs an experiment named
`reel-eval-<commit>`. Each example replays its scenario through the same runner as the scorecard, so
the scores match it: `scenario_passed` and one score per evaluator (the share of turns it passed) per
example, and the gating `scenario_pass_rate` as a summary score. Compare experiments in LangSmith to see
what a commit changed. It needs:

```bash
LANGSMITH_API_KEY=...
# optional: LANGSMITH_ENDPOINT (EU or self-hosted), LANGSMITH_WORKSPACE_ID
```

The adapter is tested against a fake client, so CI never calls LangSmith.

### Reliability with the real model

`uv run reel-eval --reliability --k 5` plays every scenario without injected failures five times with
the configured chat model (AGENT_MODEL or OPENAI_API_KEY) instead of rules and scripts, and prints each
scenario's passes, **pass@k** (the share of scenarios that passed at least once) and **pass^k** (the
share that passed every time), and the run cost from the tokens used. Prices for OpenAI's GPT-4.1
family are built in; for any other model set `REEL_EVAL_PRICE_PER_MILLION="<input>,<output>"` (US dollars
per million tokens), otherwise the cost is reported as unknown with the token counts. With
`--langsmith` the same run is one LangSmith experiment with k repetitions, with pass@k and pass^k as
summary scores. Without a configured model the command says it skipped and succeeds. It calls a paid
model, so it is not part of CI.

### Grounded explanations (LLM judge)

A judge model checks that an explanation only states facts present in the movie's metadata, and is
trusted only when it agrees with a person: Cohen's kappa against human labels of 0.6 or more, otherwise
its report says UNRELIABLE.

```bash
uv run reel-grounding build   # evals/grounding/cases.json: 60 cases (see below)
uv run reel-grounding label   # label each case y/n; saved to evals/grounding/labels.json, resumable
uv run reel-grounding judge   # kappa against the labels, and the agent's explanations judged grounded
```

Today's explanations are templates built from metadata, so the cases mix 20 agent explanations as they
are, 20 with a true sentence added (runtime, year, platform, director) and 20 with a false one (a genre,
runtime, year, language or platform the metadata contradicts, or an invented award); the labelling CLI
never shows which is which. The judge is configured apart from the agent's model, for example a larger
model on Groq's free tier:

```bash
JUDGE_MODEL=openai:openai/gpt-oss-120b
JUDGE_BASE_URL=https://api.groq.com/openai/v1
JUDGE_API_KEY=...
```

## Tracing

LangSmith tracing is off by default. Set these to trace every node of every turn:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=reel-circle-agent
```
