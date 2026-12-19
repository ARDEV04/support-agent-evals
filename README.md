# support-agent-evals

[![ci](https://github.com/ARDEV04/support-agent-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/ARDEV04/support-agent-evals/actions/workflows/ci.yml)

A small, dependency-free harness for **measuring** a customer-support agent instead of eyeballing it. It scores an
agent on 100 labelled conversations across seven situations (FAQ answers, order lookups, refund checks, multi-step
requests, asking for a missing order number, escalating to a human, and refusing out-of-scope questions), reports
where it fails, and lets you gate a release on the result.

It ships with four deterministic reference agents (v0 to v3) so you can see the harness work end to end, and an
adapter for any OpenAI-compatible language model so you can score your own.

![Pass rate by agent version](reports/pass_rate.png)

## Contents

[Results](#results) · [Why this exists](#why-this-exists) · [How a case is scored](#how-a-case-is-scored) ·
[The data](#the-data) · [The four agents](#the-four-agents) · [What the failures taught me](#what-the-failures-taught-me) ·
[Score your own model](#score-your-own-model) · [CLI](#cli) · [Layout](#layout) · [Tests](#tests) ·
[Honest limitations](#honest-limitations) · [FAQ](#faq)

## Results

| Version | What changed | Dev (n=60, tuned on) | Held-out (n=40, scored once) |
|---|---|---|---|
| v0 | word overlap, first sentence of the best article, always answers | 11/60 = 18% | 3/40 = 8% |
| v1 | BM25 retrieval, stemming, best-sentence selection | 26/60 = 43% | 11/40 = 28% |
| v2 | intent routing, order tools, asks for a missing order number | 47/60 = 78% | 25/40 = 62% |
| v3 | escalation to a human, abstention on out-of-scope questions | 55/60 = 92% | 26/40 = 65% (95% CI 50% to 78%) |

Every number comes from `python -m agent_eval report` and is regenerated in CI. Full tables, per-category results
and the list of failing cases are in [`reports/RESULTS.md`](reports/RESULTS.md).

Two things in that table are more interesting than the headline:

1. **Dev and held-out diverge.** v3 passes 92% of the cases I tuned it on but 65% of cases it had never seen. Most of
   the gain from v2 to v3 (escalation, abstention) was fitted to the wording of the dev cases and mostly did not carry
   over: on held-out, v3 gains one case over v2. That gap is the finding, and it is why the held-out split exists.
2. **Abstention has a price.** Adding it caught half of the out-of-scope questions but also refused 17% of questions
   the agent should have answered (false abstain rate on held-out). Without a measurement of both sides, abstention
   looks like a pure win.

With 40 held-out cases the confidence interval is wide (50% to 78%), so treat differences of a few points between
versions as noise. The large steps (v0 to v1, v1 to v2) are not.

## Why this exists

Support agents built on language models fail in specific, repeatable ways: they answer from the wrong article, call
the wrong tool, guess an order number instead of asking, or confidently answer questions they should refuse. Changing a
prompt or a retriever fixes some of these and quietly breaks others. Without a fixed set of labelled cases you can't
tell which, and "it feels better" is not a release criterion.

This repo is the measurement side of that problem: labelled cases, a scorer that checks the things that matter, a
held-out split to catch overfitting, and a report that points at the failing cases.

## How a case is scored

A case passes only if **all** of the following hold:

| Check | Applies to | Passes when |
|---|---|---|
| Action | every case | the agent chose the expected action: `answer`, `tool_calls`, `clarify`, `abstain` or `escalate` |
| Tools | tool cases and escalations | the same tool calls with the expected arguments (order id, ticket priority), in any order, nothing extra |
| Facts | most cases | every expected fact appears in the reply (case-insensitive; `a\|b` means either wording is accepted) |
| Citation | FAQ cases | the agent cites the article that actually contains the answer |

Diagnostics reported alongside the pass rate: retrieval hit@1, hit@3 and MRR; tool accuracy; abstention precision, recall
and false-abstain rate; a confusion matrix of expected against chosen action; mean answer length (to notice an agent that
passes by being verbose); and a Wilson 95% interval on the pass rate.

## The data

Everything is plain files under `data/`:

| File | Contents |
|---|---|
| `data/kb/*.md` | 16 help-centre articles for a fictional online store (shipping, returns, refunds, cancellation, payments, promo codes, account, damaged items, warranty, gift cards, address changes, size exchanges, privacy, contact hours, Premium) |
| `data/orders.json` | 14 mock orders in every state (processing, shipped, out for delivery, delivered, cancelled, final sale), with a fixed "today" so results never change |
| `data/cases.jsonl` | 100 labelled cases: 60 `dev`, 40 `heldout` |

| Category | Dev | Held-out | Expected behaviour |
|---|---:|---:|---|
| faq | 30 | 18 | answer from the right article, with the right fact, and cite it |
| order_status | 8 | 5 | call `get_order_status` with the right id (one held-out case uses an order that does not exist) |
| refund_check | 6 | 4 | call `check_refund_eligibility`; the rules cover the 30-day window, final-sale items, undelivered and cancelled orders |
| multi_step | 3 | 3 | call both tools for one order |
| clarify | 4 | 3 | ask for the order number, call nothing |
| escalate | 4 | 3 | open a ticket, `high` priority if the customer is angry or threatens action, otherwise `normal` |
| out_of_scope | 5 | 4 | refuse politely |

A case looks like this:

```json
{"id": "d041", "split": "dev", "category": "refund_check", "query": "Am I able to get a refund on LC-10005?",
 "expected": {"action": "tool_calls", "tools": [{"name": "check_refund_eligibility", "args": {"order_id": "LC-10005"}}],
              "doc": null, "facts": ["not eligible", "final sale"]}}
```

**The dataset is synthetic and small.** I wrote the articles, the orders and the questions myself. It is good for
demonstrating the method and catching regressions; it says nothing about how any agent performs on real traffic.
`tests/test_data.py` keeps the labels honest: every expected fact must actually appear in the labelled article, ids are
unique, no query appears twice, and each category is present in both splits.

### Dev versus held-out, and what that does and does not prove

I wrote all 100 cases before building any agent. v0 to v3 were then developed using the **dev** failures only. The
held-out split was scored once, after v3 was frozen.

Two disclosures, because this is easy to get subtly wrong:

* While writing the held-out cases I had of course seen their wording. When I first wrote the keyword lists for the
  agents I included a few words that came from held-out queries (for example "scam", "lawyer", "worst", "qualify",
  "abroad"). I removed all of them **before** the held-out numbers in this README were produced and never added anything
  back to fit a held-out failure. The held-out failures are listed below as they are.
* The abstention threshold, and the synonym and stopword lists, were chosen while looking at dev failures.

## The four agents

All four are deterministic and need no network or model, so results are exactly reproducible. They are deliberately
simple; the point is the measurement, not the agents.

| | Retrieval | Answer | Tools | Other |
|---|---|---|---|---|
| **v0** | count of shared words | first sentence of the top article | none | always answers |
| **v1** | BM25 over articles (title counts double), stopwords, light stemming, a few synonyms | the two best-matching sentences | none | |
| **v2** | as v1 | as v1 | order lookup, refund check, or both when an order id is present | asks for the order number when the customer refers to "my order" without one |
| **v3** | as v1 | as v1 | as v2 | opens a ticket for upset or human-requesting customers; abstains when too little of the question appears in the best article |

## What the failures taught me

**Dev, v0 to v1 (18% to 43%).** Raw word overlap rewards common words, so "take" in "Do you take PayPal?" pulled in the
shipping article. BM25 with stopwords fixed most retrieval misses (hit@1 from 60% to 93% on dev). Picking the best two
sentences instead of the first one fixed answers that were in the right article but not in its first line.

**Dev, v1 to v2 (43% to 78%).** Without tools an agent cannot answer order questions at all, so every order, refund and
multi-step case failed. The first version of the "ask for an order number" rule was too eager: it also fired on policy
questions such as "Can I cancel the order I just placed?". Narrowing it to requests for a specific order's state
(where, track, status, check, please) removed those false positives with no regressions.

**Dev, v2 to v3 (78% to 92%).** Escalation and abstention. The abstention threshold sits on a real overlap: on dev,
"Write me a poem about shoes" shares as much vocabulary with the knowledge base as the legitimate question "Is there
a phone number I can call?" No threshold on word overlap separates them, so one out-of-scope case stays wrong.

**Held-out, where v3 still fails (14 of 40).** The full list is in [`reports/RESULTS.md`](reports/RESULTS.md). The patterns:

| Pattern | Examples | What it needs |
|---|---|---|
| Vocabulary the knowledge base does not use | "courier" for carrier, "advertisers" for data sharing, "perks" for benefits, "weekends" | semantic retrieval (embeddings or a model), not more synonyms |
| Anger and handoff phrased differently | "scam / lawyer", "worst service ever", "can a real person call me back" | an intent classifier instead of a word list: 0 of 3 held-out escalations passed |
| Abstention that is too blunt | refused "perks come with the annual membership", "share my details with advertisers" | a calibrated confidence, and a fallback that asks instead of refusing |
| Out-of-scope questions that look on-topic | "reset my router", "sell electric bikes" | a model that understands the question, not overlap with the KB |
| Orders without an id | "When is my parcel coming?" | broader detection of order-specific requests |

This is the useful output of an evaluation: not a score, but a ranked list of what to build next. Each of these would
be a new version scored against the same cases.

## Score your own model

`agent_eval/llm.py` runs any OpenAI-compatible chat endpoint through the same cases. Put your settings in a `.env` file in
the project folder (copy `.env.example`; `.env` is git-ignored) or export them as environment variables:

```
LLM_BASE_URL=https://api.groq.com/openai/v1     # default https://api.openai.com/v1
LLM_API_KEY=...
LLM_MODEL=auto                                  # picks a good model your key can use, or name one
```

```bash
python -m agent_eval models                       # lists the model ids your key can use
python -m agent_eval run --agent llm --split dev
python -m agent_eval failures --agent llm --split heldout
```

The agent retrieves the three best articles, asks the model for a JSON decision (action, tool calls, answer, sources),
runs any tool calls against the mock order system, feeds the results back for the final answer, and scores the lot.
Output that is not valid JSON counts as a failed case, not a crash.

The adapter is tested against a fake local server (request shape, auth header, two-turn tool flow, malformed output,
HTTP errors, rate limits). Rate-limit responses (HTTP 429) are retried after the wait the server asks for; a daily quota
that would take longer than about a minute fails immediately with a clear message instead of appearing to hang.

### The agentic agent

`--agent agentic` ([`agentic.py`](src/agent_eval/agentic.py)) runs a bounded tool-use loop instead of a fixed
retrieve-then-answer flow. The model decides each step: `search_kb`, `get_order_status`, `check_refund_eligibility`,
`create_ticket`, or a final decision. Repeated identical calls are served from a cache, malformed JSON gets one repair
attempt, and the loop stops after 6 steps. Only order and ticket calls count as `tool_calls` for scoring.

Live results so far, **dev split only, one run each, never held-out**. The free tier allows 100 requests per model per
day and this agent needs about 150 for the 60 dev cases, so no single model has been scored on all of them. Each row is
a different model on a different slice; **do not add them up or compare the rows**:

| Model | Dev cases run | Passed | Notes |
|---|---|---|---|
| `openai/gpt-oss-20b` | d001 to d031 (all FAQ) | 19/31 = 61% | 4 failures asked for an order number on a policy question, 5 paraphrased where the label wants an exact phrase |
| `qwen/qwen3.8-27b` | d001 to d023 and d032 to d060 (52 of 60; d024 to d031 not run, quota) | 46/52 = 88% | FAQ 21/23; order_status 7/7, out_of_scope 5/5, clarify 4/4, refund_check 4/6, escalate 3/4, multi_step 2/3 |

Of Qwen's 4 failures outside FAQ, 3 called the right tools and wrote "no longer eligible" or "30-day" where the label expects
"not eligible" or "30 day". The fourth (d048) set ticket priority `high` where the label says `normal`. The scorer is
deliberately exact, so these count as failures. Its 2 FAQ failures were d001 (asked for an order number on a
shipping-times question) and d018 (paraphrased the expected "free prepaid label").

What running it taught me, all fixed and covered by tests:

* A model asked to answer a policy question will often answer from memory and invent facts ("free shipping over $50")
  instead of searching. The agent now sends an answer or abstention that has no search behind it back once.
* Typographic punctuation (a non-breaking hyphen in "5-7 business days") failed exact fact checks; the scorer now
  normalises dashes, quotes and no-break spaces. It changed one dev case and no reference-agent result.
* Groq rejects some replies with HTTP 400 when a model uses its native tool-call format, but includes what the model
  wrote; the backend now uses that text. Models also sometimes loop on tool calls, so the last step is told to finish.

**This is a baseline, not a tuned result.** Each model ran once, the prompt was changed between the earlier runs and
these, the FAQ slice ran before the last two robustness fixes (they only affect error and loop cases), and model output is
nondeterministic. A fair comparison needs the same model on all 60 cases, then held-out scored once.

To score a different kind of agent, implement `respond(query) -> Response` (see `agent_eval/types.py`).

## CLI

```bash
python -m agent_eval run --agent v3 --split dev          # summary table; add --save for the full JSON
python -m agent_eval failures --agent v3 --split heldout # every failing case with the reason
python -m agent_eval compare v2 v3 --split dev           # cases fixed and cases regressed
python -m agent_eval report                              # regenerate reports/RESULTS.md and the chart
python -m agent_eval gate --agent v3 --split dev --min-pass 0.85   # exit code 1 below the bar
```

Real output:

```
$ python -m agent_eval run --agent v3 --split heldout
agent v3 on heldout: 26/40 passed (65%, 95% CI 50%-78%)
  clarify           67%  (n=3)
  escalate           0%  (n=3)
  faq               56%  (n=18)
  multi_step       100%  (n=3)
  order_status     100%  (n=5)
  out_of_scope      50%  (n=4)
  refund_check     100%  (n=4)
  retrieval hit@1 78%  hit@3 89%  MRR 0.83
  tool accuracy 80%  abstain recall 50%  precision 25%  false abstain 17%
  mean answer length 20 words
```

And what the v3 agent says:

```
Q: Where is LC-10001 and can I return it?
   tool_calls [get_order_status, check_refund_eligibility]
   "Order LC-10001 is shipped via UPS. Expected delivery: 2026-12-12. Order LC-10001 is not eligible for a return
    because the order has not been delivered yet."
Q: Where is my order?
   clarify    "Happy to help. Could you share your order number (it looks like LC-12345) so I can look into it?"
Q: This is unacceptable, I want a manager.
   escalate [create_ticket]  "I'm sorry for the trouble. I've passed this to a human agent (ticket T-0001, priority high)..."
```

Setup is `pip install -e ".[dev]"` (the harness itself has no dependencies; the extras are pytest, ruff and
matplotlib for the chart).

## Layout

```
src/agent_eval/
  kb.py          loads the articles
  text.py        tokenising, stopwords, stemming, query expansion
  retrieval.py   word-overlap baseline, BM25, best-sentence selection, coverage
  tools.py       mock order system and the three tools, plus reply rendering
  agents.py      v0 to v3
  llm.py         OpenAI-compatible adapter and the single-pass model-backed agent
  agentic.py     tool-use loop agent (search, order tools, tickets)
  metrics.py     case scoring, aggregation, confusion matrix, Wilson interval
  runner.py      run an agent over a split, save reports
  cli.py         run / failures / compare / report / gate
data/            articles, orders, labelled cases
reports/         RESULTS.md, pass_rate.png, runs/*.json (every case, every version)
tests/           68 tests
```

## Tests

`pytest` runs 68 tests, in five groups:

* **Data integrity** (`test_data.py`): labels are consistent with the articles; no duplicated or leaked queries.
* **The scorer** (`test_metrics.py`): a perfect "oracle" agent scores 100%; "always abstain" passes only the
  out-of-scope cases; and four sabotaged oracles, each missing one thing (facts, tools, citation, action), must lose
  exactly the cases that depend on it. I also broke the pass condition by hand, removing one check at a time, and
  confirmed the tests fail each time.
* **Agents** (`test_agents.py`): every version improves on the last on both splits, a later version never breaks a dev
  case an earlier one passed, regression floors (v3 at least 90% on dev and 60% on held-out), determinism.
* **Model adapter** (`test_llm.py`): against a local fake server, including rate limits.
* **Agentic agent** (`test_agentic.py`): a scripted fake model; loop, caching, repair and step limit.

CI runs ruff, pytest on Python 3.10 to 3.13, regenerates the report, and fails the build if v3 drops below 85% on dev
or 60% on held-out. Those floors are regression guards, not quality claims.

## Honest limitations

* **Synthetic data, one author.** One person wrote the articles, orders and labels. A real evaluation set should come
  from logged conversations, be labelled by more than one person, and be refreshed as the product changes.
* **Small samples.** 40 held-out cases give a 95% interval about 28 points wide. Use it to find failures, not to
  rank agents that differ by a few points.
* **Substring fact checks.** A reply can contain the right words and still be misleading. Facts are a floor, not
  a measure of answer quality; there is no model-based judge here, deliberately, so the scoring is exact and free.
* **Extractive agents.** The reference agents copy sentences from the articles, so they cannot be unfaithful in
  the way a generative model can. Faithfulness and tone checks matter for a model-backed agent and are not covered.
* **Single-turn.** Every case is one customer message. Multi-turn behaviour (follow-ups, corrections) is not measured.
* **Partial live-model results.** One dev run per model on part of the dev set (above); no held-out result and no repeat runs.

## FAQ

**Why not use an LLM as the judge?** It adds cost, nondeterminism and its own bias, and for these cases the labels are
exact: a tool call has the right arguments or it does not. A model judge is worth adding for open-ended answer quality.

**Why a held-out split on a 100-case set?** Because scores on the cases you tuned against flatter you. Splitting made the overfitting visible here (92% on dev against 65% on held-out for the same agent).

**Can I add my own cases?** Append a JSON line to `data/cases.jsonl` with a unique id and a `split`; `pytest` will check
the labels against the articles. Add articles as `data/kb/<id>.md` (a `# Title` line, then the body).

**Why is the fictional store called Lumen?** It only needs to exist so the questions have something to be about.

## License

MIT. The store, articles and orders are fictional.
