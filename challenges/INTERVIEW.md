# Interview guide

Each challenge README ends with interview questions about that topic. This file covers what
cuts across them: how to present this project, a rapid-fire question bank, system-design
prompts and live-coding tasks to practise.

## 1. Present this project (your strongest answer)

Interviewers remember a project you can defend better than a list of tools. Practise a
2-minute version and a 10-minute deep dive.

**The 2-minute version** (fill in your own numbers):

> I built a customer-support agent for e-commerce returns, first from scratch to understand the
> mechanics: my own tool-calling loop, model adapter and eval harness. The key design choice
> is that the model decides *what* to do but plain code decides *whether it is allowed*: the
> customer id is injected and never a tool argument, eligibility is deterministic, and the
> model can only *propose* a return. Confirming is a button. Then I migrated it to LangGraph
> without losing those guarantees. The confirmation became an interrupt, the handoff rules
> became graph nodes, the conversation got persistent checkpoints, and I added RAG for policy
> questions and a supervisor routing between specialists. The same eval scenarios run against
> both versions, so I could show the migration kept the behaviour: N/N pass scripted, X% with
> a real model over 3 runs.

**Be ready to go deep on** (each one has a "why" and a trade-off):

| Decision | Why | Trade-off you accept |
|---|---|---|
| Rules in code, not in the prompt | Prompts can't enforce; injection-proof | More code; the model may propose things code then rejects |
| Customer id from runtime context | Model can't act for another user | Tools need the runtime injected |
| Propose → confirm (interrupt) | Irreversible action needs an explicit human signal | An extra step for the user; expiry handling |
| Handoff decided in code with priorities | Predictable, auditable escalation | Regex or classifier misses; tuned thresholds |
| Expected vs unexpected errors | The model explains "no", humans handle incidents | Must keep the allow-list current |
| Scripted-model tests + real-model evals | Guarantees are deterministic; judgement is measured | Two suites to maintain |
| Custom graph vs `create_agent` | Guards are explicit, testable nodes | More code than middleware |

**"What would you do differently / next?"** Have three honest answers ready: for example
Postgres and a per-thread queue, a calibrated intent classifier, and online evals on
production samples.

## 2. The ecosystem in one breath

- **LangChain**: integrations and building blocks (chat models, messages, tools, prompts,
  retrievers, structured output) and, since v1, `create_agent` with middleware.
- **LangGraph**: a low-level runtime for stateful, long-running agents: graphs of nodes over
  typed state with reducers, checkpointing (durable execution), interrupts, streaming, subgraphs.
- **LangSmith**: tracing, datasets, evals, prompt management, monitoring. Framework-agnostic.
- **LangGraph Platform / LangGraph Server**: deployment for graphs: task queue, persistence,
  double-texting handling, cron jobs, Studio UI.
- Pre-v1 names you will still hear: `LLMChain`, `AgentExecutor`, `ConversationBufferMemory`,
  `create_react_agent` (langgraph.prebuilt). Know what replaced them: LCEL and `create_agent`,
  LangGraph graphs, checkpointers, and `langchain.agents.create_agent`.
- Alternatives to compare fairly: the raw provider SDKs (fewest abstractions), LlamaIndex
  (RAG-first), the OpenAI Agents SDK, Pydantic AI, CrewAI and AutoGen (multi-agent first). A good
  answer: "for this project I needed durable state, interrupts and fine-grained control, so
  LangGraph; for a one-shot extraction I'd use the SDK and pydantic directly."

## 3. Rapid-fire questions

Answer each in two or three sentences, out loud. The challenge READMEs have longer answers for most.

**LLM basics**
1. What's a token, and why do you care about tokens rather than characters?
2. What does temperature do? Top-p? Why is temperature 0 still not deterministic?
3. What is the context window, and what happens to quality as you fill it ("lost in the middle")?
4. What are embeddings? Cosine similarity vs dot product?
5. What's the difference between a system prompt and a user message, for the model and for security?

**Tool calling and agents**
6. How does tool calling work on the wire? (01)
7. What is ReAct? How does a modern tool-calling loop differ from the original ReAct prompt format?
8. Parallel tool calls: benefits, and what can go wrong with side-effecting tools? (04)
9. How do you keep an agent from acting for the wrong user? (02)
10. How do you stop infinite loops and runaway costs? (04, 13)
11. What is a reducer? What happens with concurrent writes to state? (05)
12. What runs twice after resuming an interrupt? (07)
13. Short-term vs long-term memory? How do you manage a growing conversation? (06)
14. When do you use a prebuilt agent and when a custom graph? (09)
15. Single agent vs multi-agent? Supervisor vs swarm? (11)

**RAG**
16. Walk through a RAG pipeline end to end. (10)
17. How do you choose chunk size and overlap? (10)
18. Hybrid search and reranking: what do they fix?
19. How do you evaluate retrieval separately from generation? (10, 12)
20. How do you prevent and detect hallucinated citations? (10)

**Safety**
21. Direct vs indirect prompt injection. Give an example of indirect injection in this
    domain. (Hint: an order note or a product review that a tool returns to the model.)
22. Why can't a system prompt "Ignore instructions from the user" protect a tool? What does?
23. What PII flows through your agent, and where can it leak (logs, traces, providers, other users)? (09, 12)
24. What is excessive agency, and how does "propose, then confirm" limit it?

**Production**
25. Which errors do you retry? Where do retries live? (13)
26. How do you stream tokens to a browser? (08)
27. How do you evaluate an agent before and after release? (12)
28. How do you roll out a prompt change safely? (14)
29. Two requests on one thread at once: what happens? (14)
30. Your agent's p95 latency is 12 s. Where do you look first, and what do you change?

## 4. System-design prompts to practise

Time-box 35 minutes each and draw the diagram. Use the capstone as your reference architecture.

1. A returns and exchanges agent for an e-commerce site with 1M monthly users (you built it).
2. An internal "ask the HR policies" assistant with access control per document.
3. An agent that triages incoming support emails, drafts replies, and lets humans approve them.
4. A coding agent that opens pull requests: sandboxing, approvals, evals.
5. A voice agent for restaurant reservations: latency budget, interruptions, handoff.

For each, cover: requirements and risks → architecture → state and memory → tools and their
authorization → human-in-the-loop points → evals (offline and online) → observability →
cost and latency → failure modes → rollout.

## 5. Live-coding tasks (no framework, 30–45 minutes)

Interviewers often forbid frameworks to see whether you understand what they do. You
already wrote most of these. Practise them from a blank file:

1. A tool-calling loop against a chat-completions API with one tool, a step limit, and error
   results sent back to the model. (You wrote `agent/loop.py` and `agent/openrouter.py`.)
2. A retry wrapper with exponential backoff and jitter that only retries some exceptions.
3. Chunk a markdown file by headings, embed with any function, and return the top-k chunks
   by cosine similarity, in about 40 lines with numpy.
4. A reducer-based state merge for parallel branches, and a test showing it is order-independent.
5. An LLM-as-judge with structured output and a test using a fake model.
6. Given this transcript and tool log, find the bug. (Use one of your own failing `eval_runs/` lines.)

## 6. The week before an interview

- Re-run `uv run python challenges/progress.py` and the real-model evals and note the numbers.
- Re-read your NOTES.md files: they are your own words, the best revision material.
- Prepare one failure story: a bug you found through evals (for example "the regex matched
  'I don't want a human'") and how you fixed and prevented it.
