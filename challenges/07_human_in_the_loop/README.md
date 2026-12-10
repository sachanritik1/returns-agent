# 07 · Human-in-the-loop: the Confirm button as an interrupt

**Stub:** `src/returns_agent/lc/graph/confirm.py` · **Tests:** `uv run pytest challenges/07_human_in_the_loop -v` · **Needs:** 04, 06

## Why this matters here

"Confirmation is a button, not a tool" is the best decision in the original design. With
LangGraph the button becomes a first-class pause: the graph stops at `interrupt(payload)`,
the checkpointer saves everything, and the customer's click resumes the run with
`Command(resume=...)`. It is the same idea as before, but the framework now owns waiting
and resuming, possibly days later and possibly on another server.

## Learn first

- Docs → LangGraph → **Interrupts** (and the human-in-the-loop pages).
- `interrupt(value)` raises inside the node, the graph saves and returns
  `{"__interrupt__": [Interrupt(value=...)]}`. `graph.invoke(Command(resume=x), config)`
  makes `interrupt(...)` return `x`.
- **The crucial detail: on resume, the interrupted node runs again from its first line.**
  Anything before `interrupt()` runs twice. Side effects must go after the interrupt, in a
  previous node, or be idempotent.
- Interrupts need a checkpointer and a thread id. The payload must be serialisable.

## Your task

`build_confirm_graph`, `pending_confirmation` and `resume`. Read the stub's docstring. The
tests use a spy `ReturnsService` that counts proposals and confirmations.

## Done when

All tests pass, including `test_resuming_does_not_redo_the_work_before_the_pause`. Before
you make it pass, try putting `interrupt()` *inside* the `propose_return` tool and watch
that test fail. Write down why.

<details><summary>Hints</summary>

- Route from the agent node: tool calls → tools; no tool calls and a pending proposal →
  `await_confirmation`; otherwise END.
- The proposal's summary and expiry are in propose_return's ToolMessage (JSON).
- `graph.get_state(config).interrupts` lists the pending interrupts.
- `ProposalExpiredError` and `ProposalNotFoundError` come from `returns/errors.py`.
</details>

## Stretch goals

- Let the customer edit the proposal before confirming (resume with
  `{"confirmed": true, "skus": [...]}`). What must you re-check, and where?
- Compare with `HumanInTheLoopMiddleware` (challenge 09): it pauses *before a tool runs*,
  with approve/edit/reject decisions. Would it fit this domain better or worse? Why did the
  original design make confirm a button and not a tool at all?
- Make the proposal expiry visible: what happens if the customer resumes after 16 minutes?
  (You already handle it. Now show it in the API's response.)

## Interview questions

<details><summary>1. How do you implement human approval in an agent?</summary>

Pause the run at a well-defined point with a serialisable description of the action
(`interrupt(payload)`), persist the state (checkpointer), and show the payload to the human
through your UI. Resume the same thread with their decision (`Command(resume=...)`). The
action itself runs in code after approval, never as something the model can trigger. Handle
timeout or expiry, rejection, edits, and double clicks (idempotency).
</details>

<details><summary>2. What runs twice when you resume an interrupt, and how do you protect against it?</summary>

The whole node that called `interrupt()` re-executes from the top, with `interrupt()` now
returning the resume value. Everything before it in that node runs again: API calls,
database writes, LLM calls. Protect against this by keeping the node before the interrupt
pure, moving side effects to an earlier node (which has already checkpointed), or making
them idempotent with keys. Several interrupts in one node are matched by order, so never
make their number or order conditional.
</details>

<details><summary>3. Why should "yes, confirm" typed in the chat not confirm the return?</summary>

Because then the model decides whether an irreversible action happens, and anything that
can influence the model (a prompt injection in an order note, a confused paraphrase, a
hallucination) could trigger it. A button click is an authenticated, explicit, structured
signal from the right user about a specific proposal id. Text is ambiguous and spoofable.
</details>

<details><summary>4. An interrupt is pending and the user sends a new message instead. What happens?</summary>

In LangGraph a new input starts a new run from START on that thread. The pending interrupt
does not get the text. Your graph must handle that: here the agent answers, and since the
proposal is still pending the run ends at the same confirmation step again. Alternatively
you could cancel the pending proposal. Decide on purpose, and test it.
</details>
