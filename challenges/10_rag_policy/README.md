# 10 · RAG over the returns policy

**Stub:** `src/returns_agent/lc/rag.py` · **Data:** `src/returns_agent/policy/returns_policy.md` · **Tests:** `uv run pytest challenges/10_rag_policy -v` · **Needs:** nothing

## Why this matters here

Customers ask "can I return a gift card?" or "who pays customs?" The answers are in a policy
document, not in the orders database, and pasting the whole policy into every prompt is
costly and gets worse as the policy grows. Retrieval-augmented generation fetches only the
relevant sections and makes the model answer from them **with citations**. It is the most
common LLM interview topic after agents.

## Learn first

- Docs → LangChain → **Retrieval** / RAG: documents, text splitters, embeddings, vector
  stores, retrievers.
- `MarkdownHeaderTextSplitter` (structure-aware) then `RecursiveCharacterTextSplitter`
  (size-bounded). Why split by structure first?
- `InMemoryVectorStore.from_documents(docs, embeddings)` and `.as_retriever(search_type=..., search_kwargs=...)`:
  "similarity", "mmr", "similarity_score_threshold".
- The tests use `KeywordEmbeddings` from `_support/fakes.py`, a hashed bag of words. Read it:
  it finds shared words but not synonyms, which shows what real embeddings add.

## Your task

All functions in the stub. Note `test_hit_rate_measures_the_retriever`: one question is
expected to be missed. Find out why before moving on.

## Done when

All tests pass, and you can explain why "can I return a gift card" misses with these
embeddings and three ways to fix it.

<details><summary>Hints</summary>

- `MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title"), ("##", "section")])`
  puts the headings in metadata and (by default) strips them from the text.
- `splitter.split_documents(docs)` keeps the metadata on every chunk.
- Score thresholds and InMemoryVectorStore: run it, read the traceback, read
  `_select_relevance_score_fn` in `langchain_core/vectorstores/base.py`. A three-line
  subclass fixes it.
- Short-circuit with a plain function (`RunnableLambda`) when nothing is retrieved.
</details>

## Stretch goals

- Give `search_policy` to the agent from challenge 04 as a fourth tool (agentic RAG) and
  compare it with the fixed chain (2-step RAG). Which answers "return my shirt, and how long
  does the refund take?" better?
- Try a real embedding model (OpenAI-compatible via OpenRouter, or a local
  `sentence-transformers` model) and measure `hit_rate` on 15 questions you write.
- Add hybrid search: BM25 keyword scores combined with vector scores (reciprocal rank fusion).
- Contextual chunk headers: prepend "Returns policy > Items that cannot be returned:" to each
  chunk before embedding. Does the gift card question hit now?

## Interview questions

<details><summary>1. How do you choose a chunking strategy?</summary>

Follow the document's structure first (headings, sections, paragraphs), so each chunk is
about one thing and carries metadata (section, source, date). Then bound the size so a chunk
fits the embedding model and several fit the prompt, with a small overlap. Too big and the
embedding is diluted (as with the gift card here). Too small and answers lose context. Tune
on a retrieval eval set, and consider parent-document retrieval (search small chunks, return
the bigger parent).
</details>

<details><summary>2. How do you evaluate a RAG system?</summary>

Separate retrieval from generation. Retrieval: hit rate or recall@k, MRR, nDCG on a labelled
set of question → relevant chunks. Generation: faithfulness or groundedness (is every claim
supported by the retrieved context?), answer relevance and correctness against references,
with an LLM judge calibrated on human labels. Also check citation precision. Track latency
and cost, and run it in CI on every change to chunking, embeddings, prompts or the model.
</details>

<details><summary>3. What do you do when retrieval finds nothing relevant?</summary>

Don't call the model with an empty context and hope for the best: it will answer from its
training data, which is wrong for *your* policy. Use a score threshold, and below it return
a fixed "I don't know" or escalate to a human or a broader search. Log these queries: they
show gaps in your documents.
</details>

<details><summary>4. The model cites a source that wasn't retrieved. Now what?</summary>

Treat citations as claims to verify: keep only ids or sections that were actually in the
context (as `build_policy_qa_chain` does), and consider rejecting or regenerating the answer
when a claim has no valid citation. Structured output with citation ids from a closed list
makes this easier.
</details>

<details><summary>5. Agentic RAG vs a fixed retrieve-then-generate chain?</summary>

A fixed chain is predictable, cheap (one retrieval, one model call) and easy to evaluate.
It suits FAQ-style questions. Agentic RAG lets the model decide when and what to search, and
reformulate or search several times. It suits multi-part or conversational questions and
mixing documents with tools, at the cost of latency, cost and less predictable behaviour.
</details>
