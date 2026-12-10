"""Challenge 10: RAG over the returns policy. Run: uv run pytest challenges/10_rag_policy -v"""

import pytest
from _support.fakes import KeywordEmbeddings, ScriptedChatModel, structured

from returns_agent.lc.rag import (
    NO_ANSWER,
    PolicyAnswer,
    build_policy_qa_chain,
    build_retriever,
    hit_rate,
    load_policy_documents,
    make_policy_search_tool,
)


@pytest.fixture(scope="module")
def docs():  # type: ignore[no-untyped-def]
    return load_policy_documents()


@pytest.fixture
def retriever(docs):  # type: ignore[no-untyped-def]
    return build_retriever(docs, KeywordEmbeddings())


# --- loading and chunking -----------------------------------------------------------


def test_chunks_are_small_and_know_their_section(docs) -> None:  # type: ignore[no-untyped-def]
    assert len(docs) >= 8
    assert all(len(d.page_content) <= 400 for d in docs), "respect chunk_size"
    sections = {d.metadata["section"] for d in docs}
    assert {"Refunds", "Exchanges", "Damaged or wrong items", "Return windows"} <= sections
    assert all(d.metadata["source"] == "returns_policy.md" for d in docs)


def test_headers_are_metadata_not_repeated_body_text(docs) -> None:  # type: ignore[no-untyped-def]
    refunds = next(d for d in docs if d.metadata["section"] == "Refunds")
    assert not refunds.page_content.startswith("## "), "split on markdown headers first, so each chunk is one section"


# --- retrieval ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "section"),
    [
        ("how many business days until my refund is issued", "Refunds"),
        ("my item arrived damaged what do I do", "Damaged or wrong items"),
        ("who pays customs duties on international returns", "International orders"),
        ("can I exchange for a different size", "Exchanges"),
    ],
)
def test_the_best_match_is_the_right_section(retriever, question: str, section: str) -> None:  # type: ignore[no-untyped-def]
    assert retriever.invoke(question)[0].metadata["section"] == section


def test_unrelated_questions_retrieve_nothing(retriever) -> None:  # type: ignore[no-untyped-def]
    assert retriever.invoke("what is the capital of France") == [], "use a similarity score threshold"


def test_at_most_k_documents(docs) -> None:  # type: ignore[no-untyped-def]
    assert len(build_retriever(docs, KeywordEmbeddings(), k=1).invoke("refund refund refund")) == 1


# --- the tool and the chain ------------------------------------------------------------


def test_search_tool_cites_sections(retriever) -> None:  # type: ignore[no-untyped-def]
    search = make_policy_search_tool(retriever)

    assert search.name == "search_policy"
    out = search.invoke({"query": "is the prepaid shipping label free"})
    assert "[Return shipping]" in out


def test_qa_chain_answers_from_the_retrieved_context(retriever) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(
        script=[structured("PolicyAnswer", answer="Within 5 business days of inspection.", citations=["Refunds"])]
    )

    answer = build_policy_qa_chain(model, retriever).invoke({"question": "how many business days until my refund is issued"})

    assert answer == PolicyAnswer(answer="Within 5 business days of inspection.", citations=["Refunds"])
    prompt = " ".join(m.text for m in model.calls[0])
    assert "5 business days" in prompt, "the retrieved policy text must be in the prompt"
    assert "how many business days" in model.calls[0][-1].text


def test_made_up_citations_are_dropped(retriever) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(
        script=[structured("PolicyAnswer", answer="5 days.", citations=["Refunds", "Secret VIP policy"])]
    )

    answer = build_policy_qa_chain(model, retriever).invoke({"question": "how many business days until my refund is issued"})

    assert answer.citations == ["Refunds"], "only cite sections that were actually retrieved"


def test_no_context_means_no_model_call_and_no_made_up_answer(retriever) -> None:  # type: ignore[no-untyped-def]
    model = ScriptedChatModel(script=[])

    answer = build_policy_qa_chain(model, retriever).invoke({"question": "what is the capital of France"})

    assert model.calls == []
    assert answer == PolicyAnswer(answer=NO_ANSWER, citations=[])


# --- measuring retrieval ---------------------------------------------------------------


def test_hit_rate_measures_the_retriever(retriever) -> None:  # type: ignore[no-untyped-def]
    cases = [
        ("how many business days until my refund is issued", "Refunds"),
        ("my item arrived damaged what do I do", "Damaged or wrong items"),
        ("who pays customs duties on international returns", "International orders"),
        ("how long is the return window for electronics", "Return windows"),
        ("is the prepaid shipping label free", "Return shipping"),
        ("can I return a gift card", "Items that cannot be returned"),  # keyword embeddings miss this one
    ]

    assert hit_rate(retriever, cases) == pytest.approx(5 / 6)
    assert hit_rate(retriever, []) == 0.0
