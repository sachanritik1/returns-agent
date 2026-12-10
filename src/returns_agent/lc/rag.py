"""Challenge 10: retrieval-augmented generation over the returns policy.

The policy text is in src/returns_agent/policy/returns_policy.md.
Read challenges/10_rag_policy/README.md first.
Tests: uv run pytest challenges/10_rag_policy -v
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

POLICY_PATH = Path(__file__).resolve().parents[1] / "policy" / "returns_policy.md"

NO_ANSWER = "I couldn't find that in our returns policy, so I'll connect you with a colleague who can help."


class PolicyAnswer(BaseModel):
    """An answer to a policy question. (Provided: this is the contract.)"""

    answer: str = Field(description="The answer for the customer, in one or two sentences")
    citations: list[str] = Field(description="The policy sections the answer is based on")


def load_policy_documents(
    path: Path = POLICY_PATH, chunk_size: int = 400, chunk_overlap: int = 40
) -> list[Document]:
    """Split the policy into chunks of at most chunk_size characters.

    Split on the markdown headers first, so each chunk belongs to one section and carries it as
    metadata["section"] (the "## ..." heading text), then split long sections further.
    Also set metadata["source"] to the file name.
    """
    raise NotImplementedError("Challenge 10")


def build_retriever(
    docs: Sequence[Document], embeddings: Embeddings, k: int = 3, min_score: float = 0.2
) -> BaseRetriever:
    """An in-memory vector store retriever: at most k documents, none below min_score.

    Heads-up: score-threshold search needs the store to know how to turn its scores into
    relevance scores. Find out what InMemoryVectorStore does there (read its source).
    """
    raise NotImplementedError("Challenge 10")


def make_policy_search_tool(retriever: BaseRetriever) -> BaseTool:
    """A tool named "search_policy" that returns the matching chunks, each starting with [section]."""
    raise NotImplementedError("Challenge 10")


def build_policy_qa_chain(model: BaseChatModel, retriever: BaseRetriever) -> Runnable[dict[str, Any], PolicyAnswer]:
    """{"question": str} -> PolicyAnswer.

    - Retrieve, then put the chunks (with their [section]) and the question in the prompt, and
      ask for a PolicyAnswer with structured output.
    - Nothing retrieved: return PolicyAnswer(answer=NO_ANSWER, citations=[]) WITHOUT calling the model.
    - Drop citations of sections that were not retrieved: models invent sources.
    """
    raise NotImplementedError("Challenge 10")


def hit_rate(retriever: BaseRetriever, cases: Sequence[tuple[str, str]]) -> float:
    """Share of (question, expected_section) cases where the expected section is retrieved. 0.0 if no cases."""
    raise NotImplementedError("Challenge 10")
