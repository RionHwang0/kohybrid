"""LangChain integration.

    pip install "kohybrid[langchain]"

    from kohybrid import HybridStore
    from kohybrid.langchain import KohybridRetriever

    store = HybridStore(conn, "docs", dimensions=1536, embed=embeddings.embed_documents,
                        embed_query=embeddings.embed_query)
    retriever = KohybridRetriever(store=store, k=5)
    retriever.add_documents(documents)
    retriever.invoke("대한민국에서 제일 높은 산")

``embeddings`` can be any LangChain ``Embeddings`` object; pass its
``embed_documents`` and ``embed_query`` methods to :class:`HybridStore`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "kohybrid.langchain needs langchain-core; install it with: pip install 'kohybrid[langchain]'"
    ) from exc

from pydantic import ConfigDict

from .store import HybridStore, SearchResult


def result_to_document(result: SearchResult) -> Document:
    """Convert a :class:`SearchResult` to a LangChain ``Document``.

    Scores and per-retriever ranks are added to the metadata under
    ``kohybrid_score``, ``kohybrid_vector_rank`` and ``kohybrid_keyword_rank``.
    """
    metadata = dict(result.metadata)
    metadata["kohybrid_score"] = result.score
    metadata["kohybrid_vector_rank"] = result.vector_rank
    metadata["kohybrid_keyword_rank"] = result.keyword_rank
    return Document(id=result.id, page_content=result.content, metadata=metadata)


class KohybridRetriever(BaseRetriever):
    """LangChain retriever backed by :class:`kohybrid.HybridStore`.

    Attributes:
        store: The store to search.
        k: Number of documents to return.
        mode: ``"hybrid"`` (default), ``"keyword"`` or ``"vector"``.
        filter: Metadata that every result must contain.
        search_kwargs: Extra keyword arguments for :meth:`HybridStore.search`
            (``candidates``, ``rrf_k``, ``vector_weight``, ``keyword_weight``,
            ``match``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: HybridStore
    k: int = 4
    mode: str = "hybrid"
    filter: Optional[Dict[str, Any]] = None
    search_kwargs: Dict[str, Any] = {}

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> List[Document]:
        options = {**self.search_kwargs, **kwargs}
        k = options.pop("k", self.k)
        mode = options.pop("mode", self.mode)
        metadata_filter = options.pop("filter", self.filter)
        results = self.store.search(query, k=k, mode=mode, filter=metadata_filter, **options)
        return [result_to_document(r) for r in results]

    def add_documents(self, documents: Sequence[Document], ids: Optional[Sequence[str]] = None) -> List[str]:
        """Add LangChain documents to the store and return their ids.

        Ids come from ``ids`` if given, otherwise from each document's ``id``
        when set, otherwise new UUIDs are generated.
        """
        documents = list(documents)
        if ids is None and documents and all(d.id for d in documents):
            ids = [d.id for d in documents]
        return self.store.add(
            [d.page_content for d in documents],
            metadatas=[d.metadata for d in documents],
            ids=ids,
        )
