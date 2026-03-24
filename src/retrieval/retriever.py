"""
Document retrieval system.

@author: Kevin Lundeen
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid=190380
@version: 3.1.0+w26
"""

import logging
from pathlib import Path
from typing import Optional

from retrieval.embeddings import DocumentEmbedder
from retrieval.hybrid import BM25Searcher, HybridSearcher
from retrieval.loader import DocumentChunker, DocumentLoader
from retrieval.reranker import CrossEncoderReranker
from retrieval.store import VectorStore

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """
    Initialize retriever with optional advanced features.

    Args:
        chunk_size: Maximum characters per chunk
        overlap: Overlap between chunks
        enable_reranking: Enable cross-encoder reranking
        enable_hybrid: Enable hybrid search (BM25 + semantic)
    """

    def __init__(
        self,
        chunk_size: int = 300,
        overlap: int = 30,
        enable_reranking: bool = True,
        enable_hybrid: bool = True,
    ):
        """Initialize retriever with default components."""
        chunker = DocumentChunker(chunk_size=chunk_size, overlap=overlap)
        self.loader = DocumentLoader(chunker=chunker)
        self.store = VectorStore(DocumentEmbedder())

        # Optional component reranker
        self.reranker: Optional[CrossEncoderReranker] = None
        if enable_reranking:
            self.reranker = CrossEncoderReranker()

        # Optional component hybrid search
        self.bm25_searcher: Optional[BM25Searcher] = None
        self.hybrid_searcher: Optional[HybridSearcher] = None
        self.use_hybrid: bool = enable_hybrid
        if self.use_hybrid:
            self.bm25_searcher = BM25Searcher()
            self.hybrid_searcher = HybridSearcher(bm25_searcher=self.bm25_searcher)

        self._indexed = False

    def index_documents(self, directory: str):
        """
        Load and index documents from a directory.

        Args:
            directory: Path to the directory containing documents

        Returns:
            Number of documents indexed
        """
        before = self.document_count
        try:
            documents = self.loader.load_documents(directory)
            self.store.add_documents(documents)

            # Store documents for BM25 if hybrid search is enabled
            if self.use_hybrid and self.bm25_searcher:
                self.bm25_searcher.index_documents(documents)

            self._indexed = True
            count = self.document_count - before
            logger.info("Indexed %d chunks from '%s'", count, directory)
            return count
        except Exception as e:
            logger.error("Failed to index documents from '%s': %s", directory, e)
            raise

    def index_file(self, filepath: str) -> int:
        """
        Load and index a single PDF or TXT file.

        Args:
            filepath: Path to the file to index

        Returns:
            Number of chunks indexed
        """
        path = Path(filepath)
        before = self.document_count

        try:
            if path.suffix.lower() == ".pdf":
                documents = self.loader._load_pdf_file(path)
            elif path.suffix.lower() == ".txt":
                documents = self.loader._load_text_file(path)
            else:
                raise ValueError(f"Unsupported file type: {path.suffix}")

            if not documents:
                logger.warning("No content extracted from '%s'", filepath)
                return 0

            self.store.add_documents(documents)

            if self.use_hybrid and self.bm25_searcher:
                self.bm25_searcher.index_documents(documents)

            self._indexed = True
            count = self.document_count - before
            logger.info("Indexed %d chunks from '%s'", count, filepath)
            return count
        except Exception as e:
            logger.error("Failed to index file '%s': %s", filepath, e)
            raise

    def search(
        self,
        query: str,
        n_results: int = 5,
        use_reranking: Optional[bool] = None,
        use_hybrid: Optional[bool] = None,
    ) -> list[dict]:
        """
        Search for documents relevant to the query.

        Args:
            query: Search query text
            n_results: Number of results to return
            use_reranking: Disable cross-encoder reranking by setting to False
            use_hybrid: Disable hybrid search by setting to False
        Returns:
            List of result dicts with document information
        """
        if not self._indexed:
            raise ValueError("No documents indexed. Call index_documents() first.")

        # Determine which features to use
        apply_reranking = use_reranking is not False and self.reranker is not None
        apply_hybrid = use_hybrid is not False and self.hybrid_searcher is not None

        # Get initial semantic search results
        initial_k = max(20, n_results) if apply_reranking else n_results
        try:
            semantic_results = self.store.search(query, n_results=initial_k)
        except Exception as e:
            logger.error("Vector store search failed for query %r: %s", query, e)
            raise

        # Apply fast hybrid search if enabled
        if apply_hybrid and self.hybrid_searcher:
            try:
                results = self.hybrid_searcher.search(query, semantic_results, n_results=n_results)
            except Exception as e:
                logger.warning("Hybrid search failed, falling back to semantic: %s", e)
                results = semantic_results

        else:
            results = semantic_results

        # Apply slower reranking if enabled once we have the best candidates
        if apply_reranking and self.reranker:
            try:
                results = self.reranker.rerank(query, results, top_k=n_results)
            except Exception as e:
                logger.warning("Reranking failed, using unreranked results: %s", e)
                results = results[:n_results]
        else:
            results = results[:n_results]

        return results

    @property
    def document_count(self) -> int:
        """Return the number of indexed documents."""
        return self.store.count()
