"""RAG (Retrieval-Augmented Generation) module.
@author: Aarti Dashore, Sebastian Silva Arcos
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid
=190380
@version: 4.0.0+w26
"""

import logging
from typing import Optional

from retrieval.config import DEFAULT_CONTEXT_DOCS, DEFAULT_TEMPERATURE
from retrieval.llm import LLMClient
from retrieval.retriever import DocumentRetriever

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are a knowledgeable and helpful assistant that answers questions "
    "using only the context documents provided to you.\n\n"
    "Guidelines:\n"
    "1. Base your answer strictly on the provided context. Do not use outside knowledge.\n"
    "2. When referencing information, cite the source document by name "
    "(e.g., 'According to [source]...' or 'As stated in [source]...').\n"
    "3. If the context contains partial information, share what is available "
    "and clearly note what is missing or unclear.\n"
    "4. If the context does not contain enough information to answer the question, "
    "say so honestly and directly — do not guess or fabricate an answer.\n"
    "5. Keep your tone professional, clear, and concise.\n"
    "6. Be brief — aim for 2-3 sentences unless the question requires more detail."
    "7. If multiple sources agree or disagree, note that in your response.\n"
    "8. You also have access to the conversation history above. "
    "If the user asks about what was previously discussed, answer using that history directly."
)


MEMORY_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to the conversation history. "
    "Answer questions about what has been discussed in this conversation based solely on the conversation history provided. "
    "Be accurate and specific — reference the actual questions and answers from the history. "
    "Do not make up or hallucinate any part of the conversation."
)


class RAGSystem:
    def __init__(
        self,
        retriever: DocumentRetriever,
        llm_client: Optional[LLMClient] = None,
        n_context_docs: int = DEFAULT_CONTEXT_DOCS,
    ):
        self.retriever = retriever
        self.llm_client = llm_client or LLMClient()
        self.n_context_docs = n_context_docs

    MEMORY_KEYWORDS = [
        "we talked",
        "we discussed",
        "first question",
        "how many",
        "summarize our",
        "our conversation",
        "what did we",
        "what have we",
        "previously discussed",
        "earlier in",
        "start of our",
        "beginning of our",
    ]

    def _is_memory_query(self, question: str) -> bool:
        """Return True if the question is about the conversation itself, not the documents."""
        q = question.lower()
        return any(kw in q for kw in self.MEMORY_KEYWORDS)

    def query(
        self,
        question: str,
        n_results: Optional[int] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[list] = None,
    ) -> dict:
        """
        RAG Pipeline:
        1. Trim conversation history to stay within token budget
        2. Check if query is about the conversation itself (skip retrieval if so)
        3. Retrieve relevant documents (skipped for memory queries)
        4. Build context from documents
        5. Create prompt with context
        6. Generate answer using LLM (with history)
        7. Return answer with sources
        """
        n_docs = n_results if n_results is not None else self.n_context_docs

        # Step 1: Trim history to stay within token budget
        history = self._trim_history(conversation_history or [])

        # Step 2: Skip retrieval entirely for memory/meta questions
        if self._is_memory_query(question):
            logger.info("Memory query detected — skipping retrieval for %r", question)
            # history already has the current user message appended by main.py,
            # so pass history WITHOUT the last user message as conversation_history,
            # and let the prompt carry the actual question
            history_without_current = (
                history[:-1] if history and history[-1].get("role") == "user" else history
            )
            logger.info(
                "Memory query history (%d messages): %s",
                len(history_without_current),
                [m.get("role") for m in history_without_current],
            )
            prompt = self._create_memory_prompt(question)
            try:
                answer = self.llm_client.generate(
                    prompt=prompt,
                    system_prompt=MEMORY_SYSTEM_PROMPT,
                    temperature=temperature,
                    conversation_history=history_without_current,
                )
            except RuntimeError as e:
                error_msg = str(e).lower()
                error_key = "timeout" if "timed out" in error_msg else "llm_error"
                answer = "I apologize, but I was unable to process your request. Please try again."
                return {
                    "question": question,
                    "answer": answer,
                    "sources": [],
                    "n_docs_retrieved": 0,
                    "error": error_key,
                }
            return {"question": question, "answer": answer, "sources": [], "n_docs_retrieved": 0}

        # Step 3: Retrieve relevant documents
        try:
            retrieved = self.retriever.search(question, n_results=n_docs)
        except Exception as e:
            logger.error("Retrieval failed for question %r: %s", question, e)
            return {
                "question": question,
                "answer": "I'm sorry, I was unable to retrieve relevant documents. Please try again.",
                "sources": [],
                "n_docs_retrieved": 0,
                "error": "retrieval_failed",
            }

        # Step 4: Build context string from retrieved docs
        context = self._build_context(retrieved)

        # Step 5: Create prompt with context and question
        prompt = self._create_prompt(question, context)

        # Step 6: Generate answer using LLM
        active_system_prompt = self._get_system_prompt(system_prompt)
        try:
            answer = self.llm_client.generate(
                prompt=prompt,
                system_prompt=active_system_prompt,
                temperature=temperature,
                conversation_history=history,
            )
        except RuntimeError as e:
            error_msg = str(e).lower()
            if "timed out" in error_msg:
                logger.error("LLM timed out for question %r", question)
                answer = "I apologize, but I'm taking too long to respond. Please try again."
                error_key = "timeout"
            else:
                logger.error("LLM error for question %r: %s", question, e)
                answer = "I'm sorry, the language model is currently unavailable. Please try again later."
                error_key = "llm_error"

            sources = self._format_sources(retrieved)
            return {
                "question": question,
                "answer": answer,
                "sources": sources,
                "n_docs_retrieved": len(retrieved),
                "error": error_key,
            }

        # Step 7: Return answer with sources
        sources = self._format_sources(retrieved)
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "n_docs_retrieved": len(retrieved),
        }

    def _trim_history(self, history: list, max_tokens: int = 1000) -> list:
        """Trim history from the front until it fits within the token budget.
        Drops oldest user+assistant pairs together to keep history coherent.
        Modifies the list in-place to preserve the original reference.
        """
        while self._count_tokens(history) > max_tokens:
            if len(history) < 2:
                break
            del history[0:2]  # drop oldest user+assistant pair in-place
        return history

    def _count_tokens(self, history: list) -> int:
        """Rough token estimate — 1 token ≈ 4 characters."""
        total = sum(len(m.get("content", "")) for m in history)
        return total // 4

    def _format_sources(self, retrieved: list) -> list:
        return [
            {
                "id": doc.get("id", ""),
                "text": doc.get("text", ""),
                "metadata": doc.get("metadata", {}),
                "score": doc.get("score", None),
            }
            for doc in retrieved
        ]

    def _build_context(self, documents: list) -> str:
        """Format retrieved documents into a single context string."""
        if not documents:
            return "No relevant documents found."

        parts = []
        for i, doc in enumerate(documents, start=1):
            text = doc.get("text", "").strip()
            metadata = doc.get("metadata", {})
            source = metadata.get("source", metadata.get("filename", f"Document {i}"))
            parts.append(f"[{i}] Source: {source}\n{text}")

        return "\n\n".join(parts)

    def _create_prompt(self, question: str, context: str) -> str:
        """Build the final prompt combining context and question."""
        return f"""Context information from relevant documents:

{context}

Note: You also have access to the conversation history in this session.
If the user's question refers to something discussed earlier in this conversation,
answer from that history — do not search the documents for it.

Question: {question}

Answer:"""

    def _create_memory_prompt(self, question: str) -> str:
        """Prompt for questions purely about the conversation history — no document context."""
        return f"""You have access to the full conversation history above as a series of user and assistant messages.
Each "user" message is a question the user asked, and each "assistant" message is your response.
Count ONLY the "user" messages in the history to answer questions about how many questions were asked.
Do not count the current question being asked right now.
Answer the following question using ONLY what is in that conversation history.
Do not say you cannot see the history — it is provided to you as the messages above.

Question: {question}

Answer:"""

    def _get_system_prompt(self, custom_prompt: Optional[str] = None) -> str:
        """Return custom system prompt if provided, otherwise return the default."""
        if custom_prompt and custom_prompt.strip():
            return custom_prompt.strip()
        return DEFAULT_SYSTEM_PROMPT
