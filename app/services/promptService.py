from app.services.storageService import SearchMatch


class PromptBuilderService:
    def __init__(self, threshold_score: float):
        self.threshold_score = threshold_score

    def _context_string_builder(self, contexts: list[SearchMatch]) -> str:
        filtered = [c for c in contexts if c.score >= self.threshold_score]
        ordered = sorted(filtered, key=lambda c: c.score) 

        return "\n".join(
            self._to_context_string(content, index)
            for index, content in enumerate(ordered))

    def _to_context_string(self, context: SearchMatch, index: int) -> str:
        return f"""Context {index}:
Source: {context.source}
{f"Page: {context.page}" if context.page != -1 else ""}
Content: {context.text}
"""

    def build_prompt(self, contexts: list[SearchMatch], query: str) -> str:
        context_block = self._context_string_builder(contexts=contexts)

        if not context_block.strip():
            context_block = "(no relevant context found)"

        return f"""You are a helpful assistant.

Answer ONLY using the provided context.

If the answer is not in the context, reply:

"I don't know based on the provided document."

Context:

{context_block}

Question:

{query}

Answer:
"""

    def has_relevant_context(self, contexts: list[SearchMatch]) -> bool:
        """Lets QueryPipeline check before calling the LLM at all."""
        return any(c.score >= self.threshold_score for c in contexts)