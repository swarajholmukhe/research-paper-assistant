"""
Lightweight conversation memory + query rewriting so follow-up questions
like "How is it different from ViT?" resolve correctly after a prior turn
about "Swin Transformer".
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rag.prompts import QUERY_REWRITE_PROMPT


@dataclass
class ConversationMemory:
    turns: list[dict] = field(default_factory=list)  # [{"role": ..., "content": ...}]
    max_turns: int = 6

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})
        self.turns = self.turns[-self.max_turns :]

    def as_text(self) -> str:
        if not self.turns:
            return "(no previous conversation)"
        return "\n".join(f"{t['role'].upper()}: {t['content']}" for t in self.turns)

    def clear(self) -> None:
        self.turns = []


def rewrite_query_if_followup(question: str, memory: ConversationMemory, llm) -> str:
    """Resolve pronouns/references in a follow-up using the LLM + history."""
    if not memory.turns:
        return question

    from langchain_core.output_parsers import StrOutputParser

    chain = QUERY_REWRITE_PROMPT | llm | StrOutputParser()
    try:
        rewritten = chain.invoke({"chat_history": memory.as_text(), "question": question})
        return rewritten.strip() or question
    except Exception:
        return question
