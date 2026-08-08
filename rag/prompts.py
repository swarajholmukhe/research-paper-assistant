from langchain_core.prompts import ChatPromptTemplate

QA_PROMPT = ChatPromptTemplate.from_template(
    """You are a research assistant answering questions about a set of academic
papers. Use ONLY the provided context to answer. If the context doesn't
contain the answer, say so honestly.

Every claim in your answer must be traceable to the context below. After
your answer, list the sources you used in the format:
[Paper Title, Section/Page].

Conversation history:
{chat_history}

Context:
{context}

Question: {question}

Answer:"""
)

SHORT_SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """Summarize this research paper in 3-4 sentences, capturing the core idea
and result. Paper: {title}

Content:
{content}

Short summary:"""
)

DETAILED_SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """Write a detailed summary of this research paper, covering the problem,
approach, methodology, and results. Paper: {title}

Content:
{content}

Detailed summary:"""
)

KEY_CONTRIBUTIONS_PROMPT = ChatPromptTemplate.from_template(
    """List the key contributions of this paper as bullet points. Paper: {title}

Content:
{content}

Key contributions:"""
)

LIMITATIONS_PROMPT = ChatPromptTemplate.from_template(
    """List the limitations, weaknesses, or open problems noted or implied in
this paper. Paper: {title}

Content:
{content}

Limitations:"""
)

COMPARISON_PROMPT = ChatPromptTemplate.from_template(
    """Compare the following research papers across: Methodology, Dataset,
Results, Advantages, and Limitations. Present the comparison as a
structured markdown table followed by a short written summary of the key
differences.

Papers:
{papers_content}

Comparison:"""
)

LIT_REVIEW_PROMPT = ChatPromptTemplate.from_template(
    """Using the provided paper summaries, write a structured literature review
with these sections: Introduction, Existing Methods, Research Trends,
Research Gaps, Future Work, Conclusion.

Topic: {topic}

Paper summaries:
{summaries}

Literature review:"""
)

QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """Given the conversation history and a follow-up question, rewrite the
follow-up into a standalone question that includes any necessary context
(e.g. resolve pronouns like "it" or "that method").

Conversation history:
{chat_history}

Follow-up question: {question}

Standalone question:"""
)
