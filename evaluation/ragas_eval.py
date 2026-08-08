"""
RAGAS evaluation harness for the RAG pipeline.

Usage:
    python -m evaluation.ragas_eval

Edit EVAL_SET below with real question/ground_truth pairs drawn from your
ingested papers, then run this script. It exercises the same
`answer_question` pipeline the Streamlit app uses, so results reflect
your actual retrieval + reranking + generation configuration.
"""
from __future__ import annotations

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from rag.chains import answer_question
from rag.memory import ConversationMemory

# Fill in with real examples from your paper set.
EVAL_SET = [
    {
        "question": "What problem does this paper address?",
        "ground_truth": "Replace with the correct reference answer.",
    },
]


def build_eval_dataset() -> Dataset:
    questions, answers, contexts, ground_truths = [], [], [], []

    for item in EVAL_SET:
        memory = ConversationMemory()
        result = answer_question(item["question"], memory)

        questions.append(item["question"])
        answers.append(result["answer"])
        contexts.append([c["title"] for c in result["citations"]])
        ground_truths.append(item["ground_truth"])

    return Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )


def main() -> None:
    dataset = build_eval_dataset()
    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print(results)


if __name__ == "__main__":
    main()
