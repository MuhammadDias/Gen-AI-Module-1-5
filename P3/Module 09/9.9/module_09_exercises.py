from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from typing import Any


def _parse_json_list(text: str, expected_length: int | None = None) -> list[str]:
    cleaned = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        cleaned = match.group(1)
    value = json.loads(cleaned)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("The model response must be a JSON list of strings")
    if expected_length is not None and len(value) != expected_length:
        raise ValueError(f"Expected exactly {expected_length} items, got {len(value)}")
    return value


# Exercise 1: extract facts, then generate one quiz question per fact.
def build_fact_quiz_chain(llm: Any) -> Any:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    extract_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Extract exactly 3 distinct key facts. Return a JSON list of strings only."),
            ("human", "Document:\n{document}"),
        ]
    )
    quiz_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Write one clear quiz question for each fact. Return a JSON list of strings only."),
            ("human", "Facts:\n{facts}"),
        ]
    )
    return (
        extract_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda raw: {"facts": json.dumps(_parse_json_list(raw, 3))})
        | quiz_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda raw: _parse_json_list(raw, 3))
    )


# Exercise 2: retrieve three paraphrases and deduplicate by document content hash.
class MultiQueryRetriever:
    def __init__(
        self,
        paraphrase: Callable[[str], Sequence[str]],
        retrieve: Callable[[str], Sequence[Any]],
    ) -> None:
        self.paraphrase = paraphrase
        self.retrieve = retrieve

    def invoke(self, query: str) -> list[Any]:
        queries = list(self.paraphrase(query))
        if len(queries) != 3 or any(not item.strip() for item in queries):
            raise ValueError("The query generator must return 3 non-empty paraphrases")

        unique: dict[str, Any] = {}
        for paraphrase in queries:
            for document in self.retrieve(paraphrase):
                content = getattr(document, "page_content", document)
                if not isinstance(content, str):
                    raise TypeError("Retrieved documents must contain text")
                content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                unique.setdefault(content_hash, document)
        return list(unique.values())


def _split_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return [chunk for chunk in chunks if chunk]


# Exercise 3: map chunk summaries, then reduce summaries until one remains.
def summarize_long_document(
    document: str,
    summarize: Callable[[str], str],
    chunk_size: int = 1200,
    overlap: int = 100,
) -> str:
    chunks = _split_with_overlap(document, chunk_size, overlap)
    if not chunks:
        return ""
    summaries = [summarize(chunk) for chunk in chunks]
    while len(summaries) > 1:
        combined = "\n\n".join(summaries)
        reduced_chunks = _split_with_overlap(combined, chunk_size, overlap)
        next_summaries = [summarize(chunk) for chunk in reduced_chunks]
        if len(next_summaries) >= len(summaries):
            raise RuntimeError("Summarizer did not reduce the intermediate summaries")
        summaries = next_summaries
    return summaries[0]


def build_map_reduce_chain(llm: Any, chunk_size: int = 2000) -> Any:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=200)
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Summarize the supplied text accurately and concisely."), ("human", "{text}")]
    )
    summarize = prompt | llm | StrOutputParser()

    def map_reduce(values: dict[str, str]) -> str:
        chunks = splitter.split_text(values["document"])
        summaries = [summarize.invoke({"text": chunk}) for chunk in chunks]
        while len(summaries) > 1:
            reduced = [
                summarize.invoke({"text": chunk})
                for chunk in splitter.split_text("\n\n".join(summaries))
            ]
            if len(reduced) >= len(summaries):
                raise RuntimeError("Summarizer did not reduce the intermediate summaries")
            summaries = reduced
        return summaries[0] if summaries else ""

    return RunnableLambda(map_reduce)


# Exercise 4: grade a generated answer against the exact context used for RAG.
def score_groundedness(
    context: str,
    answer: str,
    grader: Callable[[str, str], int],
) -> int:
    score = grader(context, answer)
    if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 10:
        raise ValueError("Groundedness score must be an integer from 0 to 10")
    return score


def build_rag_quality_chain(llm: Any) -> Any:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer using ONLY the retrieved context below, never your own knowledge. "
                "If the context does not contain the answer, reply exactly: "
                "\"I don't have that information.\"\n\nContext:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    grade_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You grade groundedness. Score 0-10 how fully every claim in the answer is supported "
                "by the context. Claims not stated in the context (even if true) must lower the score; "
                "an answer built on outside knowledge scores 0-2. A refusal saying the information is "
                "unavailable, when the context indeed lacks it, scores 10. Return only an integer.",
            ),
            ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
        ]
    )

    def parse_score(raw: str) -> int:
        match = re.fullmatch(r"\s*(10|[0-9])\s*", raw)
        if not match:
            raise ValueError("The grader must return an integer from 0 to 10")
        return int(match.group(1))

    return (
        RunnablePassthrough.assign(answer=answer_prompt | llm | StrOutputParser())
        .assign(groundedness=grade_prompt | llm | StrOutputParser() | RunnableLambda(parse_score))
        | RunnableLambda(lambda result: {"answer": result["answer"], "groundedness": result["groundedness"]})
    )


SAMPLE_DOCUMENT = (
    "LangChain is a framework for building applications powered by large language models. "
    "Its expression language, LCEL, composes prompts, models, and parsers with the pipe operator. "
    "Retrieval-Augmented Generation (RAG) fetches relevant documents at inference time and adds "
    "them to the prompt, so the model can answer questions about data it was never trained on. "
    "Vector databases such as ChromaDB store embeddings for fast similarity search."
)

KNOWLEDGE_BASE = [
    "RAG retrieves relevant documents at inference time and injects them into the prompt.",
    "Fine-tuning updates model weights using task-specific training data.",
    "Vector databases store embeddings and support fast similarity search.",
    "LCEL composes runnables with the pipe operator.",
    "Chunk overlap preserves context across chunk boundaries.",
]


class _Document:
    def __init__(self, page_content: str) -> None:
        self.page_content = page_content


def keyword_retrieve(query: str, k: int = 2) -> list[_Document]:
    """Tiny keyword retriever so the exercise runs without an embedding API."""
    words = {word.strip("?.,").lower() for word in query.split() if len(word) > 3}
    ranked = sorted(
        KNOWLEDGE_BASE,
        key=lambda text: len(words & {word.strip(".,").lower() for word in text.split()}),
        reverse=True,
    )
    return [_Document(text) for text in ranked[:k]]


def run_local_tests() -> None:
    print("Exercise 1: parsing the JSON list returned by the fact/quiz chain")
    raw = '```json\n["fact 1", "fact 2", "fact 3"]\n```'
    parsed = _parse_json_list(raw, 3)
    assert parsed == ["fact 1", "fact 2", "fact 3"]
    print(f"Model output: {raw!r}\nParsed list:  {parsed}")

    print("\nExercise 2: MultiQueryRetriever with 3 paraphrases and hash deduplication")
    retrieval_calls: list[str] = []

    def retrieve(query: str) -> list[_Document]:
        retrieval_calls.append(query)
        return [_Document("shared"), _Document(query)]

    retriever = MultiQueryRetriever(lambda _: ["variant a", "variant b", "variant c"], retrieve)
    retrieved = retriever.invoke("original")
    assert retrieval_calls == ["variant a", "variant b", "variant c"]
    assert len(retrieved) == 4 and retrieved[0].page_content == "shared"
    print(f"Queries sent to retriever: {retrieval_calls}")
    print(f"6 documents retrieved, {len(retrieved)} unique after dedup: {[d.page_content for d in retrieved]}")

    print("\nExercise 3: map-reduce summarisation (mock summariser keeps the first word)")
    document = "alpha beta gamma delta epsilon zeta"
    summarized = summarize_long_document(document, lambda chunk: chunk.split()[0], chunk_size=12, overlap=2)
    assert summarized == "alpha"
    assert summarize_long_document("", lambda chunk: chunk) == ""
    print(f"Chunks: {_split_with_overlap(document, 12, 2)}")
    print(f"Final summary: {summarized!r}")

    print("\nExercise 4: validating groundedness scores (0-10)")
    assert score_groundedness("context", "answer", lambda _context, _answer: 8) == 8
    print("Score 8  -> accepted")
    try:
        score_groundedness("context", "answer", lambda _context, _answer: 11)
    except ValueError as error:
        print(f"Score 11 -> rejected ({error})")
    else:
        raise AssertionError("Out-of-range groundedness scores must be rejected")


def create_model() -> Any:
    import os

    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    load_dotenv()
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning:free"),
        api_key=os.environ["OPEN_ROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        extra_body={"reasoning": {"enabled": False}},  # skip hidden reasoning so max_tokens go to the answer
        max_tokens=1024,
        temperature=0,
    )


def run_api_exercises() -> None:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    llm = create_model()

    print("\nExercise 1: facts -> quiz questions (two LLM calls)")
    print(f"Document: {SAMPLE_DOCUMENT}\n")
    questions = build_fact_quiz_chain(llm).invoke({"document": SAMPLE_DOCUMENT})
    for number, question in enumerate(questions, start=1):
        print(f"Q{number}: {question}")

    print("\nExercise 2: MultiQueryRetriever")
    paraphrase_chain = (
        ChatPromptTemplate.from_messages(
            [
                ("system", "Write exactly 3 different paraphrases of the question. Return a JSON list of strings only."),
                ("human", "{question}"),
            ]
        )
        | llm
        | StrOutputParser()
    )
    question = "How can an LLM use knowledge it was not trained on?"
    retriever = MultiQueryRetriever(
        paraphrase=lambda q: _parse_json_list(paraphrase_chain.invoke({"question": q}), 3),
        retrieve=keyword_retrieve,
    )
    documents = retriever.invoke(question)
    print(f"Question: {question}")
    for document in documents:
        print(f"- {document.page_content}")

    print("\nExercise 3: map-reduce summary of a long document")
    summarize = (
        ChatPromptTemplate.from_messages(
            [("system", "Summarize the text in one short sentence of at most 25 words."), ("human", "{text}")]
        )
        | llm
        | StrOutputParser()
    )
    long_document = " ".join([SAMPLE_DOCUMENT] * 4)
    summary = summarize_long_document(
        long_document,
        lambda text: summarize.invoke({"text": text}),
        chunk_size=600,
        overlap=50,
    )
    print(f"Input length: {len(long_document)} chars")
    print(f"Summary: {summary}")

    print("\nExercise 4: RAG answer + groundedness score")
    quality_chain = build_rag_quality_chain(llm)
    for question in ("What does RAG do?", "What is the capital of France?"):
        context = "\n".join(document.page_content for document in keyword_retrieve(question))
        result = quality_chain.invoke({"context": context, "question": question})
        print(f"\nQ: {question}\nA: {result['answer']}\nGroundedness: {result['groundedness']}/10")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Module 09 exercises")
    parser.add_argument(
        "--run-api-exercises",
        action="store_true",
        help="Run all four exercises against the real LLM via OpenRouter (uses API quota).",
    )
    arguments = parser.parse_args()
    run_local_tests()
    print("\nLocal Module 09 exercise tests passed.")
    if arguments.run_api_exercises:
        run_api_exercises()
    else:
        print("Use --run-api-exercises to run the exercises against the real LLM.")