import json
from pathlib import Path
from typing import Dict, List

from src.llm_client import LLMClient
from src.parser import load_corpus
from src.retriever import HybridRetriever


def load_questions(questions_path: str) -> List[Dict]:
    questions = []
    with open(questions_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def build_query_text(item: Dict) -> str:
    parts = []
    for key, value in item.items():
        if key in {"id", "question", "answer", "reference_answer", "source", "citations"}:
            continue
        if value is not None and str(value).strip():
            parts.append(f"{key}: {value}")
    parts.append(str(item.get("question", "")))
    return "\n".join(parts)

def run_pipeline(corpus_dir: str, questions_path: str, out_path: str, trace_path: str) -> None:
    chunks = load_corpus(corpus_dir)
    retriever = HybridRetriever(chunks)
    llm = LLMClient()
    questions = load_questions(questions_path)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(trace_path).parent.mkdir(parents=True, exist_ok=True)

    with (
        open(out_path, "w", encoding="utf-8") as out_f,
        open(trace_path, "w", encoding="utf-8") as trace_f,
    ):
        for item in questions:
            q_id = item.get("id", "unknown")
            passages = []

            try:
                query_text = build_query_text(item)
                passages = retriever.retrieve(query_text)
                answer_text, citations = llm.generate_answer(query_text, passages)

                answer_record = {
                    "id": q_id,
                    "answer": answer_text,
                    "citations": citations,
                }
            except Exception as e:
                answer_record = {
                    "id": q_id,
                    "answer": f"Error processing question {q_id}: {str(e)}",
                    "citations": [],
                }

            trace_record = {
                "id": q_id,
                "passages": [
                    {"doc": p["doc"], "page": p["page"], "text": p["text"]}
                    for p in passages
                ],
            }

            out_f.write(json.dumps(answer_record, ensure_ascii=False) + "\n")
            trace_f.write(json.dumps(trace_record, ensure_ascii=False) + "\n")
            out_f.flush()
            trace_f.flush()


