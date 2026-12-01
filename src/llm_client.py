import os
import re
from typing import Dict, List, Tuple

from openai import OpenAI

SYSTEM_PROMPT = """You are a health insurance advisory desk assistant.
Today's date is 1 December 2026.

Follow these strict rules:
1. Answer ONLY using the provided numbered passages. Do not use outside knowledge.
2. Edition rule: A customer is covered by the policy edition in use when they bought or last renewed the policy. The last 4 digits of a UIN give the financial year it was filed (e.g., V012223 = version 1, FY 2022-23).
3. IRDAI override rule: Where an IRDAI regulation and a policy wording disagree, the IRDAI regulation applies from the policy's first renewal after the regulation took effect.
4. Cite every fact using the passage number in square brackets, like [1] or [2].
5. If the passages do not contain enough information to answer, clearly say so.
Keep your answer concise, accurate, and directly focused on the customer's question."""


def format_passages(passages: List[Dict]) -> str:
    blocks = []
    for idx, p in enumerate(passages, start=1):
        header = f"[{idx}] DOC: {p['doc']} | PAGE: {p['page']} | TYPE: {p['doc_type']}"
        if p.get("edition"):
            header += f" | EDITION: {p['edition']}"
        if p.get("uin_fy"):
            header += f" | UIN_FY: {p['uin_fy']}"
        blocks.append(f"{header}\n{p['text']}")
    return "\n\n".join(blocks)


def extract_citations(answer_text: str, passages: List[Dict]) -> List[Dict]:
    found_nums = re.findall(r"\[(\d+)\]", answer_text)
    seen = set()
    citations = []

    for num_str in found_nums:
        idx = int(num_str) - 1
        if 0 <= idx < len(passages):
            p = passages[idx]
            key = (p["doc"], p["page"])
            if key not in seen:
                seen.add(key)
                citations.append({"doc": p["doc"], "page": p["page"]})

    return citations


class LLMClient:
    def __init__(self):
        base_url = os.environ.get("LLM_BASE_URL", "http://localhost:11434").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "gemma2:2b")
        self.client = OpenAI(base_url=f"{base_url}/v1", api_key="ollama")

    def generate_answer(self, question: str, passages: List[Dict]) -> Tuple[str, List[Dict]]:
        context = format_passages(passages)
        user_prompt = (
            f"Passages:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            "Answer the question using only the passages above and cite passage numbers like [1]."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        answer_text = (response.choices[0].message.content or "").strip()
        citations = extract_citations(answer_text, passages)
        return answer_text, citations