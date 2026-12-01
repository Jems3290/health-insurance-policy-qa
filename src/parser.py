import os
import re
from pathlib import Path
from typing import Dict, List, Optional


def extract_metadata(pdf_filename: str) -> Dict[str, Optional[str]]:
    name_lower = pdf_filename.lower()
    doc_type = "irdai" if "irdai" in name_lower else "policy"

    edition_match = re.search(r"_(v\d+)_", name_lower)
    edition = edition_match.group(1) if edition_match else None

    uin_match = re.search(r"V\d{2}(\d{4})", pdf_filename, re.IGNORECASE)
    uin_fy = uin_match.group(1) if uin_match else None

    return {
        "doc_type": doc_type,
        "edition": edition,
        "uin_fy": uin_fy,
    }


def split_into_pages(raw_text: str) -> List[Dict]:
    pattern = re.compile(r"---\s*page\s+(\d+)\s*---", re.IGNORECASE)
    matches = list(pattern.finditer(raw_text))
    pages = []

    for i, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        page_text = raw_text[start:end].strip()
        if page_text:
            pages.append({"page": page_num, "text": page_text})

    return pages


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap

    return chunks

def load_corpus(corpus_dir: str, chunk_size: int = 900, overlap: int = 150) -> List[Dict]:
    corpus_path = Path(corpus_dir)
    text_dir = corpus_path / "text"
    pdf_dir = corpus_path / "pdf"

    pdf_map = {p.stem: p.name for p in pdf_dir.glob("*.pdf")}
    all_chunks = []

    for txt_file in sorted(text_dir.glob("*.txt")):
        pdf_name = pdf_map.get(txt_file.stem, f"{txt_file.stem}.pdf")
        meta = extract_metadata(pdf_name)

        raw_text = txt_file.read_text(encoding="utf-8")
        pages = split_into_pages(raw_text)

        for page_obj in pages:
            page_chunks = chunk_text(page_obj["text"], chunk_size=chunk_size, overlap=overlap)
            for idx, chunk_str in enumerate(page_chunks):
                all_chunks.append({
                    "doc": pdf_name,
                    "page": page_obj["page"],
                    "chunk_id": idx,
                    "doc_type": meta["doc_type"],
                    "edition": meta["edition"],
                    "uin_fy": meta["uin_fy"],
                    "text": chunk_str,
                })

    return all_chunks