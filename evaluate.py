"""Test the RAG pipeline on sample questions and compare chunk sizes and top-k values.

Retrieval only (free, no API key needed):
    python evaluate.py

Retrieval + answer quality (uses your Groq key, ~17 LLM calls per setting):
    python evaluate.py --with-llm

Results are saved to eval/results.csv and eval/results.md.
"""

import argparse
import csv
import json
import os
import time
from itertools import product
from pathlib import Path

from dotenv import load_dotenv

from rag import config
from rag.chain import NO_ANSWER, answer_question, get_llm
from rag.loader import load_pdf, split_documents
from rag.vectorstore import build_vectorstore, delete_vectorstore, get_embeddings

ROOT = Path(__file__).resolve().parent
DEFAULT_PDF = ROOT / "sample_docs" / "nimbus_labs_handbook.pdf"
DEFAULT_QUESTIONS = ROOT / "eval" / "questions.json"


def contains_all(text: str, keywords: list[str]) -> bool:
    text = text.lower()
    return all(k.lower() in text for k in keywords)


def is_no_answer(text: str) -> bool:
    return NO_ANSWER.lower().rstrip(".") in text.lower() or "couldn't find" in text.lower()


def run_eval(pdf_path, questions, chunk_sizes, top_ks, embeddings, llm=None, overlap=None, delay=0.0):
    """Return one result row per (chunk_size, top_k) combination."""
    pages = load_pdf(str(pdf_path), filename=Path(pdf_path).name)
    answerable = [q for q in questions if q["page"] is not None]
    rows = []

    for chunk_size in chunk_sizes:
        chunk_overlap = overlap if overlap is not None else chunk_size // 8
        chunks = split_documents(pages, chunk_size, chunk_overlap)
        store = build_vectorstore(chunks, embeddings)

        for top_k in top_ks:
            page_hits = keyword_hits = correct = 0
            for q in questions:
                if llm is not None:
                    answer, docs = answer_question(llm, store, q["question"], top_k)
                    ok = is_no_answer(answer) if q["page"] is None else contains_all(answer, q["expected"])
                    correct += ok
                    if delay:
                        time.sleep(delay)  # stay under the free-tier rate limit
                else:
                    docs = store.similarity_search(q["question"], k=top_k)
                if q["page"] is None:
                    continue
                page_hits += q["page"] in {d.metadata["page"] for d in docs}
                keyword_hits += contains_all(" ".join(d.page_content for d in docs), q["expected"])

            row = {
                "chunk_size": chunk_size,
                "top_k": top_k,
                "chunks": len(chunks),
                "page_hit_rate": round(page_hits / len(answerable), 3),
                "context_recall": round(keyword_hits / len(answerable), 3),
            }
            if llm is not None:
                row["answer_accuracy"] = round(correct / len(questions), 3)
            rows.append(row)
            print(row)
        delete_vectorstore(store)
    return rows


def save_results(rows, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")


def best_row(rows):
    metric = "answer_accuracy" if "answer_accuracy" in rows[0] else "context_recall"
    # Highest score wins; on a tie, prefer fewer chunks sent to the LLM (cheaper, less noise).
    return metric, max(rows, key=lambda r: (r[metric], r["page_hit_rate"], -r["top_k"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default=DEFAULT_PDF)
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[300, 600, 1000])
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--with-llm", action="store_true", help="also grade the LLM's answers")
    parser.add_argument("--model", default=config.DEFAULT_GROQ_MODEL)
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between LLM calls")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    llm = None
    if args.with_llm:
        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise SystemExit("Set GROQ_API_KEY in your .env file to use --with-llm")
        llm = get_llm(key, args.model)

    rows = run_eval(
        args.pdf, questions, args.chunk_sizes, args.top_k, get_embeddings(), llm=llm, delay=args.delay
    )
    save_results(rows, ROOT / "eval")
    metric, best = best_row(rows)
    print(f"\nBest setting by {metric}: chunk_size={best['chunk_size']}, top_k={best['top_k']} -> {best[metric]}")
    print("Saved eval/results.csv and eval/results.md")


if __name__ == "__main__":
    main()
