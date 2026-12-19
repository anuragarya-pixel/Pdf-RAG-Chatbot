import json

from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from evaluate import DEFAULT_QUESTIONS, best_row, run_eval, save_results
from rag.chain import NO_ANSWER, answer_question, format_context, stream_answer
from rag.loader import load_pdf, split_documents
from rag.vectorstore import build_vectorstore, delete_vectorstore


# ---------- loading and chunking ----------
def test_load_pdf_returns_one_document_per_page(sample_pdf):
    pages = load_pdf(str(sample_pdf), filename="handbook.pdf")
    assert len(pages) == 7
    assert pages[0].metadata == {"source": "handbook.pdf", "page": 1}
    assert "Nimbus Labs" in pages[0].page_content


def test_load_pdf_accepts_bytes(sample_pdf):
    pages = load_pdf(sample_pdf.read_bytes(), filename="handbook.pdf")
    assert len(pages) == 7


def test_split_keeps_page_numbers_and_respects_size(sample_pdf):
    pages = load_pdf(str(sample_pdf), filename="handbook.pdf")
    chunks = split_documents(pages, chunk_size=400, chunk_overlap=50)
    assert len(chunks) > len(pages)
    assert all(len(c.page_content) <= 400 for c in chunks)
    assert {c.metadata["page"] for c in chunks} == set(range(1, 8))


# ---------- retrieval ----------
def test_retrieval_finds_the_right_page(sample_pdf, embeddings):
    chunks = split_documents(load_pdf(str(sample_pdf), "handbook.pdf"), 600, 75)
    store = build_vectorstore(chunks, embeddings)
    docs = store.similarity_search("What is the monthly internet allowance?", k=2)
    assert 3 in {d.metadata["page"] for d in docs}
    delete_vectorstore(store)


def test_each_store_is_isolated(embeddings):
    a = build_vectorstore([Document(page_content="apples", metadata={"source": "a", "page": 1})], embeddings)
    b = build_vectorstore([Document(page_content="bananas", metadata={"source": "b", "page": 1})], embeddings)
    assert a.similarity_search("fruit", k=5)[0].page_content == "apples"
    assert len(b.similarity_search("fruit", k=5)) == 1
    delete_vectorstore(a)
    delete_vectorstore(b)


# ---------- answering ----------
def test_format_context_labels_sources():
    docs = [Document(page_content="Leave is 24 days.", metadata={"source": "h.pdf", "page": 2})]
    assert format_context(docs) == "[h.pdf, p. 2]\nLeave is 24 days."


def test_stream_answer_without_context_says_not_found():
    llm = FakeListChatModel(responses=["should not be used"])
    assert "".join(stream_answer(llm, "anything?", [])) == NO_ANSWER


def test_answer_question_end_to_end(sample_pdf, embeddings):
    chunks = split_documents(load_pdf(str(sample_pdf), "handbook.pdf"), 600, 75)
    store = build_vectorstore(chunks, embeddings)
    llm = FakeListChatModel(responses=["Employees get 24 paid leave days (handbook.pdf, p. 2)."])
    answer, docs = answer_question(llm, store, "How many paid leave days?", top_k=3)
    assert "24" in answer
    assert len(docs) == 3
    delete_vectorstore(store)


# ---------- evaluation script ----------
def test_run_eval_produces_metrics(sample_pdf, embeddings, tmp_path):
    questions = json.loads(DEFAULT_QUESTIONS.read_text())
    llm = FakeListChatModel(responses=[NO_ANSWER])
    rows = run_eval(sample_pdf, questions, [400, 800], [2, 4], embeddings, llm=llm)
    assert len(rows) == 4
    for row in rows:
        assert 0 <= row["page_hit_rate"] <= 1
        assert 0 <= row["context_recall"] <= 1
        # the fake LLM always says "not found", so only the 2 unanswerable questions are correct
        assert row["answer_accuracy"] == round(2 / len(questions), 3)

    save_results(rows, tmp_path)
    assert (tmp_path / "results.csv").exists()
    assert "| chunk_size |" in (tmp_path / "results.md").read_text()
    metric, best = best_row(rows)
    assert metric == "answer_accuracy" and best in rows
