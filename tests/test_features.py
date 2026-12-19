"""Regression coverage for extraction, summaries and session-aware retrieval."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.language_models import FakeListChatModel
from pypdf import PdfReader, PdfWriter
from streamlit.testing.v1 import AppTest

from rag import chain, ocr, vectorstore
from rag.loader import load_pdf, split_documents
from rag.memory import prepare_query, recent_turns
from rag.summary import export_summary, summarize

ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "sample_docs/scanned_library_policy.pdf"


def pair(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def test_history_clips_and_omits_failed_turns():
    messages = pair("old", "old") + pair("current", "x" * 2000) + pair("error", "failed")
    messages[-1]["failed"] = True
    assert recent_turns(messages, 1) == [{"question": "current", "answer": "x" * 700}]
    assert recent_turns(messages, 0) == []


def test_follow_up_rewrite_and_disable():
    llm = Mock()
    llm.invoke.return_value.content = "Can unused paid leave carry forward?"
    messages = pair("How much paid leave?", "24 days.")
    assert prepare_query(llm, "Can it carry forward?", messages, 0).turns == 0
    assert prepare_query(llm, "Paid leave?", []).search == "Paid leave?"
    llm.invoke.assert_not_called()
    query = prepare_query(llm, "Can it carry forward?", messages)
    assert "paid leave" in query.search and "Can it carry forward?" in query.prompt
    assert "24 days" in llm.invoke.call_args.args[0][1][1]
    llm.invoke.side_effect = TimeoutError()
    fallback = prepare_query(llm, "When?", messages)
    assert fallback.fallback and "paid leave" in fallback.search


def mixed(sample_pdf):
    out = BytesIO()
    writer = PdfWriter()
    writer.add_page(PdfReader(sample_pdf).pages[0])
    writer.add_page(PdfReader(SCAN).pages[0])
    writer.write(out)
    return out.getvalue()


def test_auto_recognizes_only_scan_and_keeps_source(sample_pdf, monkeypatch):
    monkeypatch.setattr(ocr, "find_tesseract", lambda: "test")
    scan = Mock(return_value="Members can borrow 8 books.")
    monkeypatch.setattr(ocr, "read_scan", scan)
    result = load_pdf(mixed(sample_pdf), "mixed.pdf")
    assert scan.call_count == 1 and scan.call_args.args[1] == 1
    assert "ocr" not in result[0].metadata
    assert result[1].metadata == {"page": 2, "source": "mixed.pdf", "ocr": True}
    assert split_documents(result)[-1].metadata["ocr"] is True


def test_missing_engine_and_failed_ocr_preserve_text(sample_pdf, monkeypatch):
    monkeypatch.setattr(ocr, "find_tesseract", lambda: None)
    notices = []
    assert len(load_pdf(mixed(sample_pdf), notices=notices)) == 1
    assert "Tesseract unavailable" in notices[0]
    monkeypatch.setattr(ocr, "find_tesseract", lambda: "test")
    monkeypatch.setattr(ocr, "read_scan", Mock(side_effect=TimeoutError()))
    assert len(load_pdf(sample_pdf, ocr_mode="All pages")) == 7


@pytest.mark.skipif(not ocr.find_tesseract(), reason="Requires Tesseract with English data")
def test_real_scan_and_mixed_document(sample_pdf):
    assert not load_pdf(SCAN, ocr_mode="Off")
    result = load_pdf(mixed(sample_pdf))
    assert result[1].metadata["page"] == 2
    assert "21 days" in result[1].page_content
    assert "7 extra days" in export_summary(summarize(result[1:]))


def test_highlights_and_groq_fallback(sample_pdf):
    pages = load_pdf(sample_pdf)
    summary = summarize(pages)
    assert 1 <= len(summary["highlights"]) <= 6
    assert not summary["overview"]
    assert "Page 2" in export_summary(summary)
    by_page = {p.metadata["page"]: " ".join(p.page_content.split()) for p in pages}
    for point in summary["highlights"]:
        assert point["text"] in by_page[point["page"]]
    model = Mock()
    model.invoke.return_value.content = "Company handbook (p. 1)."
    assert summarize(pages, model)["overview"] == "Company handbook (p. 1)."
    model.invoke.side_effect = TimeoutError()
    fallback = summarize(pages, model)
    assert fallback["fallback"] and fallback["highlights"]


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_streamlit_conversation_and_reset(monkeypatch, embeddings):
    monkeypatch.setenv("GROQ_API_KEY", "fake-for-test")
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: embeddings)
    model = FakeListChatModel(
        responses=["24 days (p. 2).", "How much paid leave carries forward?", "10 days (p. 2)."]
    )
    monkeypatch.setattr(chain, "get_llm", lambda *args: model)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    button(app, "Try sample handbook").click().run()
    assert not app.exception and not app.error
    assert app.session_state["summaries"][0]["highlights"]
    app.chat_input[0].set_value("How much paid leave do I get?").run()
    app.chat_input[0].set_value("How much carries forward?").run()
    assert not app.exception
    reply = app.session_state["messages"][-1]
    assert "10 days" in reply["content"] and "paid leave" in reply["search"]
    assert reply["memory_turns"] == 1
    assert any(s["page"] == 2 for s in reply["sources"])
    button(app, "Clear chat").click().run()
    assert not app.session_state["messages"] and app.session_state["summaries"]
    button(app, "Reset workspace").click().run()
    assert not app.session_state["summaries"] and app.session_state["store"] is None
    assert not app.exception


@pytest.mark.skipif(not ocr.find_tesseract(), reason="Requires Tesseract with English data")
def test_streamlit_uploads_and_summary_switch(monkeypatch, embeddings, sample_pdf):
    monkeypatch.setenv("GROQ_API_KEY", "fake-for-test")
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: embeddings)
    model = Mock()
    model.invoke.side_effect = [
        Mock(content="Nimbus Labs (p. 1)."),
        Mock(content="Loan period (p. 1)."),
    ]
    monkeypatch.setattr(chain, "get_llm", lambda *args: model)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    next(t for t in app.toggle if t.label == "Add a Groq overview").set_value(True).run()
    uploader = app.get("file_uploader")[0]
    uploader.upload("policy.pdf", sample_pdf.read_bytes(), "application/pdf")
    uploader.upload("policy.pdf", SCAN.read_bytes(), "application/pdf").run()
    button(app, "Process documents").click().run()
    assert not app.exception and not app.error
    assert app.session_state["files"] == ["policy.pdf", "policy (2).pdf"]
    assert app.session_state["document_stats"][1]["OCR pages"] == 1
    next(b for b in app.selectbox if b.label == "Select a PDF").set_value("policy (2).pdf").run()
    assert not app.exception and any(t.value == "Loan period (p. 1)." for t in app.text)
    assert model.invoke.call_count == 2  # no API calls for changing the selection
    button(app, "Reset workspace").click().run()
