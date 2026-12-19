from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts_and_asks_for_documents():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value.startswith("📄 PDF Question-Answering Chatbot")
    assert "Upload one or more PDFs" in at.info[0].value
    assert at.chat_input[0].disabled  # can't chat before a PDF is processed
