# PDF Research Studio

## Live Demo

[Launch PDF Research Studio](https://pdf-rag-chatbot-anurag.streamlit.app/)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pdf-rag-chatbot-anurag.streamlit.app/)

Upload text PDFs or English scans, read a summary of each document and ask follow-up questions with page references. The Streamlit dashboard uses FastEmbed, ChromaDB, LangChain and Groq. Choose GPT-OSS 20B or GPT-OSS 120B in the sidebar.

## Update an existing Windows installation

1. Stop Streamlit with Ctrl+C. Save a backup or commit any local edits.
2. Extract the **update** ZIP into the project folder containing the existing `app.py`. Merge folders and replace matching files. Keep the existing `.venv` and `.env`. The **full** ZIP is an alternative for a fresh installation.
3. Open PowerShell in that folder. Install Tesseract with English data once for scanned PDFs. You can skip this step for ordinary text PDFs.

```powershell
winget install --id tesseract-ocr.tesseract --exact
```

Restart VS Code if you just installed Tesseract. Run these commands in the project folder.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the scan button stays disabled, check that OCR is on and run the following command.

```powershell
.\.venv\Scripts\python.exe -c "from rag.ocr import find_tesseract; print(find_tesseract())"
```

If this prints `None`, set the full executable path in the local `.env` and restart the app. For example, use `TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe`. The app checks the system PATH and standard Windows locations automatically. Check for `eng` with `tesseract --list-langs` or run the executable by its full path.

## Fresh setup

Use Python 3.12. In Windows PowerShell, create a virtual environment with `py -3.12 -m venv .venv`, then follow the Windows commands above. For Linux or macOS, install Tesseract with English data for OCR. On Ubuntu, run `sudo apt-get install tesseract-ocr tesseract-ocr-eng`. On macOS with Homebrew, run `brew install tesseract`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the local app](http://localhost:8501). For chat, paste a [Groq key](https://console.groq.com/keys) into the password field or set `GROQ_API_KEY` in a local `.env` file. Keep credentials out of Git. The first indexing operation needs internet access to download the BGE embedding model.

## Try the three features

| Action | Expected result |
| --- | --- |
| Click **Try scanned PDF** | The image-only library policy produces one OCR page. Open **Document summary** and check the 21-day loan period. |
| Ask “How long can I borrow a book?” then “Can I renew it?” | The follow-up uses the prior topic. The policy permits one renewal for 7 extra days. Expand **Follow-up search** to inspect the search query. |
| Upload both PDFs in `sample_docs` together and click **Process documents** | Switch between the two summaries, download one as text and inspect OCR counts in analytics. |
| Click **Try sample handbook** | The new collection replaces the old one and clears chat. Ask “How many days of paid leave do employees receive?” then “How many can they carry forward?” Check page 2 for 24 days and a maximum of 10 days. |

### Conversational memory

Memory defaults to the last three successful exchanges in this session. Set the window from one to five or turn it off. With prior turns available, Groq receives shortened questions and answers and rewrites the latest question for retrieval. This adds one model request. Failed requests and explicit no-answer turns are skipped. If rewriting fails, the search uses the most recent topic. The answer prompt uses retrieved PDF excerpts as evidence.

Turning memory off stops the use of history. **Clear chat** deletes the conversation and retains the summaries and index. **Reset workspace** clears the active collection, uploads, summaries and conversation. A successful new indexing run replaces the previous collection. A batch with no readable pages retains the old collection.

### Scanned pages

**Auto** tries English OCR on pages with fewer than 24 letters or digits. **All pages** is useful for scans containing a text header or faulty OCR layer. **Off** reads the embedded text only. Reprocess PDFs after changing this setting. OCR renders one page at a time using PDFium and runs Tesseract on the machine hosting Streamlit. A failed or empty scan keeps any original text. Unreadable pages are reported. Check names, tables and numbers against the original because OCR can misread them.

### Automatic summaries

Each processed PDF receives up to six page-linked key excerpts. A local algorithm ranks sentences by word frequency, position, numerical content and coverage across pages, then removes near duplicates. Enable **Add a Groq overview** before processing to request a short written summary based on up to 12 selected excerpts per PDF. This uses one extra Groq request per document. The excerpts remain available if the overview fails. Switching documents or downloading a summary reuses stored results.

Summaries cover selected passages and can omit details. The summary selector only changes the preview. Chat searches all indexed PDFs. Verify claims against the original PDF and the **Retrieved evidence** panel.

## Files and data

| File | Purpose |
| --- | --- |
| `app.py` | Dashboard, indexing progress, settings, summary downloads, analytics and conversation export |
| `rag/loader.py`, `rag/ocr.py` | Text extraction, page rendering, OCR fallback and page-aware chunking |
| `rag/memory.py`, `rag/chain.py` | Follow-up rewriting, retrieval and grounded answers |
| `rag/summary.py` | Local highlights, optional Groq overview and text export |
| `rag/config.py`, `rag/vectorstore.py` | Model choices, chunk settings and in-memory vector search |
| `requirements.txt`, `packages.txt` | Python libraries and Linux OCR packages |
| `tests/test_features.py` | Memory, OCR, summary, multi-file and Streamlit regression tests |

OCR and default summaries run on the Streamlit host. Chat sends your question, retrieved excerpts and source labels to Groq. Memory and optional overviews send additional text as described above. Conversation exports contain document excerpts. Avoid confidential uploads and protect downloaded files. Refreshing the browser can start a new session.

## Streamlit Community Cloud

Commit both dependency files at the repository root. Use `app.py` as the entry point with Python 3.12. The system packages in `packages.txt` install Tesseract and English data. Supply `GROQ_API_KEY` in Streamlit Secrets or leave it unset for users to enter their own key. A shared key consumes the owner's quota.

## Tests and retrieval evaluation

Run from an activated environment. Tests use test embeddings and simulated model responses. The two tests requiring real OCR skip when Tesseract is absent. CI installs the engine and English data.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python evaluate.py
```

The original evaluation compares retrieval settings on 17 handbook questions and writes `eval/results.csv` and `eval/results.md`. It downloads the embedding model if needed. To include real Groq answers on one configuration, set the key in `.env` and run `python evaluate.py --with-llm --chunk-sizes 800 --top-k 4 --delay 5`. This uses 17 answer requests. The evaluation treats benchmark questions independently.

## License

MIT
