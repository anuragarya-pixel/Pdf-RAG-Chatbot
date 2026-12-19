"""Streamlit PDF research workspace. Run with: streamlit run app.py."""

import json
import os
import time
from collections import Counter
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import config
from rag.chain import NO_ANSWER, get_llm, retrieve, stream_answer
from rag.loader import OCR_MODES, load_pdf, split_documents
from rag.memory import prepare_query
from rag.ocr import find_tesseract
from rag.summary import export_summary, summarize
from rag.vectorstore import build_vectorstore, delete_vectorstore, get_embeddings

load_dotenv()
st.set_page_config(page_title="PDF Research Studio", page_icon="📄", layout="wide")
ROOT = Path(__file__).resolve().parent
st.markdown(
    """<style>
.block-container {max-width: 1200px; padding-top: 2.8rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #DDE5F0;}
[data-testid="stMetric"] {border: 1px solid #DDE5F0; border-radius: 14px; padding: 15px 18px;}
[data-testid="stChatMessage"] {border: 1px solid #DDE5F0; border-radius: 14px; margin-bottom: 10px;}
.stButton button, .stDownloadButton button {border-radius: 9px;}
.studio-kicker {font-size: .76rem; letter-spacing: .16em; font-weight: 700; color: #64748B; margin-bottom: .4rem;}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return get_embeddings()


def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


def init_state():
    defaults = {
        "store": None,
        "messages": [],
        "files": [],
        "n_pages": 0,
        "n_chunks": 0,
        "document_stats": [],
        "index_settings": None,
        "index_seconds": None,
        "uploader_version": 0,
        "summaries": [],
    }
    for name, value in defaults.items():
        st.session_state.setdefault(name, value)


def process_files(inputs, chunk_size, chunk_overlap, ocr_mode, use_ai, api_key, model):
    started = time.perf_counter()
    progress = st.progress(0, text="Reading PDF documents…")
    groups, rows, chunks = [], [], []
    names = set()
    try:
        for i, (name, data) in enumerate(inputs):
            # Keep source labels unique if two uploads share a filename.
            original, suffix = name, 2
            while name.casefold() in names:
                name = f"{Path(original).stem} ({suffix}).pdf"
                suffix += 1
            names.add(name.casefold())

            def report(number, total, scanning, i=i):
                stage = "Running OCR on" if scanning else "Reading"
                percent = int(50 * (i + (number - 1) / total) / len(inputs))
                progress.progress(
                    percent, text=f"{stage} page {number} of {total} · PDF {i + 1}/{len(inputs)}"
                )

            notices = []
            try:
                file_pages = load_pdf(
                    data, filename=name, ocr_mode=ocr_mode, notices=notices, on_page=report
                )
            except Exception:
                st.warning(f"Could not read PDF {i + 1}. Check for damage or password protection.")
                continue
            for notice in notices:
                st.warning(f"PDF {i + 1} · {notice}")
            if not file_pages:
                st.warning(f"No readable text in PDF {i + 1}. Check OCR settings and Tesseract.")
                continue
            file_chunks = split_documents(file_pages, chunk_size, chunk_overlap)
            groups.append(file_pages)
            chunks.extend(file_chunks)
            rows.append(
                {
                    "Document": name,
                    "Text pages": len(file_pages),
                    "OCR pages": sum(bool(p.metadata.get("ocr")) for p in file_pages),
                    "Chunks": len(file_chunks),
                    "Size (KB)": round(len(data) / 1024, 1),
                }
            )
        if not chunks:
            st.error("No readable text was found. Your previous index, if any, has been kept.")
            return
        # Preserve globally unique chunk IDs when splitting per document.
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
        progress.progress(50, text="Loading the embedding model and building the index…")
        new_store = build_vectorstore(chunks, load_embeddings())
        index_seconds = time.perf_counter() - started
        summaries = []
        try:
            summary_llm = None
            if use_ai and api_key:
                try:
                    summary_llm = get_llm(api_key, model)
                except Exception:
                    st.warning("Groq unavailable. Using local summaries.")
            for index, group in enumerate(groups):
                progress.progress(
                    75 + int(24 * index / len(groups)),
                    text=f"Summarizing PDF {index + 1} of {len(groups)}…",
                )
                summaries.append(summarize(group, summary_llm))
        except Exception:
            delete_vectorstore(new_store)
            raise
        old_store = st.session_state.store
        st.session_state.update(
            store=new_store,
            files=[r["Document"] for r in rows],
            n_pages=sum(map(len, groups)),
            n_chunks=len(chunks),
            document_stats=rows,
            index_settings=(chunk_size, chunk_overlap, ocr_mode),
            index_seconds=index_seconds,
            messages=[],
            summaries=summaries,
        )
        delete_vectorstore(old_store)
        progress.progress(100, text="Index ready")
        st.success("Documents indexed. Start asking questions.")
    except Exception:
        st.error(
            "Indexing failed. Check your PDF files, network connection and available memory, then retry."
        )
    finally:
        progress.empty()


def clear_workspace():
    delete_vectorstore(st.session_state.store)
    version = st.session_state.uploader_version + 1
    st.session_state.update(
        store=None,
        messages=[],
        files=[],
        n_pages=0,
        n_chunks=0,
        document_stats=[],
        index_settings=None,
        index_seconds=None,
        uploader_version=version,
        summaries=[],
    )


def show_sources(sources):
    with st.expander(f"Retrieved evidence · {len(sources)} chunks"):
        st.caption(
            "Ranked by retrieval order. These excerpts are supporting context, not verified citations."
        )
        for i, source in enumerate(sources, 1):
            with st.container(border=True):
                method = " · OCR" if source.get("ocr") else ""
                st.text(f"{i:02d}  |  {source['source']}  ·  Page {source['page']}{method}")
                st.text(source["text"])


def render_answer_meta(msg):
    if msg.get("seconds") is not None:
        st.caption(
            f"{msg['model']}  ·  {msg['seconds']:.2f} s end-to-end  ·  {msg.get('retrieved', 0)} chunks retrieved"
        )
    if msg.get("memory_turns"):
        with st.expander(f"Follow-up search · {msg['memory_turns']} prior turn(s)"):
            if msg.get("fallback"):
                st.caption("The rewrite was unavailable. Search used the preceding topic.")
            st.text(msg["search"])
    if msg.get("sources"):
        show_sources(msg["sources"])


def chat_export():
    return json.dumps(
        {"documents": st.session_state.files, "messages": st.session_state.messages},
        ensure_ascii=False,
        indent=2,
    )


init_state()
s = st.session_state
with st.sidebar:
    st.markdown('<div class="studio-kicker">PDF / RESEARCH STUDIO</div>', unsafe_allow_html=True)
    st.header("Workspace")
    st.caption("01 / Connect a model")
    api_key = get_api_key()
    if api_key:
        st.success("API key configured")
    else:
        api_key = st.text_input(
            "Groq API key", type="password", help="Get a key at https://console.groq.com/keys"
        )
        st.caption("Enter your key to enable answers.")
    model = st.selectbox(
        "Language model",
        config.GROQ_MODELS,
        index=0,
        format_func=lambda m: (
            "GPT-OSS 20B · Everyday" if m == "openai/gpt-oss-20b" else "GPT-OSS 120B · Complex"
        ),
    )
    st.caption("02 / Add documents")
    uploaded = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
        key=f"pdf_upload_{s.uploader_version}",
    )
    ocr_mode = st.selectbox(
        "Scanned pages",
        OCR_MODES,
        help=(
            "Auto runs English OCR on pages with fewer than 24 letters or digits. "
            "Use All pages for scans with printed headers or faulty text layers."
        ),
    )
    if ocr_mode != "Off" and not find_tesseract():
        st.warning(
            "OCR unavailable. Install Tesseract with English data and restart. Text PDFs still work."
        )
    use_ai = st.toggle("Add a Groq overview", value=False, disabled=not api_key)
    st.caption(
        "Page-linked highlights are automatic and local. The optional overview sends selected "
        "excerpts to Groq once per PDF when processing."
    )
    with st.expander("03 / Retrieval settings"):
        chunk_size = st.slider("Chunk size (characters)", 200, 2000, config.CHUNK_SIZE, 100)
        chunk_overlap = st.slider(
            "Chunk overlap",
            0,
            min(400, chunk_size - 25),
            min(config.CHUNK_OVERLAP, chunk_size - 25),
            25,
        )
        top_k = st.slider("Chunks retrieved (top-k)", 1, 10, config.TOP_K)
        st.caption(
            "Chunk size and overlap apply when you reprocess PDFs. Top-k applies immediately."
        )
    memory = st.toggle("Conversational memory", value=True)
    turns = st.slider("Previous turns", 1, 5, 3, disabled=not memory) if memory else 0
    st.caption(
        "Memory sends recent chat to Groq to clarify follow-ups. Clear chat to forget the history."
    )
    if st.button("Process documents", type="primary", disabled=not uploaded, width="stretch"):
        process_files(
            [(f.name, f.getvalue()) for f in uploaded],
            chunk_size,
            chunk_overlap,
            ocr_mode,
            use_ai,
            api_key,
            model,
        )
    sample = ROOT / "sample_docs" / "nimbus_labs_handbook.pdf"
    if st.button("Try sample handbook", disabled=not sample.exists(), width="stretch"):
        process_files(
            [(sample.name, sample.read_bytes())],
            chunk_size,
            chunk_overlap,
            ocr_mode,
            use_ai,
            api_key,
            model,
        )
    scan = ROOT / "sample_docs" / "scanned_library_policy.pdf"
    if st.button(
        "Try scanned PDF",
        disabled=not scan.exists() or ocr_mode == "Off" or not find_tesseract(),
        width="stretch",
    ):
        process_files(
            [(scan.name, scan.read_bytes())],
            chunk_size,
            chunk_overlap,
            ocr_mode,
            use_ai,
            api_key,
            model,
        )
    if s.store is not None:
        st.success(f"Index ready · {len(s.files)} document(s)")
        if s.index_settings != (chunk_size, chunk_overlap, ocr_mode):
            st.warning("Settings changed. Reprocess documents to apply new settings.")
        with st.expander("Indexed files"):
            for name in s.files:
                st.text(name)
        st.divider()
        if st.button("Clear chat", disabled=not s.messages, width="stretch"):
            s.messages = []
            st.rerun()
        st.download_button(
            "Export conversation (JSON)",
            data=chat_export(),
            file_name="pdf-chat.json",
            mime="application/json",
            disabled=not s.messages,
            width="stretch",
        )
        st.button("Reset workspace", on_click=clear_workspace, width="stretch")
    st.divider()
    st.caption("Powered by Groq · LangChain · ChromaDB · FastEmbed")
    st.caption(
        "Retrieved PDF text is sent to Groq when you ask a question. Avoid uploading confidential material."
    )

st.markdown(
    '<div class="studio-kicker">DOCUMENT INTELLIGENCE  /  RETRIEVAL-AUGMENTED GENERATION</div>',
    unsafe_allow_html=True,
)
st.title("📄 PDF Question-Answering Chatbot")
st.caption(
    "Search your documents, ask grounded questions, and explore the evidence behind each answer."
)
metrics = st.columns(4)
for col, label, value in zip(
    metrics,
    ["Documents", "Text pages", "Indexed chunks", "Questions"],
    [len(s.files), s.n_pages, s.n_chunks, sum(m["role"] == "user" for m in s.messages)],
):
    col.metric(label, value)

if s.store is None:
    st.info("Upload one or more PDFs in the sidebar and click **Process documents** to start.")
    with st.container(border=True):
        st.subheader("Start your research")
        cols = st.columns(3)
        for col, title, detail in zip(
            cols,
            ["01 · Upload", "02 · Index", "03 · Ask"],
            [
                "Add PDFs or try the sample handbook.",
                "Read text and scans, then generate a summary.",
                "Ask follow-ups and inspect source pages.",
            ],
        ):
            col.markdown(f"**{title}**")
            col.caption(detail)
else:
    with st.expander("Document summary", expanded=not s.messages):
        selected = 0
        if len(s.summaries) > 1:
            selected = s.files.index(st.selectbox("Select a PDF", s.files))
        else:
            st.text(s.files[0])
        summary = s.summaries[selected]
        if summary["overview"]:
            st.caption("Groq overview · Based on selected excerpts")
            st.text(summary["overview"])
        if summary["fallback"]:
            st.warning("Groq could not generate an overview. Local highlights are available below.")
        stats = s.document_stats[selected]
        st.caption(
            f"Local highlights  ·  {stats['Text pages']} readable pages  ·  {stats['OCR pages']} read by OCR"
        )
        for point in summary["highlights"]:
            label, body = st.columns([1, 8])
            label.caption(f"p. {point['page']}")
            body.text(point["text"])
        st.download_button(
            "Download summary",
            data=export_summary(summary),
            mime="text/plain",
            file_name=f"summary-{selected + 1}.txt",
            key=f"summary_download_{selected}",
        )
    with st.expander("Document analytics & session insights"):
        a, b, c = st.columns(3)
        a.metric(
            "Indexing time", f"{s.index_seconds:.2f} s" if s.index_seconds is not None else "—"
        )
        timings = [
            m["seconds"] for m in s.messages if m.get("seconds") is not None and not m.get("failed")
        ]
        b.metric(
            "Avg. successful response", f"{sum(timings) / len(timings):.2f} s" if timings else "—"
        )
        c.metric("Avg. chunks per text page", f"{s.n_chunks / max(s.n_pages, 1):.1f}")
        if s.document_stats:
            st.dataframe(s.document_stats, hide_index=True, width="stretch")
            counts = Counter()
            for r in s.document_stats:
                counts[r["Document"]] += r["Chunks"]
            st.caption("Indexed chunks by document")
            st.bar_chart(
                [{"Document": name, "Chunks": n} for name, n in counts.items()],
                x="Document",
                y="Chunks",
            )
        st.caption(
            "Text pages excludes pages with no extractable text. Timing measures actual elapsed time, not model accuracy."
        )
        if s.index_settings:
            st.caption(
                f"Indexed with chunk size {s.index_settings[0]} · overlap {s.index_settings[1]} characters"
            )

st.subheader("Research conversation")
if s.store is not None:
    st.caption(
        f"Memory on · Up to {turns} recent exchanges"
        if turns
        else "Memory off · Independent questions"
    )
if not s.messages and s.store is not None:
    st.caption(
        "Try asking for the main findings, a definition, or a specific fact from your documents. Check the cited page for important details."
    )
if s.store is not None and not api_key:
    st.warning("Add a Groq API key in the sidebar to enable chat.")
for msg in s.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_answer_meta(msg)

question = st.chat_input(
    "Ask a question about your documents…", disabled=s.store is None or not api_key
)
if question:
    history = s.messages.copy()
    query = None
    s.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    started = time.perf_counter()
    sources, docs, failed = [], [], False
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving relevant passages…"):
                llm = get_llm(api_key, model)
                query = prepare_query(llm, question, history, turns)
                docs = retrieve(s.store, query.search, top_k)
            answer = st.write_stream(stream_answer(llm, query.prompt, docs))
            if not isinstance(answer, str):
                answer = str(answer)
            if NO_ANSWER not in answer:
                sources = [
                    {
                        "source": d.metadata.get("source", "Document"),
                        "page": d.metadata.get("page", "?"),
                        "text": d.page_content,
                        "ocr": d.metadata.get("ocr", False),
                    }
                    for d in docs
                ]
        except Exception:
            failed = True
            answer = "The request failed. Check your Groq key, model access, rate limits or internet connection and try again."
            st.error(answer)
        msg = {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "model": model,
            "seconds": time.perf_counter() - started,
            "retrieved": len(docs),
            "failed": failed,
        }
        if query and query.turns:
            msg.update(memory_turns=query.turns, search=query.search, fallback=query.fallback)
        s.messages.append(msg)
    # Refresh metrics, export and answer metadata without submitting another request.
    st.rerun()
