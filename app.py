import hashlib
import html
import io
import json
import math
import os
import re
from collections import Counter

import numpy as np
import requests
import streamlit as st

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
HISTORY_LIMIT = 20  # most recent messages sent to the model
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")

st.set_page_config(
    page_title="Margin | Document assistant",
    page_icon=":material/menu_book:",
    layout="wide"
)

# Rose and blush palette.
st.markdown("""
<style>
@import url('https://googleapis.com');

:root {
    --navy: #30205F;
    --periwinkle: #7556B8;
    --lavender: #C9B8E8;
    --cream: #F8F5FC;
    --paper: #FFFFFF;
    --ink: #30205F;
    --teal: #6650A2;
    --mark: #E5DDF3;
    --slate: #5A4A7C;
    --line: #C9B8E8;
}

.stApp {
    background: var(--cream);
    color: var(--navy);
}

.stApp, .stApp p, .stApp li, .stApp label,
.stApp button, .stApp input, .stApp textarea {
    font-family: 'IBM Plex Sans', sans-serif;
    color: var(--navy);
}

.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Source Serif 4', Georgia, serif;
    color: var(--navy);
    letter-spacing: -.01em;
}

.block-container {
    max-width: 100%;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: #F0EBF8;
    border-right: 1px solid var(--lavender);
}

section[data-testid="stSidebar"] * {
    color: var(--navy);
}

#MainMenu, footer {
    visibility: hidden;
}

.masthead {
    border-bottom: 2px solid var(--navy);
    padding-bottom: .8rem;
    margin-bottom: 1.4rem;
}

.masthead h1 {
    font-size: 2.3rem;
    margin: 0;
    padding: 0;
    color: var(--navy);
}

.masthead p {
    color: var(--slate);
    margin: .3rem 0 0;
}

div[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid var(--lavender);
    border-radius: 10px;
    padding: 1rem 1.2rem;
}

.passage {
    border-left: 4px solid var(--periwinkle);
    background: #F1ECF8;
    border-radius: 0 6px 6px 0;
    padding: .6rem .8rem;
    margin: .4rem 0 1rem;
}

.passage b {
    display: block;
    font-size: .9rem;
    color: var(--navy);
}

.passage span {
    color: var(--slate);
    font-size: .88rem;
    line-height: 1.55;
    white-space: pre-wrap;
}

.stButton button, .stDownloadButton button {
    border-radius: 7px;
    width: 100%;
    background: var(--periwinkle);
    color: #FFFFFF;
    border: 1px solid var(--periwinkle);
    transition: background .2s ease, border-color .2s ease;
}

.stButton button p, .stDownloadButton button p {
    color: #FFFFFF;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: var(--navy);
    color: #FFFFFF;
    border-color: var(--navy);
}

.stButton button:hover p, .stDownloadButton button:hover p {
    color: #FFFFFF;
}

.stTextInput input, .stTextArea textarea,
.stSelectbox [data-baseweb="select"] > div,
.stFileUploader section {
    background: #FFFFFF;
    border-color: var(--lavender);
    border-radius: 7px;
}

.stSlider [data-testid="stThumbValue"] {
    color: var(--navy);
}

.stProgress > div > div {
    background: var(--periwinkle);
}

div[data-testid="stExpander"] {
    border: 1px solid var(--lavender);
    border-radius: 8px;
    background: #FFFFFF;
}

.stAlert {
    border-radius: 8px;
}

button:focus-visible {
    outline: 3px solid var(--periwinkle);
    outline-offset: 2px;
}

a {
    color: var(--periwinkle);
}

a:hover {
    color: var(--navy);
}
</style>
""", unsafe_allow_html=True)

state = st.session_state
state.setdefault("messages", [])
state.setdefault("library", {})  # file hash -> {name, chunks, vectors}


# ---------- Documents and retrieval ----------
@st.cache_resource(show_spinner="Loading the embedding model (first run only)")
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def read_file(name, raw):
    """Return a list of (location, text) pairs."""
    ext = name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        from pypdf import PdfReader
        pages = PdfReader(io.BytesIO(raw)).pages
        return [(f"page {i}", p.extract_text() or "") for i, p in enumerate(pages, 1)]
    if ext == "docx":
        from docx import Document
        doc = Document(io.BytesIO(raw))
        rows = [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
        return [("document", "\n".join([p.text for p in doc.paragraphs] + rows))]
    text = raw.decode("utf-8", errors="ignore")
    if ext == "ipynb":
        cells = json.loads(text).get("cells", [])
        return [(f"cell {i}", "".join(c.get("source", ""))) for i, c in enumerate(cells, 1)]
    return [("document", text)]


def split_text(text, size=900, overlap=150):
    text = re.sub(r"[ \t]+", " ", text).strip()
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # prefer to break at a line, sentence or word boundary
            for sep in ("\n", ". ", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        yield text[start:end].strip()
        if end == len(text):
            break
        start = end - overlap


def index_file(file):
    raw = file.getvalue()
    key = hashlib.sha256(raw).hexdigest()
    if key in state.library:
        return
    chunks = [{"source": file.name, "where": where, "text": piece}
              for where, text in read_file(file.name, raw)
              for piece in split_text(text) if piece]
    if not chunks:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    vectors = np.array(list(embedder().embed([c["text"] for c in chunks])))
    state.library[key] = {"name": file.name, "chunks": chunks, "vectors": vectors}


def tokens(text):
    return re.findall(r"\w+", text.lower())


def retrieve(query, top_k):
    """Hybrid search: semantic and BM25 keyword rankings merged by reciprocal rank fusion."""
    chunks = [c for d in state.library.values() for c in d["chunks"]]
    vectors = np.vstack([d["vectors"] for d in state.library.values()])
    q = next(iter(embedder().query_embed(query)))
    semantic = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q) + 1e-9)

    bags = [Counter(tokens(c["text"])) for c in chunks]
    lengths = np.array([sum(b.values()) for b in bags])
    keyword = np.zeros(len(chunks))
    for term in set(tokens(query)):
        tf = np.array([b[term] for b in bags])
        df = np.count_nonzero(tf)
        if df:
            idf = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
            keyword += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * lengths / (lengths.mean() + 1e-9)))

    fused = np.zeros(len(chunks))
    for scores, valid in ((semantic, np.ones(len(chunks), bool)), (keyword, keyword > 0)):
        for rank, i in enumerate(np.argsort(-scores)):
            if valid[i]:
                fused[i] += 1 / (60 + rank)
    return [{**chunks[i], "score": float(semantic[i])} for i in np.argsort(-fused)[:top_k]]


# ---------- Groq ----------
def call_groq(key, model, messages, stream=False, **extra):
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": messages, "stream": stream, **extra},
        stream=stream,
        timeout=120
    )
    if response.status_code != 200:
        hints = {
            401: "The API key was rejected. Check the key.",
            413: "The request is too large. Lower the passages per answer.",
            429: "Rate limit reached. Wait a minute and ask again."
        }
        raise RuntimeError(hints.get(
            response.status_code,
            f"Groq error {response.status_code}: {response.text[:300]}"
        ))
    return response


def stream_answer(response):
    response.encoding = "utf-8"
    for line in response.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            break
        try:
            delta = json.loads(payload)["choices"][0]["delta"].get("content", "")
            if delta:
                yield EMOJI.sub("", delta)
        except (json.JSONDecodeError, KeyError, IndexError):
            continue


def render_passages(passages):
    if not passages:
        return
    with st.expander(f"Sources ({len(passages)} passages)"):
        for p in passages:
            src = html.escape(f"{p['source']} â€” {p['where']} (relevance {p['score']:.2f})")
            txt = html.escape(p["text"])
            st.markdown(
                f'<div class="passage"><b>{src}</b><span>{txt}</span></div>',
                unsafe_allow_html=True
            )


# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("Settings")
    api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        placeholder="gsk_..."
    )
    model = st.selectbox("Model", MODELS)
    top_k = st.slider("Passages per answer", min_value=1, max_value=10, value=4)
    strict_mode = st.toggle("Answer only from documents", value=True)

    st.divider()
    st.subheader("Documents")
    uploaded = st.file_uploader(
        "Upload files",
        type=["pdf", "docx", "txt", "md", "csv", "py", "ipynb", "json"],
        accept_multiple_files=True
    )

    if uploaded:
        for file in uploaded:
            try:
                index_file(file)
            except Exception as exc:
                st.error(f"{file.name}: {exc}")



# Main workspace
st.markdown("<div class='masthead'><h1>DocPilot AI</h1><p>Document Intelligence</p></div>", unsafe_allow_html=True)
docs = list(state.library.values())
chunks = sum(len(d['chunks']) for d in docs)
active = docs[-1] if docs else None
st.markdown(f"**? {html.escape(active['name'] if active else 'No document selected')}** · My Space · Workspace: Alpha · Model: {model}")
st.caption(f"{len(docs)} documents · {chunks} chunks · {'API key ready' if api_key else 'API key needed'}")
left, right = st.columns([1.45, 1], gap='large')
with left:
    names = [d['name'] for d in docs] or ['Upload a document to get started']
    selected_name = st.selectbox('Select document', names)
    if docs:
        selected = next((d for d in docs if d['name'] == selected_name), docs[-1])
        body = '\n\n'.join(c['text'] for c in selected['chunks'])
        st.markdown(f"### {html.escape(selected['name'])} — Document")
        st.text_area('Document preview', body, height=320, label_visibility='collapsed', disabled=True)
    else:
        st.info('Upload a document from the sidebar to preview and search it.')
    st.markdown('### Document Metadata')
    a,b,c,d = st.columns(4)
    a.metric('Documents', len(docs)); b.metric('Chunks', chunks)
    c.metric('Type', active['name'].rsplit('.',1)[-1].upper() if active else '—')
    d.metric('Status', 'Indexed' if docs else 'Waiting')
    st.markdown('### Document Processing Stats')
    st.progress(min(chunks / 20, 1.0), text=f'{chunks} searchable passages')
with right:
    st.markdown('### Document Intelligence')
    st.caption('DocPilot Assistant · Hybrid RAG')
    st.write('Ask a question below or pick a quick prompt:')
    for i, prompt in enumerate(['Summarise the main ideas', 'List key recommendations', 'Define the key terms']):
        if st.button(prompt, key=f'quick_{i}', use_container_width=True):
            state.pending_prompt = prompt
    for msg in state.messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])
            render_passages(msg.get('sources', []))
    question = st.chat_input('Ask Document Intelligence…') or state.pop('pending_prompt', None)
    if question:
        state.messages.append({'role': 'user', 'content': question})
        if not api_key:
            st.warning('Enter your Groq API key in the sidebar, then ask again.')
        elif not docs:
            st.warning('Upload a document before asking questions.')
        else:
            try:
                passages = retrieve(question, top_k)
                context = '\n\n'.join(f"[{p['source']} — {p['where']}]\n{p['text']}" for p in passages)
                rule = 'Answer only from the supplied excerpts. If the answer is absent, say so.' if strict_mode else 'Use the excerpts and label outside knowledge clearly.'
                conversation = [{'role':'system','content':f'{rule}\n\nExcerpts:\n{context}'}] + state.messages[-HISTORY_LIMIT:]
                result = call_groq(api_key, model, conversation).json()
                answer = result['choices'][0]['message']['content']
                state.messages.append({'role':'assistant','content':answer,'sources':passages})
                st.rerun()
            except Exception as exc:
                st.error(f'Could not get an answer: {exc}')

