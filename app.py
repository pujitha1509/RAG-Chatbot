import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import os
import tempfile
import numpy as np
from typing import List, Tuple
from PyPDF2 import PdfReader
import docx
from pptx import Presentation
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq, GroqError

############################################
# Config
############################################
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", None)

############################################
# Utilities: file -> text
############################################
def pdf_to_text(file_bytes: bytes) -> str:
    # Handle empty uploads
    if not file_bytes:
        return ""

    # Write bytes to a temporary file first, then open with PdfReader
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        tmp_name = tmp.name

    try:
        reader = PdfReader(tmp_name)
        pages = [p.extract_text() or "" for p in reader.pages]
        text = "\n".join(pages)
        # Fix common OCR / PDF extraction issue where characters are spaced out: "t h i s"
        return fix_spaced_text(text)
    except Exception:
        # If PyPDF2 cannot read the file (empty/corrupt), return empty string
        return ""
    finally:
        try:
            os.unlink(tmp_name)
        except Exception:
            pass

def docx_to_text(file_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        doc = docx.Document(tmp.name)
        texts = [p.text for p in doc.paragraphs]
    os.unlink(tmp.name)
    return "\n".join(texts)

def pptx_to_text(file_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pptx") as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        prs = Presentation(tmp.name)
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    texts.append(shape.text)
    os.unlink(tmp.name)
    return "\n".join(texts)

def txt_to_text(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")

def extract_text_from_file(uploaded_file) -> str:
    data = uploaded_file.read()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return pdf_to_text(data)
    elif name.endswith(".docx"):
        return docx_to_text(data)
    elif name.endswith(".pptx") or name.endswith(".ppt"):
        return pptx_to_text(data)
    elif name.endswith(".txt"):
        return txt_to_text(data)
    else:
        return txt_to_text(data)

############################################
# Chunking
############################################
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", " ").replace("\n", " ")
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk_tokens = tokens[i:i+chunk_size]
        chunks.append(" ".join(chunk_tokens))
        i += chunk_size - overlap
    return chunks


def fix_spaced_text(text: str) -> str:
    """Collapse sequences of single-letter tokens that were split by spaces (e.g. "t h i s")

    Heuristic: find runs of space-separated single letters of length >=4 and join them.
    """
    if not text:
        return text

    tokens = text.split()
    out_tokens = []
    i = 0
    while i < len(tokens):
        # If token is a single character letter, try to detect a run
        if len(tokens[i]) == 1 and tokens[i].isalpha():
            j = i
            run = []
            while j < len(tokens) and len(tokens[j]) == 1 and tokens[j].isalpha():
                run.append(tokens[j])
                j += 1
            # If the run is long, collapse it into a single word
            if len(run) >= 4:
                out_tokens.append("".join(run))
                i = j
                continue
            else:
                # Not a long run, keep tokens as-is
                out_tokens.extend(run)
                i = j
                continue
        else:
            out_tokens.append(tokens[i])
            i += 1

    return " ".join(out_tokens)

############################################
# Embeddings + FAISS
############################################
@st.cache_resource(show_spinner=False)
def load_embed_model(name=EMBED_MODEL_NAME):
    return SentenceTransformer(name)

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index

def encode_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    emb = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    faiss.normalize_L2(emb)
    return emb

############################################
# Retriever
############################################
def retrieve(query: str, embed_model: SentenceTransformer, index: faiss.IndexFlatIP, docs: List[str], k=TOP_K) -> List[Tuple[str, float]]:
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    results = []
    for idx, score in zip(I[0], D[0]):
        if idx < 0 or idx >= len(docs):
            continue
        results.append((docs[idx], float(score)))
    return results

############################################
# Groq Generation
############################################
@st.cache_resource(show_spinner=False)
def load_groq_client():
    # Prefer a session-provided API key (entered into the sidebar) over the environment variable
    api_key = st.session_state.get("groq_api_key") or GROQ_API_KEY
    if not api_key:
        st.error("Set GROQ_API_KEY as environment variable or provide one in the sidebar.")
        return None
    return Groq(api_key=api_key)

def generate_answer_groq(client: Groq, question: str, contexts: List[str], model: str = DEFAULT_GROQ_MODEL) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant answering based on the provided context."},
        {"role": "user", "content": (
            "Context from documents:\n\n" + "\n\n---\n\n".join(contexts) +
            f"\n\nQuestion: {question}\nAnswer concisely and only from the given context."
        )}
    ]
    try:
        resp = client.chat.completions.create(
            messages=messages,
            model=model,
            max_tokens=1024,
            temperature=0.0,
        )
    except GroqError as e:
        return f"Groq API error: {e}"

    # The SDK returns a ChatCompletion object (not a dict). Extract safely.
    try:
        if hasattr(resp, "choices") and resp.choices:
            first_choice = resp.choices[0]
            # Choice.message is a ChatCompletionMessage with .content
            content = getattr(getattr(first_choice, "message", None), "content", None)
            return content or ""
        # Fallback: string representation
        return str(resp)
    except Exception:
        return str(resp)

############################################
# Streamlit App
############################################
st.set_page_config(page_title="RAG Chatbot (Groq)", layout="wide")
st.title("📚 Document-based RAG Chatbot using Groq LLM")

st.sidebar.header("Settings")
top_k = st.sidebar.slider("Top K retrieval", 1, 10, TOP_K)
# Allow choosing which Groq model to use (helps when a model is decommissioned)
selected_model = st.sidebar.text_input("Groq model", value=st.session_state.get("groq_model", DEFAULT_GROQ_MODEL))
st.session_state["groq_model"] = selected_model

# Allow the user to provide a Groq API key for the session if the environment variable isn't set.
if not GROQ_API_KEY:
    st.sidebar.info("GROQ_API_KEY not set. You can paste a key here to use for this session.")
    groq_key_input = st.sidebar.text_input("Groq API Key (session)", type="password")
    if groq_key_input:
        st.session_state["groq_api_key"] = groq_key_input
        st.sidebar.success("Groq API key stored for this session.")
else:
    st.sidebar.write("GROQ_API_KEY loaded from environment.")

# Clear history button
if st.sidebar.button("Clear conversation history"):
    st.session_state["chat_history"] = []
    st.sidebar.success("Conversation history cleared.")

if "docs" not in st.session_state:
    st.session_state.docs = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "index" not in st.session_state:
    st.session_state.index = None

# Initialize chat history to persist Q&A in the session
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []  # list of (question, answer)

st.header("Upload your documents")
uploaded_files = st.file_uploader("Upload PDF, DOCX, PPTX, or TXT files", accept_multiple_files=True, type=['pdf','docx','pptx','txt'])

if uploaded_files:
    new_docs = []
    for f in uploaded_files:
        text = extract_text_from_file(f)
        chunks = chunk_text(text)
        new_docs.extend(chunks)
        st.write(f"✅ Processed {f.name} into {len(chunks)} chunks.")

    embed_model = load_embed_model()
    new_embs = encode_texts(embed_model, new_docs)

    if st.session_state.embeddings is None:
        st.session_state.embeddings = new_embs
        st.session_state.docs = new_docs
    else:
        st.session_state.embeddings = np.vstack([st.session_state.embeddings, new_embs])
        st.session_state.docs.extend(new_docs)
    st.session_state.index = build_faiss_index(st.session_state.embeddings)
    st.success("Documents indexed.")

st.header("Ask a question")
with st.form("qa_form"):
    query = st.text_input("Enter your question about the documents")
    submit = st.form_submit_button("Get Answer")

    # Display previous Q&A history (if any)
    if st.session_state["chat_history"]:
        st.subheader("Conversation history")
        for q, a in st.session_state["chat_history"]:
            st.markdown(f"**Q:** {q}")
            st.write(a)
        st.write("---")

    if submit:
        # Check for API key (either env or session) and indexed documents
        if not (st.session_state.get("groq_api_key") or GROQ_API_KEY):
            st.error("Set GROQ_API_KEY environment variable or provide one in the sidebar.")
        elif not query:
            st.warning("Enter a question.")
        elif st.session_state.index is None:
            st.warning("Upload and index some documents first.")
        else:
            embed_model = load_embed_model()
            results = retrieve(query, embed_model, st.session_state.index, st.session_state.docs, k=top_k)
            if len(results) == 0:
                st.write("No relevant results found.")
            else:
                # The following UI lines have been commented out to hide verbose retrieved passages
                # st.subheader("Top Retrieved Passages")
                # for idx, (txt, score) in enumerate(results):
                #     st.markdown(f"**Result {idx+1} (score: {score:.4f})**")
                #     st.write(txt[:800] + ("..." if len(txt) > 800 else ""))
                # Instead, we only collect the contexts to send to the model
                contexts = [r[0] for r in results]
                groq_client = load_groq_client()
                if groq_client:
                    with st.spinner("Querying Groq LLM..."):
                        answer = generate_answer_groq(groq_client, query, contexts, model=st.session_state.get("groq_model", DEFAULT_GROQ_MODEL))
                    st.subheader("Answer")
                    st.write(answer)

                    # Append the Q&A to chat history
                    st.session_state["chat_history"].append((query, answer))
