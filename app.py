import streamlit as st
import json
import hashlib
import uuid

from pathlib import Path
from datetime import datetime, timezone

from qdrant_client import QdrantClient, models

from rag import (
    extract_document,
    split_documents,
    generate_embeddings,
    store_embeddings,
    search_similar_chunks,
    generate_answer
)


# ==========================================
# 1. PAGE CONFIGURATION AND UI STYLE
# ==========================================

st.set_page_config(
    page_title="Multi-Format RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        .hero {
            padding: 1.5rem 1.7rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 16px;
            margin-bottom: 1.3rem;
            background: linear-gradient(
                120deg,
                rgba(70, 110, 180, 0.13),
                rgba(70, 180, 160, 0.08)
            );
        }

        .hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
        }

        .hero p {
            margin: 0;
            opacity: 0.78;
            font-size: 1rem;
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.22);
            padding: 0.8rem 1rem;
            border-radius: 12px;
        }

        div.stButton > button {
            border-radius: 9px;
            min-height: 2.6rem;
        }

        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(128, 128, 128, 0.18);
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
        <h1>📚 Multi-Format RAG Assistant</h1>
        <p>Upload your documents, ask questions, and get answers grounded
        in your files.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 2. FILE AND DATABASE CONFIGURATION
# ==========================================

UPLOADS_DIR = Path("uploads")
MANIFEST_FILE = Path("documents.json")
COLLECTION_NAME = "document_chunks"

UPLOADS_DIR.mkdir(exist_ok=True)


# ==========================================
# 3. DOCUMENT MANIFEST FUNCTIONS
# ==========================================

def load_documents():
    if not MANIFEST_FILE.exists():
        return []

    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        st.error("Could not read documents.json.")
        return []


def save_documents(documents):
    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=4)


def calculate_file_hash(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()


# ==========================================
# 4. QDRANT CONNECTION
# ==========================================

@st.cache_resource
def get_qdrant_client():
    return QdrantClient(path="./qdrant_data")


client = get_qdrant_client()
# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


# ==========================================
# 5. DOCUMENT PROCESSING FUNCTION
# ==========================================

def process_uploaded_documents(uploaded_files):
    existing_documents = load_documents()

    existing_hashes = {
        document["file_hash"]
        for document in existing_documents
    }

    new_documents = []
    all_documents = []
    skipped_files = []

    with st.spinner("Extracting, chunking and indexing your documents..."):
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            file_hash = calculate_file_hash(file_bytes)

            # Skip duplicate file content
            if file_hash in existing_hashes:
                skipped_files.append(uploaded_file.name)
                continue

            document_id = str(uuid.uuid4())
            extension = Path(uploaded_file.name).suffix.lower()

            stored_path = UPLOADS_DIR / f"{document_id}{extension}"

            with open(stored_path, "wb") as file:
                file.write(file_bytes)

            extracted_data = extract_document(stored_path)

            if not extracted_data:
                stored_path.unlink(missing_ok=True)
                st.warning(f"No text could be extracted from {uploaded_file.name}.")
                continue

            # Keep the original filename in Qdrant metadata
            for item in extracted_data:
                item["metadata"]["source"] = uploaded_file.name
                item["metadata"]["document_id"] = document_id

            all_documents.extend(extracted_data)

            new_documents.append({
                "document_id": document_id,
                "name": uploaded_file.name,
                "file_hash": file_hash,
                "stored_path": str(stored_path),
                "uploaded_at": datetime.now(timezone.utc).isoformat()
            })

            existing_hashes.add(file_hash)

        chunks = split_documents(all_documents)
        embedded_chunks = generate_embeddings(chunks)

        if embedded_chunks:
            store_embeddings(client, embedded_chunks)

            for document in new_documents:
                document["chunk_count"] = sum(
                    1
                    for chunk in chunks
                    if chunk["metadata"]["document_id"] == document["document_id"]
                )

            existing_documents.extend(new_documents)
            save_documents(existing_documents)

           

            st.success("Documents processed and indexed successfully.")

            col1, col2, col3 = st.columns(3)
            col1.metric("New documents", len(new_documents))
            col2.metric("Text chunks", len(chunks))
            col3.metric("Stored vectors", len(embedded_chunks))

        elif not new_documents:
            st.info("No new documents were added. The selected files may already exist.")

        else:
            st.warning("No searchable text was generated from the uploaded files.")

        if skipped_files:
            st.info("Duplicate files skipped: " + ", ".join(skipped_files))


# ==========================================
# 6. SIDEBAR: UPLOAD AND DOCUMENT MANAGEMENT
# ==========================================

with st.sidebar:
    st.header("📁 Knowledge Base")
    st.caption("Add documents that the assistant can search.")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md", "pptx", "csv"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, MD, PPTX and CSV."
    )

    if st.button("⚙️ Process Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one document.")
        else:
            try:
                process_uploaded_documents(uploaded_files)
            except Exception as error:
                st.error(f"Error processing documents: {error}")

    st.divider()

    documents = load_documents()
    total_chunks = sum(
        document.get("chunk_count", 0)
        for document in documents
    )

    st.subheader("Your documents")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Files", len(documents))
    metric_col2.metric("Chunks", total_chunks)

    if documents:
        for document in documents:
            with st.expander(f"📄 {document['name']}"):
                st.caption(f"Chunks: {document.get('chunk_count', 0)}")
                st.caption(f"ID: {document['document_id'][:8]}")

        st.divider()
        st.subheader("🗑️ Remove a document")

        delete_options = {
            f"{document['name']} ({document['document_id'][:8]})":
                document["document_id"]
            for document in documents
        }

        selected_to_delete = st.selectbox(
            "Select a document",
            options=list(delete_options.keys()),
            key="delete_document_select"
        )

        if st.button("Delete selected document", use_container_width=True):
            document_id = delete_options[selected_to_delete]

            document_to_delete = next(
                (
                    document
                    for document in documents
                    if document["document_id"] == document_id
                ),
                None
            )

            try:
                # Delete only vectors belonging to this document
                if client.collection_exists(COLLECTION_NAME):
                    client.delete(
                        collection_name=COLLECTION_NAME,
                        points_selector=models.FilterSelector(
                            filter=models.Filter(
                                must=[
                                    models.FieldCondition(
                                        key="metadata.document_id",
                                        match=models.MatchValue(value=document_id)
                                    )
                                ]
                            )
                        )
                    )

                # Delete the saved source file
                if document_to_delete:
                    stored_path = Path(document_to_delete["stored_path"])
                    stored_path.unlink(missing_ok=True)

                remaining_documents = [
                    document
                    for document in documents
                    if document["document_id"] != document_id
                ]
                save_documents(remaining_documents)

               

                st.success("Document and its vectors deleted.")
                st.rerun()

            except Exception as error:
                st.error(f"Error deleting document: {error}")
    else:
        st.info("No documents added yet. Upload your first document above.")

    st.divider()
    st.caption("Powered by Streamlit · Qdrant · FastEmbed · Ollama")


# ==========================================
# 7. MAIN AREA: DOCUMENT QUESTION ANSWERING
# ==========================================

documents = load_documents()

st.subheader("💬 Ask your documents")
st.write(
    "Select the files you want to search, then enter a question. "
    "Answers are generated using the content retrieved from those files."
)

if documents:
    document_options = {
        f"{document['name']} ({document['document_id'][:8]})":
            document["document_id"]
        for document in documents
    }

    selected_labels = st.multiselect(
        "Search within",
        options=list(document_options.keys()),
        default=list(document_options.keys()),
        help="Choose one or more documents for the assistant to search."
    )

    selected_document_ids = [
        document_options[label]
        for label in selected_labels
    ]

    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="Example: Explain the uses of computer networks..."
        )
        submitted = st.form_submit_button(
            "🔍 Get answer",
            type="primary",
            use_container_width=True
        )

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        elif not selected_document_ids:
            st.warning("Please select at least one document.")
        else:
            try:
                with st.spinner("Searching your documents and generating an answer..."):
                    results = search_similar_chunks(
                        client,
                        question,
                        top_k=10,
                        allowed_document_ids=selected_document_ids
                    )

                    answer = generate_answer(question, results)
                    # Save question, answer and retrieved chunks
                    st.session_state["chat_history"].append({
                        "question": question,
                        "answer": answer,
                        "results": results
                    })

            except Exception as error:
                st.error(f"Error generating answer: {error}")

   # ==========================================
# CHAT HISTORY DISPLAY
# ==========================================

if st.session_state["chat_history"]:

    st.divider()

    col1, col2 = st.columns([5, 1])

    with col1:
        st.subheader("💬 Conversation History")

    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state["chat_history"] = []
            st.rerun()

    # Display conversations in chronological order
    for index, chat in enumerate(
        st.session_state["chat_history"],
        start=1
    ):

        with st.chat_message("user"):
            st.markdown(chat["question"])

        with st.chat_message("assistant"):
            st.markdown(chat["answer"])

            retrieved_results = chat["results"]

            with st.expander(
                f"📖 Retrieved Document Chunks "
                f"({len(retrieved_results)})"
            ):

                if retrieved_results:

                    for chunk_index, result in enumerate(
                        retrieved_results,
                        start=1
                    ):

                        metadata = result.payload.get(
                            "metadata", {}
                        )

                        st.markdown(
                            f"**Chunk {chunk_index}**"
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.caption(
                            f"Source: {metadata.get('source', 'Unknown')}"
                        )

                        col2.caption(
                            f"Page/Slide: "
                            f"{metadata.get('page', metadata.get('slide', 'N/A'))}"
                        )

                        col3.caption(
                            f"Similarity: {result.score:.4f}"
                        )

                        st.write(
                            result.payload.get("text", "")
                        )

                        st.divider()

# ==========================================
# 8. FOOTER
# ==========================================

st.divider()
st.caption(
    "Multi-Format RAG Assistant | Answers are grounded in your uploaded documents."
)
