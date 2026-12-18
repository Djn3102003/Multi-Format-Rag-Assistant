
import os
import pandas as pd
import pymupdf  # PyMuPDF
from fastembed import TextEmbedding
from pathlib import Path
from docx import Document
from pptx import Presentation
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
from qdrant_client import QdrantClient, models
import ollama
from functools import lru_cache


# ==========================================
# 1. PDF EXTRACTION
# ==========================================

def extract_pdf(file_path):

    extracted_data = []

    pdf_document = pymupdf.open(file_path)

    for page_number, page in enumerate(pdf_document, start=1):

        text = page.get_text("text").strip()

        if text:
            extracted_data.append({
                "text": text,
                "metadata": {
                    "source": Path(file_path).name,
                    "file_type": "pdf",
                    "page": page_number
                }
            })

    pdf_document.close()

    return extracted_data


# ==========================================
# 2. DOCX EXTRACTION
# ==========================================

def extract_docx(file_path):

    document = Document(file_path)

    content = []

    # Extract paragraphs
    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if text:
            content.append(text)

    # Extract tables
    for table in document.tables:

        for row in table.rows:

            row_data = [
                cell.text.strip()
                for cell in row.cells
            ]

            content.append(" | ".join(row_data))

    full_text = "\n".join(content)

    if not full_text.strip():
        return []

    return [{
        "text": full_text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "docx",
            "page": None
        }
    }]


# ==========================================
# 3. TXT EXTRACTION
# ==========================================

def extract_txt(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as file:

        text = file.read().strip()

    if not text:
        return []

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "txt",
            "page": None
        }
    }]


# ==========================================
# 4. MARKDOWN EXTRACTION
# ==========================================

def extract_md(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as file:

        text = file.read().strip()

    if not text:
        return []

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "md",
            "page": None
        }
    }]


# ==========================================
# 5. PPTX EXTRACTION
# ==========================================

def extract_pptx(file_path):

    presentation = Presentation(file_path)

    extracted_data = []

    for slide_number, slide in enumerate(
        presentation.slides,
        start=1
    ):

        slide_content = []

        for shape in slide.shapes:

            if shape.has_text_frame:

                text = shape.text.strip()

                if text:
                    slide_content.append(text)

            # Extract table content
            if shape.has_table:

                for row in shape.table.rows:

                    row_data = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    slide_content.append(
                        " | ".join(row_data)
                    )

        full_text = "\n".join(slide_content)

        if full_text.strip():

            extracted_data.append({
                "text": full_text,
                "metadata": {
                    "source": Path(file_path).name,
                    "file_type": "pptx",
                    "slide": slide_number
                }
            })

    return extracted_data


# ==========================================
# 6. CSV EXTRACTION
# ==========================================

def extract_csv(file_path):

    dataframe = pd.read_csv(
        file_path,
        encoding="utf-8-sig"
    )

    text = dataframe.to_string(index=False)

    if not text.strip():
        return []

    return [{
        "text": text,
        "metadata": {
            "source": Path(file_path).name,
            "file_type": "csv",
            "page": None
        }
    }]


# ==========================================
# 7. MAIN DOCUMENT EXTRACTION FUNCTION
# ==========================================

def extract_document(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            "The provided path is not a file."
        )

    extension = file_path.suffix.lower()

    extraction_functions = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
        ".md": extract_md,
        ".pptx": extract_pptx,
        ".csv": extract_csv
    }

    if extension not in extraction_functions:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    extracted_data = extraction_functions[extension](
        file_path
    )

    print(
        f"Successfully processed: {file_path.name}"
    )

    print(
        f"Extracted sections: {len(extracted_data)}"
    )

    return extracted_data



# ==========================================
# TEXT CLEANING AND CHUNKING
# ==========================================

def clean_text(text):

    # Replace multiple spaces with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = []

    for document in documents:

        cleaned_text = clean_text(document["text"])

        text_chunks = splitter.split_text(cleaned_text)

        for index, chunk_text in enumerate(text_chunks):

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    **document["metadata"],
                    "chunk_id": index
                }
            })

    return chunks


# ==========================================
# EMBEDDING GENERATION
# ==========================================

def generate_embeddings(chunks):

    if not chunks:
        return []

    # Load the embedding model
    embedding_model = TextEmbedding(
        model_name="BAAI/bge-base-en-v1.5"
    )

    # Extract text from chunks
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # Generate embeddings
    vectors = list(embedding_model.embed(texts))

    # Combine embeddings with original chunks
    embedded_chunks = []

    for chunk, vector in zip(chunks, vectors):

        embedded_chunks.append({
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "embedding": vector.tolist()
        })

    return embedded_chunks


# ==========================================
# QDRANT VECTOR DATABASE
# ==========================================

def store_embeddings(client, embedded_chunks):

    collection_name = "document_chunks"

    # Create collection if it does not exist
    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=768,
                distance=models.Distance.COSINE
            )
        )

    if not embedded_chunks:
        print("No embeddings available to store.")
        return 0

    points = []

    for chunk in embedded_chunks:

        metadata = chunk["metadata"]

        # Every chunk must belong to a uniquely identified document
        document_id = metadata.get("document_id")

        if not document_id:
            raise ValueError(
                "Missing document_id in chunk metadata. "
                "Assign a document ID before storing embeddings."
            )

        # Generate a unique ID for each document chunk
        unique_text = (
            f"{document_id}:"
            f"{metadata['source']}:"
            f"{metadata.get('page', metadata.get('slide', ''))}:"
            f"{metadata['chunk_id']}"
        )

        point_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, unique_text)
        )

        points.append(
            models.PointStruct(
                id=point_id,
                vector=chunk["embedding"],
                payload={
                    "text": chunk["text"],
                    "metadata": metadata
                }
            )
        )

    # Add vectors without deleting previously stored documents
    client.upsert(
        collection_name=collection_name,
        points=points
    )

    print("\nQdrant storage completed!")
    print("Total stored vectors:", len(points))

    return len(points)


# ==========================================
# QDRANT SIMILARITY SEARCH
# ==========================================

@lru_cache(maxsize=1)
def get_embedding_model():
    return TextEmbedding(
        model_name="BAAI/bge-base-en-v1.5"
    )



def search_similar_chunks(
    client,
    question,
    top_k=10,
    allowed_document_ids=None
):

    if not allowed_document_ids:
        return []

    embedding_model = get_embedding_model()

    query_vector = list(
        embedding_model.query_embed(question)
    )[0].tolist()

    all_results = []

    # Search each selected document separately
    for document_id in allowed_document_ids:

        search_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.document_id",
                    match=models.MatchValue(
                        value=document_id
                    )
                )
            ]
        )

        search_results = client.query_points(
            collection_name="document_chunks",
            query=query_vector,
            query_filter=search_filter,
            limit=top_k,
            with_payload=True
        )

                # Keep only reasonably relevant chunks
        relevant_results = [
            point
            for point in search_results.points
            if point.score >= 0.50
        ]

        all_results.extend(relevant_results)

    # Sort all retrieved chunks by similarity score
    all_results.sort(
        key=lambda result: result.score,
        reverse=True
    )

    return all_results





# ==========================================
# ANSWER GENERATION USING OLLAMA
# ==========================================


def get_app_setting(name, default=None):
    """
    Read a setting from Streamlit Secrets when deployed.
    Fall back to an environment variable for local/server use.
    """
    try:
        import streamlit as st

        value = st.secrets.get(name, default)
        if value is not None:
            return value
    except Exception:
        pass

    return os.getenv(name, default)


def generate_answer(question, results):

    if not results:
        return "Not available in the uploaded documents."

    context = ""

    for index, result in enumerate(results, start=1):

        metadata = result.payload["metadata"]

        context += f"""
Document Chunk {index}
Source: {metadata.get('source')}
Page: {metadata.get('page', 'N/A')}

Content:
{result.payload['text']}

"""

    prompt = f"""
You are a precise document question-answering assistant.

Answer questions strictly using the supplied document context.

IMPORTANT RULES:

1. Use ONLY information explicitly available in the context.
2. Never invent, assume, or add information from outside the documents.
3. Do not treat technologies, tools, features, modules,
   workflows, or implementation components as separate projects.
4. A project must be explicitly identified as a project
   in the document.
5. If the question asks for ALL projects, include every
   explicitly named project supported by the context.
6. Do not omit a project when its name and description
   are available in the context.
7. Do not repeat projects.
8. Do not create additional project names.
9. If the context does not contain sufficient information,
   respond exactly:
   Not available in the uploaded documents.

SPECIAL INSTRUCTION FOR PROJECT QUESTIONS:

If the question asks about projects:
- List only explicitly named standalone projects.
- Include their descriptions if available.
- Do not list RAG pipelines, Streamlit interfaces,
  technologies, or project features as separate projects
  unless the document explicitly identifies them as projects.

Use clear bullet points and simple language.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    provider = str(get_app_setting("LLM_PROVIDER", "ollama")).lower()

    if provider == "gemini":
        api_key = get_app_setting("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to Streamlit Secrets."
            )

        from google import genai
        from google.genai import types

        model_name = get_app_setting("GEMINI_MODEL", "gemini-3.8-flash")
        gemini_client = genai.Client(api_key=api_key)

        response = gemini_client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=512
            )
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response.")

        return response.text.strip()

    if provider == "ollama":
        response = ollama.chat(
            model="llama3.1:8b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={
                "temperature": 0,
                "num_predict": 512
            }
        )

        return response["message"]["content"].strip()

    raise ValueError(
        "Invalid LLM_PROVIDER. Choose either 'ollama' or 'gemini'."
    )


# ==========================================
# 8. TESTING
# ==========================================


if __name__ == "__main__":
    

    test_file = input("Enter document path: ").strip().strip('"')

    try:
        documents = extract_document(test_file)

        chunks = split_documents(documents)

        embedded_chunks = generate_embeddings(chunks)

        print("\nEmbedding generation completed!")

        print("Total embedded chunks:", len(embedded_chunks))

        


        if embedded_chunks:
            print(
                "Embedding dimensions:",
                len(embedded_chunks[0]["embedding"])
            )

            print(
                "First 5 embedding values:",
                embedded_chunks[0]["embedding"][:5]
            )

        print("\nChunking completed!")

        print("Total extracted sections:", len(documents))
        print("Total generated chunks:", len(chunks))

        
                    # Connect to local Qdrant database
        client = QdrantClient(path="./qdrant_test_data")

        try:
            store_embeddings(client, embedded_chunks)

            # Verify stored vectors
            collection_info = client.get_collection(
                collection_name="document_chunks"
            )

            print(
                "Vectors in Qdrant:",
                collection_info.points_count
            )

            # Test similarity search
            question = input("\nAsk what you need to know about this document: ")

            results = search_similar_chunks(
                client,
                question,
                top_k=5
            )

            print("\n This is the Relevant document chunks:")

            if not results:
                print("No relevant chunks found.")

            for index, result in enumerate(results, start=1):

                print(f"\n--- Result {index} ---")

                print("Similarity score:", result.score)

                print("Metadata:", result.payload["metadata"])

                print("Text:", result.payload["text"])

                        # Generate final answer
            answer = generate_answer(question, results)

            print("************************************************")

            print("\nYour Answer:", answer)


        finally:
            client.close()

        if chunks:
            print("\nFirst chunk metadata:")
            print(chunks[0]["metadata"])

            print("\nFirst chunk text:")
            print(chunks[0]["text"])

    except Exception as error:
        print(f"\nError: {error}")
