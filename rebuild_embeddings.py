
import json
from pathlib import Path

from qdrant_client import QdrantClient

from rag import (
    extract_document,
    split_documents,
    generate_embeddings,
    store_embeddings
)


MANIFEST_FILE = Path("documents.json")
COLLECTION_NAME = "document_chunks"


def rebuild_database():

    if not MANIFEST_FILE.exists():
        print("documents.json not found.")
        return

    with open(
        MANIFEST_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        documents = json.load(file)

    if not documents:
        print("No documents found in the manifest.")
        return

    all_extracted_documents = []

    # Step 1: Re-extract all stored documents
    for document in documents:

        stored_path = Path(document["stored_path"])

        if not stored_path.exists():
            print(f"File not found: {stored_path}")
            continue

        print(f"Processing: {document['name']}")

        extracted_data = extract_document(stored_path)

        # Restore original filename and document identity
        for item in extracted_data:

            item["metadata"]["source"] = document["name"]

            item["metadata"]["document_id"] = (
                document["document_id"]
            )

        all_extracted_documents.extend(extracted_data)

    if not all_extracted_documents:
        print("No document content was extracted.")
        return

    # Step 2: Split into chunks
    chunks = split_documents(all_extracted_documents)

    print("Total chunks:", len(chunks))

    # Step 3: Generate new 768-dimensional embeddings
    embedded_chunks = generate_embeddings(chunks)

    if not embedded_chunks:
        print("Embedding generation failed.")
        return

    print(
        "New embedding dimensions:",
        len(embedded_chunks[0]["embedding"])
    )

    # Step 4: Connect to Qdrant
    client = QdrantClient(path="./qdrant_data")

    try:

        # Delete old 384-dimensional collection
        if client.collection_exists(COLLECTION_NAME):

            client.delete_collection(
                collection_name=COLLECTION_NAME
            )

            print("Old collection deleted.")

        # Create new 768-dimensional collection
        store_embeddings(
            client,
            embedded_chunks
        )

        # Verify collection
        collection_info = client.get_collection(
            collection_name=COLLECTION_NAME
        )

        print("\nDatabase rebuild completed!")
        print(
            "Total stored vectors:",
            collection_info.points_count
        )

        print(
            "Vector configuration:",
            collection_info.config.params.vectors
        )

    finally:
        client.close()


if __name__ == "__main__":
    rebuild_database()
