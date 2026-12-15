 📚 Multi-Format RAG Assistant

A document-based Question Answering application built using *Python, Streamlit, LangChain, Qdrant, FastEmbed, and Ollama*<img width="1788" height="816" alt="Screenshot 2026-12-15 140440" src="https://github.com/user-attachments/assets/53d7375d-20df-4107-a898-85913138a522" />
<img width="1788" height="816" alt="Screenshot 2026-12-15 140440" src="https://github.com/user-attachments/assets/9bd3d1a6-a16f-4b8d-8111-b5d23a30b1fa" />
.

The application allows users to upload documents in multiple formats, extract their contents, store document embeddings in a vector database, and ask questions using a locally running Large Language Model (LLM).

The system generates answers based on the uploaded documents. If the requested information is not available, it responds with:

> Not available in the uploaded documents.

 🚀 Features

- **Multi-format document support:** Upload PDF, DOCX, TXT, MD, PPTX, and CSV files.
- **Text extraction:** Extract text and relevant content from uploaded documents.
- **Text chunking:** Split extracted content into smaller chunks using LangChain.
- **Vector embeddings:** Generate document embeddings using FastEmbed.
- **Vector database:** Store and retrieve document embeddings using Qdrant.
- **Semantic search:** Retrieve relevant document chunks based on user questions.
- **AI-powered answers:** Generate contextual answers using Ollama and Llama 3.1.
- **Document selection:** Select individual documents for question answering.
- **Duplicate detection:** Prevent duplicate document uploads.
- **Document management:** Delete individual uploaded documents.
- **Chat history:** View previous questions and generated answers during the session.
- **Source retrieval:** Display relevant document chunks used to generate answers.
- **Fallback response:** Return a predefined message when the answer is unavailable in the uploaded documents.

 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Frontend and user interface |
| LangChain | Text splitting and chunking |
| FastEmbed | Text embedding generation |
| Qdrant | Vector database |
| Ollama | Local LLM execution |
| Llama 3.1 (8B) | Answer generation |
| PyMuPDF | PDF text extraction |
| python-docx | DOCX text extraction |
| python-pptx | PPTX text extraction |
| Pandas | CSV processing |

 🏗️ System Architecture

```text
             User
              |
              v
       Streamlit Interface
              |
              v
       Upload Documents
              |
              v
       Document Extraction
              |
              v
         Text Chunking
              |
              v
       FastEmbed Embeddings
              |
              v
        Qdrant Database
              |
              |
User Question |
      |       |
      v       v
  Query Embedding
              |
              v
       Semantic Search
              |
              v
     Relevant Document Chunks
              |
              v
       Ollama - Llama 3.1
              |
              v
       Generated Answer
              |
              v
       Streamlit Interface
```

 ⚙️ How It Works

1. The user uploads documents through the Streamlit interface.
2. The application extracts text from the uploaded files.
3. Extracted text is divided into smaller chunks.
4. FastEmbed generates vector embeddings for each chunk.
5. The embeddings and document metadata are stored in Qdrant.
6. When the user asks a question, the application generates a query embedding.
7. Qdrant retrieves relevant document chunks using semantic similarity.
8. The retrieved context is passed to the Ollama LLM.
9. The LLM generates an answer based on the retrieved document context.
10. If the answer cannot be found in the retrieved context, the application returns the fallback response.

 📂 Supported File Formats

| File Format | Extension |
|---|---|
| PDF | `.pdf` |
| Word Document | `.docx` |
| Text File | `.txt` |
| Markdown | `.md` |
| PowerPoint | `.pptx` |
| CSV | `.csv` |

 📁 Project Structure

```text
Multi-Format-RAG/
│
├── .github/
├── .gitignore
├── README.md
├── app.py
├── rag.py
├── rebuild_embeddings.py
└── requirements.txt
```

Main files:

- `app.py` – Streamlit application and user interface.
- `rag.py` – Document extraction, chunking, embedding, retrieval, and answer generation logic.
- `rebuild_embeddings.py` – Rebuilds document embeddings and Qdrant storage.
- `requirements.txt` – Python dependencies.
- `documents.json` – Document metadata and manifest.

 💻 Installation and Setup

 1. Clone the repository

```bash
git clone https://github.com/Djn3102003/Multi-Format-Rag-Assistant.git
cd Multi-Format-Rag-Assistant
```

 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows Git Bash:

```bash
source venv/Scripts/activate
```

 4. Install dependencies

```bash
pip install -r requirements.txt
```

 5. Install Ollama

Download and install Ollama:

https://ollama.com/download

 6. Download the LLM

```bash
ollama pull llama3.1:8b
```

Ensure the Ollama service is running before using the application.

 7. Run the application

```bash
streamlit run app.py
```

The application will open in your default browser.

 🎯 Project Objective

The objective of this project is to build a multi-format document question-answering system using Retrieval-Augmented Generation (RAG).

It demonstrates how document extraction, text chunking, vector embeddings, semantic search, and Large Language Models can be integrated to provide context-aware answers from user-uploaded documents.

 👨‍💻 Author

Dhananjayan M

GitHub: https://github.com/Djn3102003

---
Screenshots for your reference.
<img width="1808" height="872" alt="Screenshot 2026-12-15 112353" src="https://github.com/user-attachments/assets/e7e76c50-dc0c-4ee9-8806-e54e8164ba04" />
<img width="1812" height="876" alt="Screenshot 2026-12-15 112508" src="https://github.com/user-attachments/assets/82a43f3c-7725-4bb4-99aa-b74157fe776d" />
<img width="1788" height="816" alt="Screenshot 2026-12-15 140440" src="https://github.com/user-attachments/assets/643f30d4-8806-4f2e-a0de-f3a6f1ed1c79" />



⭐ If you find this project useful, consider giving it a star on GitHub.
