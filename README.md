
# Academic Document Assistant: Multi-Agent RAG / Akademik Doküman Asistanı: Çoklu Ajanlı RAG

## English

A multi-agent Retrieval-Augmented Generation (RAG) system designed to parse, index, query, and verify information from academic PDF documents with cited sources.

### Project Overview

Academic papers often contain complex layouts such as multi-column text, tables, and dense technical terminology. This project aims to build an end-to-end assistant capable of answering user queries accurately while minimizing hallucinations through a multi-agent verification workflow.

### Core Modules & Team Responsibilities

1. **Parsing & Chunking:** Extracting structured text from academic PDFs and splitting content into meaningful chunks.
2. **Vector DB & Retrieval:** Generating embeddings, storing vectors in a vector database (`FAISS` / `Chroma`), and retrieving relevant passages.
3. **Retrieval & Fact-Check Agent:** Validating retrieved context and checking generated answers against source documents to prevent hallucinations.
4. **Synthesis Agent & Multi-Agent Flow:** Synthesizing coherent, source-backed academic responses and orchestrating agent communication.
5. **UI, Integration & Evaluation:** Integrating all modules into a user-friendly interface (`Streamlit` / `Gradio`) and evaluating system performance across test papers.

### Tech Stack (Planned)

- **Language:** Python
- **RAG & Agent Orchestration:** LangChain / LangGraph / CrewAI
- **Vector Store:** FAISS / Chroma
- **LLM API:** Gemini API / OpenAI API
- **Interface:** Streamlit / Gradio

### Getting Started

1. Clone the repository:
   ```bash
   git clone [https://github.com/ozlemsertkaya/academic-doc-assistant-rag.git](https://github.com/ozlemsertkaya/academic-doc-assistant-rag.git)
   cd academic-doc-assistant-rag
