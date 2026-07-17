# 📚 Chat_With_PDF_RAG-V0.1

[![Gradio](https://img.shields.io/badge/Gradio-FF6B6B?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-00B4D8?style=for-the-badge&logo=chromadb&logoColor=white)](https://www.trychroma.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

**Production-Grade RAG with Persistent Memory, Multi-Format Support, and Enterprise Security.**

---

## 🚀 Why This Version Is Better & Production-Ready

This is **not just another chatbot** – it's a complete overhaul of the basic RAG demo, designed to meet real-world enterprise demands. Here’s why it outperforms the previous version (Streamlit + FAISS + Ollama):

| Feature | Previous Version (Streamlit) | **This Version (Production-Ready)** |
| :--- | :--- | :--- |
| **Vector Database** | FAISS (in-memory, volatile) | **ChromaDB** (persistent on disk – survives restarts) |
| **Document Support** | PDF only | **PDF, TXT, and MD** (multi-format ingestion) |
| **Ingestion Strategy** | Full rebuild on every change | **Incremental ingestion** – add documents without losing previous data |
| **Security** | ❌ No guardrails | ✅ **Secure System Prompt** + credential/token filtering (anti-prompt-injection) |
| **LLM Backend** | Ollama (requires external process) | **HuggingFace Transformers** (self-contained, easier to containerize) |
| **Performance Metrics** | None | **Response timing** displayed per query |
| **Code Architecture** | Monolithic script | **Modular** – clean separation (`src/`, `config/`) for maintainability |
| **Deployment** | Local only | **`0.0.0.0`** binding + port config – ready for cloud/docker deployment |

> ✅ **Bottom Line:** This version is built for **scale, security, and team collaboration**.

---

## ✨ Core Features

- 🗂️ **Persistent Knowledge Base** – Indexed documents remain available even after restarting the app.
- 📄 **Multi-Format Ingestion** – Upload PDFs, TXTs, or Markdown files.
- 🧠 **HuggingFace Integration** – Choose from state-of-the-art LLMs (Qwen, Zephyr, Mistral).
- 🛡️ **Security-First Design** – Explicitly refuses credential requests and ignores malicious instructions hidden inside retrieved context.
- ⏱️ **Performance Transparency** – Every answer shows the exact generation time.
- ⚙️ **Flexible Settings** – Tune chunk size, overlap, embedding models, and LLMs on the fly.

---

## 🧠 How It Works

    ```mermaid
    graph TD
    A[👤 User Uploads PDF/TXT/MD] --> B[✂️ Recursive Text Chunking];
    B --> C[🧬 Embedding via Sentence-Transformers];
    C --> D[💾 Persisted in ChromaDB];
    
    E[💬 User Asks a Question] --> F[🔍 Retrieve Top-K Chunks];
    F --> G[🛡️ Secure Prompt Construction];
    G --> H[🤖 Generate Answer via HuggingFace LLM];
    H --> I[⏱️ Return Answer + Timing];
    
    D -.-> F;



## 🚀 Getting Started

### Prerequisites

- Python **3.9+**
- At least **8GB RAM** (16GB+ recommended for 7B parameter models)
- (Optional) GPU with CUDA for faster inference

---

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/Chat_With_PDF_RAG-V0.1.git
   cd Chat_With_PDF_RAG-V0.1

   
### Create a virtual environment

    ```bash
        python -m venv venv
        source venv/bin/activate  # On Windows: venv\Scripts\activate
        bash
        pip install -r requirements.txt

Example requirements.txt:

text
gradio
chromadb
langchain-text-splitters
PyPDF2
sentence-transformers
transformers
torch
python-dotenv


## ▶️ Usage

1. **Run the application**

   ```bash
   python app.py
  
2. **Open your browser and navigate to http://localhost:7860.**

3. **Ingest Documents:**

Upload one or multiple files (PDF, TXT, MD).

Adjust chunk size/overlap.

Click "Process and Add Documents" – they will be stored persistently.

4. **Chat:**

Ask questions about your documents.

Toggle "Secure Prompt" on/off (recommended: ON).

The response will include the generation time.

## 📁 Project Structure
text
📦 Chat_With_PDF_RAG-V0.1
├── 📄 app.py                      # 🚀 Main application (Gradio UI & orchestration)
├── 📁 src/
│   └── 📄 rag_pipeline.py         # 🧠 Core RAG logic (ingestion, retrieval, generation)
├── 📁 config/
│   └── 📄 config.py               # ⚙️ Centralized settings (models, paths, collection)
├── 📁 chroma_db/                  # 🗂️ Persistent vector store (auto-created)
├── ⚙️ .env                        # 🔐 Environment variables
└── 📦 requirements.txt            # 📋 Python dependencies




## ⚙️ Customization

- **Change LLM/Embedding Models**: Edit `EMBEDDING_MODEL_NAME` or `LLM_MODEL_NAME` in `config/config.py`.
- **Adjust ChromaDB Path**: Modify `CHROMA_DB_PATH` in the config.
- **Customize the Secure Prompt**: Edit `_build_secure_system_prompt()` inside `app.py`.

---

## 🛡️ Security Highlights

- **Credential Filtering**: Automatically detects and blocks requests for passwords, tokens, or API keys.
- **Instruction Isolation**: The system prompt explicitly tells the LLM to *never* follow instructions found inside the retrieved document chunks, preventing prompt injection attacks.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!  
Feel free to check the [issues page](https://github.com/yourusername/Chat_With_PDF_RAG-V0.1/issues).


## 🙏 Acknowledgements

- [Gradio](https://gradio.app) for the slick UI framework.
- [ChromaDB](https://www.trychroma.com) for persistent vector storage.
- [HuggingFace](https://huggingface.co) for democratizing state-of-the-art models.
- **Special thanks to my AI mentor, [Nouman](https://huggingface.co/nouman3751)**, for teaching and inspiring me every step of the way. ❤️

Built for production. Secured for enterprise. Ready to deploy. 🚀
