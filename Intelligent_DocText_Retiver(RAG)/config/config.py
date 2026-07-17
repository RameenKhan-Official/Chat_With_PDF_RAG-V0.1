
import os

# Hugging Face Model Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" # Small 0.5B model for fast local inference

# Chroma DB Configuration
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_collection")

# Streamlit Configuration
STREAMLIT_PORT = 8501

# Data Configuration
DATA_PATH = "data/documents/"
