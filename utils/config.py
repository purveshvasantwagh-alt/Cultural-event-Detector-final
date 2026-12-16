import os
import torch

# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

# =========================================================
# DEVICE CONFIGURATION
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDER_DEVICE = "cpu"

# =========================================================
# DATA DIRECTORIES
# =========================================================

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
TEST_IMAGE_DIR = os.path.join(DATA_DIR, "test_images")

# =========================================================
# MAIN DATA FILE
# =========================================================

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "cultural_knowledge_sanitized.patched.json")

# =========================================================
# VECTOR DATABASE PATHS
# =========================================================

VECTOR_DB_DIR = os.path.join(PROJECT_ROOT, "vector_db")
FAISS_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "faiss_index.index")
METADATA_PATH = os.path.join(VECTOR_DB_DIR, "metadata.pkl")

# =========================================================
# MODEL DIRECTORY
# =========================================================

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LLAVA_OFFLOAD_DIR = os.path.join(MODELS_DIR, "llava_offload")

# =========================================================
# EMBEDDING MODEL CONFIG
# =========================================================

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512
TEXT_EMBEDDING_BATCH_SIZE = 16

# =========================================================
# VLM CONFIGURATION
# =========================================================

VLM_MODEL_NAME = "llava-hf/llava-1.5-7b-hf"
VLM_USE_4BIT = True
VLM_MAX_MEMORY_GPU = "13GiB"
VLM_MAX_MEMORY_CPU = "24GiB"

# Default decoding budget used by LLaVAInference.
MAX_NEW_TOKENS = 48
TEMPERATURE = 0.1
TOP_P = 0.9

# Separate budgets for fair baseline vs RAG comparison.
BASELINE_MAX_NEW_TOKENS = 24
RAG_MAX_NEW_TOKENS = 48

# =========================================================
# RETRIEVAL CONFIG
# =========================================================

TOP_K_RETRIEVAL = 2
SIMILARITY_THRESHOLD = 0.12
RETRIEVAL_CANDIDATE_MULTIPLIER = 8

# Not used: retrieval is image-only (see retrieval/embedder.py).

RETRIEVAL_TEXT_WEIGHT_DEFAULT = 0.98
RETRIEVAL_IMAGE_WEIGHT_DEFAULT = 0.02

# Keep prompts compact enough for a 7B model on T4.
MAX_RETRIEVAL_CONTEXT_ITEMS = 2
MAX_RETRIEVAL_CONTEXT_CHARS = 1600

# =========================================================
# KNOWLEDGE BASE CONFIG
# =========================================================

KNOWLEDGE_BASE_PATH = os.path.join(PROCESSED_DATA_DIR, "cultural_chunks.json")

# =========================================================
# APPLICATION CONFIG
# =========================================================

APP_TITLE = "Culture-Aware Multimodal RAG"
APP_DESCRIPTION = """
Culture-Aware Multimodal RAG System
for Improving Cultural Understanding
in Vision-Language Models
"""

# =========================================================
# CREATE REQUIRED DIRECTORIES
# =========================================================

REQUIRED_DIRS = [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    TEST_IMAGE_DIR,
    VECTOR_DB_DIR,
    MODELS_DIR,
    LLAVA_OFFLOAD_DIR,
]

for directory in REQUIRED_DIRS:
    os.makedirs(directory, exist_ok=True)

# =========================================================
# DEBUG MODE
# =========================================================

DEBUG = True

if __name__ == "__main__":
    print("\n===== CONFIG TEST =====\n")
    print("PROJECT ROOT:", PROJECT_ROOT)
    print("DEVICE:", DEVICE)
    print("EMBEDDER DEVICE:", EMBEDDER_DEVICE)
    print("DATA PATH:", DATA_PATH)
    print("FAISS INDEX PATH:", FAISS_INDEX_PATH)
    print("METADATA PATH:", METADATA_PATH)
    print("EMBEDDING DIM:", EMBEDDING_DIM)
    print("CLIP MODEL:", CLIP_MODEL_NAME)
    print("VLM MODEL:", VLM_MODEL_NAME)
    print("VLM USE 4BIT:", VLM_USE_4BIT)
    print("MAX NEW TOKENS:", MAX_NEW_TOKENS)
    print("BASELINE MAX NEW TOKENS:", BASELINE_MAX_NEW_TOKENS)
    print("RAG MAX NEW TOKENS:", RAG_MAX_NEW_TOKENS)
    print("=======================\n")