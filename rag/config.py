"""Default settings for the RAG pipeline.

Every value here can be changed from the Streamlit sidebar or the evaluation
script, so these are just sensible starting points.
"""

# Chunking: how the PDF text is cut up before embedding.
CHUNK_SIZE = 800  # characters per chunk
CHUNK_OVERLAP = 100  # characters shared between neighbouring chunks

# Retrieval: how many chunks are passed to the LLM for each question.
TOP_K = 4

# Embeddings run locally (no API key needed) with FastEmbed + ONNX.
# The model (~70 MB) is downloaded once on first use.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# LLMs served by Groq (see https://console.groq.com/docs/models).
GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
DEFAULT_GROQ_MODEL = GROQ_MODELS[0]
TEMPERATURE = 0.0  # 0 = stick closely to the retrieved text
