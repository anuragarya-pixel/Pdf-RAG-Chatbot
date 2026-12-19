"""PDF question answering with Retrieval-Augmented Generation (RAG).

Pipeline:  load PDF -> split into chunks -> embed + store in ChromaDB
           -> retrieve top-k chunks -> LLM answers using only those chunks
"""
