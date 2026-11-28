from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


def data_embeddings(model_name , chunks, persist_directory):
    persist_directory = str(persist_directory)
    converter = OllamaEmbeddings(model=model_name)
    if Path(persist_directory).exists():
        embedded = Chroma( embedding_function = converter,persist_directory=persist_directory)
    else:
         embedded = Chroma.from_documents( documents= chunks, embedding= converter,persist_directory=persist_directory)
    return (embedded)