from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def load_files(folder_path):
    all_pages = []
    folder = Path(folder_path)

    for file in folder.glob("*.pdf"):
        pages = PyPDFLoader(file).load()
        all_pages.extend(pages)

    return all_pages