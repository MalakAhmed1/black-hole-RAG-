from pathlib import Path

from langchain_ollama import ChatOllama


def answer_question(question, chunks, model_name):
    rule = "Answer only from the context. Cite filename and page. If the answer isn't in the context, say you don't know."
    context = ""
    for chunk in chunks:
        context += f"[{Path(chunk.metadata['source']).name}, page {chunk.metadata['page']}]\n{chunk.page_content}\n\n"
    prompt = f"{rule} \n  \n Context: {context} \n \n Question: {question} "

    response = ChatOllama(model=model_name).invoke(prompt)
    return (response).content
