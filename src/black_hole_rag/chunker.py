from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunking(pages, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap
    )
    splitted = splitter.split_documents(pages)
    return(splitted)

def filter_chunks(chunks):
    result = []
    for chunk in chunks:
        text = chunk.page_content   
        if not text.strip():
            continue
        total = 0
        short = 0
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            total += 1
            if len(line)<= 2:
                short += 1
        ratio = short / total
        if ratio > 0.3:
            continue
        else:
            result.append(chunk)
    return result