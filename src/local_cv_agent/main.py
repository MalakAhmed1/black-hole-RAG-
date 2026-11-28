from pathlib import Path

from . import chunker, embed, generator, loader

project_root = Path(__file__).parent.parent.parent
data_folder = project_root / "data"
listed = loader.load_files(data_folder)

page_count = len(listed)
# print(f" \n {page_count} is the count of pages \n")

middle_index = len(listed) // 2

# print(f"\n {listed[middle_index].page_content[:600]}")


empty_pages = 0

for page in listed:
    if len(page.page_content.strip()) == 0:
        empty_pages += 1

# print(f"There are {empty_pages} empty pages")


file_types = {}
for page in listed:
    source = page.metadata["source"]

    if source not in file_types:
        file_types[source] = 0

    file_types[source] += 1
# print(f"There are {len(file_types)} file types")

chunks_large = chunker.chunking(pages= listed,chunk_size=1000, chunk_overlap=200)
# print(f"Number of chunks {len(chunks_large)} \n First text of chunk {chunks_large[0].page_content} \n Metadata of the chunk {chunks_large[0].metadata}")

# chunks_small = chunker.chunking(pages= listed,chunk_size=500, chunk_overlap=100 )
# print(f"Number of chunks {len(chunks_small)} \n First text of chunk {chunks_small[0].page_content} \n Metadata of the chunk {chunks_small[0].metadata}")

clean_chunks = chunker.filter_chunks(chunks_large)

chroma_folder = project_root / "chroma.db"

embeds = embed.data_embeddings("mxbai-embed-large",clean_chunks,chroma_folder)

# print(embeds._collection.count())



# print(f"{len(chunks_large)} no of total chunks")
# print(f"{len(clean_chunks)} no of cleaned chunks")

# query = embeds.similarity_search("what is an event horizon?", k=3)
# for chunks in query:
#     print(Path(chunks.metadata["source"]).name, chunks.page_content[:200], chunks.metadata["page"])


# ques = embeds.similarity_search_with_score("What happens to time for someone falling into a black hole?", k=2)
# for chunk, score in ques:
#     print(score, chunk.page_content[:200])

# for chunks in chunks_large:
#     if chunks not in clean_chunks:
#         print(chunks.page_content[:100])


query = "who won the 2026 world cup?"
result = embeds.similarity_search_with_score(query,k=3)
best_score = result[0][1]
if best_score >= 0.7:
    print(best_score)
    print("irrelevant")
else:
   docs = []
   for chunk, score in result:
        docs.append(chunk)
        answer = generator.answer_question(query,docs,"qwen3:4b")
        print(answer)
print(f"\n \n Best score is: {best_score}")