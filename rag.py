from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

question = input("\nEnter your question: ")

# Retrieve more candidates first
results = vectorstore.similarity_search(question, k=10)

# Remove duplicate chunks
unique_results = []
seen = set()

for result in results:
    source = result.metadata.get("source")
    page = result.metadata.get("page")
    text = result.page_content.strip()

    key = (source, page, text)

    if key not in seen:
        seen.add(key)
        unique_results.append(result)

    if len(unique_results) == 5:
        break

print("\n========== RETRIEVED RESULTS ==========\n")

for i, result in enumerate(unique_results, start=1):
    print(f"RESULT {i}")
    print("--------------------------------")
    print("Source:", result.metadata.get("source"))
    print("Page:", result.metadata.get("page"))
    print("\nText:")
    print(result.page_content)
    print("\n")