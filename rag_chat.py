from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import ollama

# -----------------------------
# 1. Load embedding model
# -----------------------------

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# -----------------------------
# 2. Load existing ChromaDB
# -----------------------------

vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)


# -----------------------------
# 3. Ask the user a question
# -----------------------------

question = input("\nAsk a question about JGEC regulations: ")


# -----------------------------
# 4. Retrieve relevant documents
# -----------------------------

results = vectorstore.similarity_search(question, k=5)


# -----------------------------
# 5. Remove duplicate chunks
# -----------------------------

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


# -----------------------------
# 6. Create context for Gemma
# -----------------------------

context = ""

for result in unique_results:

    source = result.metadata.get("source")
    page = result.metadata.get("page")

    context += f"""
Source: {source}
Page: {page}

{result.page_content}

-------------------------
"""


# -----------------------------
# 7. Prompt Gemma
# -----------------------------

prompt = f"""
You are a university regulations assistant for Jalpaiguri Government Engineering College (JGEC).

Answer the student's question ONLY using the information provided in the context below.

Do not use your own general knowledge.

If the answer cannot be found in the context, say:
"I could not find this information in the available JGEC documents."

Give a clear and concise answer.

Always mention the source document and page number when possible.

Question:
{question}

Context:
{context}
"""


# -----------------------------
# 8. Generate answer using Gemma
# -----------------------------

response = ollama.chat(
    model="gemma3:4b", messages=[{"role": "user", "content": prompt}]
)


# -----------------------------
# 9. Display answer
# -----------------------------

print("\n================ ANSWER ================\n")

print(response["message"]["content"])


# -----------------------------
# 10. Display sources
# -----------------------------

print("\n================ SOURCES ================\n")

shown_sources = set()

for result in unique_results:

    source = result.metadata.get("source")
    page = result.metadata.get("page")

    source_key = (source, page)

    if source_key not in shown_sources:
        shown_sources.add(source_key)

        print(f"- {source} (Page {page})")
