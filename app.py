import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import ollama

# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="JGEC Regulation Chatbot", page_icon="🎓", layout="centered"
)


# -----------------------------
# Title
# -----------------------------

st.title("🎓 JGEC Regulation Chatbot")
st.write("Ask questions about Jalpaiguri Government Engineering College regulations.")


# -----------------------------
# Load embedding model
# -----------------------------


@st.cache_resource
def load_vectorstore():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    return vectorstore


vectorstore = load_vectorstore()


# -----------------------------
# Chat input
# -----------------------------

question = st.chat_input("Ask a question about JGEC regulations...")


# -----------------------------
# Process question
# -----------------------------

if question:

    st.chat_message("user").write(question)

    # Retrieve relevant documents
    results = vectorstore.similarity_search(question, k=5)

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

    # Create context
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

    # Prompt
    prompt = f"""
You are a university regulations assistant for
Jalpaiguri Government Engineering College (JGEC).

Answer the student's question ONLY using the information
provided in the context below.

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

    # Generate answer
    with st.spinner("Searching JGEC documents..."):

        response = ollama.chat(
            model="gemma3:4b", messages=[{"role": "user", "content": prompt}]
        )

    answer = response["message"]["content"]

    # Display answer
    with st.chat_message("assistant"):

        st.write(answer)

        # Sources
        st.markdown("### 📚 Sources")

        shown_sources = set()

        for result in unique_results:

            source = result.metadata.get("source")
            page = result.metadata.get("page")

            source_key = (source, page)

            if source_key not in shown_sources:

                shown_sources.add(source_key)

                st.write(f"📄 {source} — Page {page}")
