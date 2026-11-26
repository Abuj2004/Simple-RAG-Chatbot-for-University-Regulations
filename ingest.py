from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# -----------------------------
# 1. Find all PDF files
# -----------------------------
DOCUMENTS_FOLDER = Path("documents")

pdf_files = list(DOCUMENTS_FOLDER.glob("*.pdf"))

print(f"Found {len(pdf_files)} PDF files.")


# -----------------------------
# 2. Extract text from PDFs
# -----------------------------
documents = []

for pdf_file in pdf_files:

    print(f"\nReading: {pdf_file.name}")

    reader = PdfReader(str(pdf_file))

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "text": text,
                "source": pdf_file.name,
                "page": page_number
            })

print(f"\nExtracted {len(documents)} pages.")


# -----------------------------
# 3. Split text into chunks
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = []

for document in documents:

    split_texts = text_splitter.split_text(document["text"])

    for chunk in split_texts:

        chunks.append({
            "text": chunk,
            "source": document["source"],
            "page": document["page"]
        })

print(f"Created {len(chunks)} text chunks.")


# -----------------------------
# 4. Create embeddings
# -----------------------------
print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -----------------------------
# 5. Store in ChromaDB
# -----------------------------
print("\nCreating vector database...")

texts = [chunk["text"] for chunk in chunks]

metadatas = [
    {
        "source": chunk["source"],
        "page": chunk["page"]
    }
    for chunk in chunks
]

vectorstore = Chroma.from_texts(
    texts=texts,
    embedding=embeddings,
    metadatas=metadatas,
    persist_directory="./chroma_db"
)

print("\n================================")
print("RAG DATABASE CREATED SUCCESSFULLY")
print("================================")
print(f"PDF files: {len(pdf_files)}")
print(f"Pages processed: {len(documents)}")
print(f"Chunks created: {len(chunks)}")
print("Database folder: chroma_db")