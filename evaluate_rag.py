import csv
import ollama

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

INPUT_FILE = "evaluation_dataset_completed.csv"
OUTPUT_FILE = "rag_evaluation_results.csv"


print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


print("Loading ChromaDB...")

vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)


# Load questions
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    questions = list(reader)

print(f"\nLoaded {len(questions)} evaluation questions.")


# Create output file
fieldnames = [
    "question_id",
    "question",
    "expected_answer",
    "actual_answer",
    "correct_source",
    "correct_page",
    "answerable",
    "retrieved_sources",
]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()


# Evaluate each question
for index, item in enumerate(questions, start=1):

    question = item["question"]

    print("\n================================")
    print(f"Question {index}/{len(questions)}")
    print("================================")
    print(question)

    try:

        # Retrieve relevant chunks
        retrieved = vectorstore.similarity_search(question, k=5)

        context = ""
        retrieved_sources = []

        for result in retrieved:

            source = result.metadata.get("source")
            page = result.metadata.get("page")

            context += f"""
Source: {source}
Page: {page}

{result.page_content}

-------------------------
"""

            retrieved_sources.append(f"{source} - Page {page}")

        # Ask Gemma
        prompt = f"""
You are a university regulations assistant for
Jalpaiguri Government Engineering College (JGEC).

Answer the question ONLY using the provided context.

Do NOT use outside knowledge.

If the answer cannot be found in the context, respond exactly:

I could not find this information in the available JGEC documents.

Question:
{question}

Context:
{context}
"""

        response = ollama.chat(
            model="gemma3:4b", messages=[{"role": "user", "content": prompt}]
        )

        answer = response["message"]["content"].strip()

        print("\nAnswer:")
        print(answer)

        # Save immediately
        with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(file, fieldnames=fieldnames)

            writer.writerow(
                {
                    "question_id": item["question_id"],
                    "question": question,
                    "expected_answer": item["expected_answer"],
                    "actual_answer": answer,
                    "correct_source": item["source"],
                    "correct_page": item["page"],
                    "answerable": item["answerable"],
                    "retrieved_sources": " | ".join(retrieved_sources),
                }
            )

        print("\nSaved successfully.")

    except Exception as error:

        print("\nERROR:")
        print(error)

        # Save error so we know which question failed
        with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(file, fieldnames=fieldnames)

            writer.writerow(
                {
                    "question_id": item["question_id"],
                    "question": question,
                    "expected_answer": item["expected_answer"],
                    "actual_answer": "ERROR: " + str(error),
                    "correct_source": item["source"],
                    "correct_page": item["page"],
                    "answerable": item["answerable"],
                    "retrieved_sources": "",
                }
            )


print("\n================================")
print("RAG EVALUATION COMPLETED")
print("================================")
print(f"Results saved to: {OUTPUT_FILE}")
