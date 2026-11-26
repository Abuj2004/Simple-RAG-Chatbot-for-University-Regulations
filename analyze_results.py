import csv

INPUT_FILE = "rag_evaluation_results.csv"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    results = list(reader)

total = len(results)

answerable = [r for r in results if r["answerable"].strip().lower() == "yes"]

unanswerable = [r for r in results if r["answerable"].strip().lower() == "no"]


# --------------------------------
# Retrieval Recall@5
# --------------------------------

retrieval_correct = 0

for r in answerable:

    correct_source = r["correct_source"].strip()
    correct_page = r["correct_page"].strip()

    retrieved = r["retrieved_sources"]

    if correct_source in retrieved and f"Page {correct_page}" in retrieved:
        retrieval_correct += 1


recall_at_5 = retrieval_correct / len(answerable) * 100


# --------------------------------
# Unanswerable questions
# --------------------------------

correct_refusals = 0

for r in unanswerable:

    answer = r["actual_answer"].lower()

    if (
        "could not find" in answer
        or "not available" in answer
        or "cannot find" in answer
    ):
        correct_refusals += 1


refusal_rate = correct_refusals / len(unanswerable) * 100


# --------------------------------
# Print results
# --------------------------------

print("\n================================")
print("RAG RESEARCH RESULTS")
print("================================")

print(f"Total questions: {total}")

print(f"\nAnswerable questions: {len(answerable)}")
print(f"Unanswerable questions: {len(unanswerable)}")

print("\nRetrieval")
print("--------------------------------")
print(f"Correct source + page in Top-5: " f"{retrieval_correct}/{len(answerable)}")

print(f"Recall@5: {recall_at_5:.2f}%")

print("\nUnanswerable Questions")
print("--------------------------------")
print(f"Correct refusals: " f"{correct_refusals}/{len(unanswerable)}")

print(f"Correct refusal rate: {refusal_rate:.2f}%")

print("\n================================")
print("ANALYSIS COMPLETED")
print("================================")
