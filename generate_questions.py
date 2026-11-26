import csv
import random

INPUT_FILE = "evaluation_source_pages.csv"
OUTPUT_FILE = "evaluation_dataset.csv"

# Read extracted PDF pages
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    pages = list(reader)

# Remove very short pages
pages = [
    p for p in pages
    if len(p["text"]) > 150
]

# Select 40 pages from different locations
random.seed(42)

selected = random.sample(
    pages,
    min(40, len(pages))
)

rows = []

for i, page in enumerate(selected, start=1):

    rows.append({
        "question_id": f"Q{i}",
        "question": "",
        "expected_answer": "",
        "source": page["source"],
        "page": page["page"],
        "answerable": "Yes"
    })


# Add 10 questions for information that should not be
# present in the JGEC documents.
unanswerable_questions = [
    "What is the current price of a laptop at JGEC?",
    "Who is the current Prime Minister of India according to the JGEC regulations?",
    "What is today's weather at JGEC?",
    "What is the current stock price of JGEC?",
    "Which smartphone does the JGEC principal use?",
    "What is the Wi-Fi password of JGEC?",
    "What is the personal phone number of every JGEC student?",
    "Which restaurant near JGEC has the cheapest food?",
    "What will be the exact JGEC examination dates ten years from now?",
    "What is the private email password of a JGEC employee?"
]

for i, question in enumerate(unanswerable_questions, start=41):

    rows.append({
        "question_id": f"Q{i}",
        "question": question,
        "expected_answer": "The information is not available in the provided JGEC documents.",
        "source": "",
        "page": "",
        "answerable": "No"
    })


# Save dataset
with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "question_id",
        "question",
        "expected_answer",
        "source",
        "page",
        "answerable"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n================================")
print("EVALUATION DATASET CREATED")
print("================================")
print(f"Total questions: {len(rows)}")
print("Answerable questions: 40")
print("Unanswerable questions: 10")
print(f"File: {OUTPUT_FILE}")