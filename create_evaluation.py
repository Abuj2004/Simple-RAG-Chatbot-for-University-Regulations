from pathlib import Path
from pypdf import PdfReader
import csv

DOCUMENTS_FOLDER = Path("documents")
OUTPUT_FILE = "evaluation_source_pages.csv"

rows = []

print("Reading JGEC PDF documents...\n")

for pdf_file in DOCUMENTS_FOLDER.glob("*.pdf"):

    print(f"Reading: {pdf_file.name}")

    reader = PdfReader(str(pdf_file))

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            rows.append({
                "source": pdf_file.name,
                "page": page_number,
                "text": " ".join(text.split())
            })


with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "source",
        "page",
        "text"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n================================")
print("SOURCE PAGE DATA CREATED")
print("================================")

print(f"Pages extracted: {len(rows)}")
print(f"File: {OUTPUT_FILE}")