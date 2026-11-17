
import json
from pathlib import Path
from datasets import load_dataset

REPO_ID = "Neurips-2026-MLIntern-Repro/papers"
OUTPUT = Path("exported")
OUTPUT.mkdir(exist_ok=True)

print("Loading all papers from Hugging Face...")

dataset = load_dataset(REPO_ID)

# Support both Dataset and DatasetDict
if hasattr(dataset, "keys"):
    records = []
    for split_name in dataset.keys():
        for row in dataset[split_name]:
            row["_split"] = split_name
            records.append(row)
else:
    records = list(dataset)

print(f"Retrieved {len(records)} records")

# Save complete structured data
with open(OUTPUT / "all_papers.jsonl", "w", encoding="utf-8") as f:
    for row in records:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

# Save readable Markdown in batches of 10
BATCH_SIZE = 10

for start in range(0, len(records), BATCH_SIZE):
    batch = records[start:start + BATCH_SIZE]
    batch_number = start // BATCH_SIZE + 1

    lines = [
        f"# NeurIPS 2026 Papers — Batch {batch_number}",
        ""
    ]

    for index, paper in enumerate(batch, start=start + 1):
        lines.append(f"## Paper {index}")

        for key, value in paper.items():
            if value is not None:
                lines.append(f"### {key.replace('_', ' ').title()}")
                lines.append(str(value))
                lines.append("")

        lines.append("---")
        lines.append("")

    filename = OUTPUT / f"papers_batch_{batch_number:03d}.md"
    filename.write_text("\n".join(lines), encoding="utf-8")

# Generate index
index_lines = [
    "# NeurIPS 2026 Paper Collection",
    "",
    f"Total papers: {len(records)}",
    f"Markdown batches: {(len(records) + BATCH_SIZE - 1) // BATCH_SIZE}",
    "",
    "## Batches"
]

for i in range(1, (len(records) + BATCH_SIZE - 1) // BATCH_SIZE + 1):
    index_lines.append(f"- papers_batch_{i:03d}.md")

(OUTPUT / "INDEX.md").write_text(
    "\n".join(index_lines), encoding="utf-8"
)

print("\nExport completed!")
print(f"Total records: {len(records)}")
print(f"Output folder: {OUTPUT.resolve()}")
print("Files: all_papers.jsonl, INDEX.md, and Markdown batches")
