
from pathlib import Path

PAPERS_DIR = Path("exported")
OUTPUT_FILE = PAPERS_DIR / "all_papers.md"

# Find all Markdown batch files, excluding the output itself
md_files = sorted(
    file for file in PAPERS_DIR.glob("papers_batch_*.md")
    if file != OUTPUT_FILE
)

if not md_files:
    print("No paper Markdown files found!")
    exit(1)

print(f"Found {len(md_files)} Markdown files.")

with OUTPUT_FILE.open("w", encoding="utf-8") as output:
    output.write("# NeurIPS 2026 — Complete Paper Collection\n\n")
    output.write(f"Total Markdown files: {len(md_files)}\n\n")
    output.write("---\n\n")

    for index, file in enumerate(md_files, start=1):
        print(f"[{index}/{len(md_files)}] Combining {file.name}")

        content = file.read_text(encoding="utf-8")

        output.write(content)
        output.write("\n\n---\n\n")

print("\nSuccessfully combined all papers!")
print(f"Output: {OUTPUT_FILE.resolve()}")
print(f"Size: {OUTPUT_FILE.stat().st_size / (1024 * 1024):.2f} MB")
