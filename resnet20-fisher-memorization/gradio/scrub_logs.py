#!/usr/bin/env python3
"""Redact secrets and personal data from text logs / traces before publishing.

Usage:  python scrub_logs.py INPUT_DIR_OR_FILE OUTPUT_DIR

Writes redacted copies to OUTPUT_DIR and prints how many redactions each file got.
Review the output yourself before uploading: regexes cannot catch everything.
"""
import re
import sys
from pathlib import Path

PATTERNS = [
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    ("api_key", re.compile(r"\b(?:sk|pk|ghp|gho|ghs|github_pat|AKIA)[-_A-Za-z0-9]{16,}\b"), "[REDACTED_KEY]"),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"), "Bearer [REDACTED]"),
    (
        "secret_assign",
        re.compile(r"(?i)\b([A-Z0-9_]*(?:TOKEN|SECRET|API[_-]?KEY|PASSWORD|PASSWD)[A-Z0-9_]*)\s*([=:])\s*[^\s'\",;]+"),
        r"\1\2[REDACTED]",
    ),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[REDACTED_EMAIL]"),
    ("home_unix", re.compile(r"/(?:home|Users)/[^/\s'\"]+"), "/home/[user]"),
    ("home_win", re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"]+"), r"C:\\Users\\[user]"),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
]


def scrub(text):
    counts = {}
    for name, rx, repl in PATTERNS:
        text, n = rx.subn(repl, text)
        if n:
            counts[name] = n
    return text, counts


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    files = [src] if src.is_file() else [p for p in src.rglob("*") if p.is_file()]
    base = src.parent if src.is_file() else src
    total = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"skip (binary): {f}")
            continue
        clean, counts = scrub(text)
        out = dst / f.relative_to(base)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(clean, encoding="utf-8")
        total += sum(counts.values())
        print(f"{f}: {counts or 'nothing found'}")
    print(f"done, {total} redactions in {len(files)} files -> {dst}")


if __name__ == "__main__":
    main()
