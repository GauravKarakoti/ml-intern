"""Scrub job/sandbox logs before archiving them in the model repo.

What it does to every *.log file:
  1. strips ANSI escape sequences;
  2. REDACTS anything credential-shaped: Hugging Face tokens (hf_...), bearer
     tokens, token= query values, and Hub request IDs (they identify internal
     requests and carry no information for a reader);
  3. DROPS progress-bar spam lines (trackio/huggingface_hub upload bars,
     dataset download bars) that carry no information;
  4. collapses runs of identical consecutive lines to one line plus a
     "(repeated N times)" marker.

Modes:
  python scrub_logs.py DIR                 # scrub *.log in place (local mode)
  python scrub_logs.py --repo OWNER/NAME   # repo mode: download gradio/logs/*.log
                                           # from the Hub, scrub, upload back
                                           # (needs HF_TOKEN in the env)
Repo mode also prints the versions of the packages this environment resolved
(used to fill in requirements-repro.txt).
"""
import argparse
import os
import re

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TOKEN = re.compile(r"(hf_)[A-Za-z0-9]{8,}")
BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}")
TOKEN_QP = re.compile(r"(token=)[A-Za-z0-9_\-]{8,}")
REQID = re.compile(r"(Request ID:\s*)Root=\S+")

# progress-bar lines: keep none of them
BAR_PATTERNS = (
    "Processing Files",
    "New Data Upload",
    "Validating",
    "reconstructing file",
    "downloading bytes",
    "examples/s]",
    "B/s]  ",
)

def is_bar(line: str) -> bool:
    if "█" in line:
        return True
    s = line.strip()
    if s.endswith("[A"):
        return True
    return any(p in line for p in BAR_PATTERNS)


def scrub_text(text: str) -> str:
    out = []
    prev = None
    n_rep = 0
    for raw in text.splitlines():
        line = ANSI.sub("", raw)
        line = TOKEN.sub(r"\1<redacted>", line)
        line = BEARER.sub(r"\1<redacted>", line)
        line = TOKEN_QP.sub(r"\1<redacted>", line)
        line = REQID.sub(r"\1<redacted>", line)
        if is_bar(line):
            continue
        if line == prev:
            n_rep += 1
            continue
        if prev is not None and n_rep:
            out.append(f"{prev}   (repeated {n_rep} times)")
        out.append(line)
        prev, n_rep = line, 0
    if prev is not None and n_rep:
        out.append(f"{prev}   (repeated {n_rep} times)")
    return "\n".join(out) + "\n"


def scrub_file(path: str) -> tuple[int, int]:
    with open(path, encoding="utf-8", errors="replace") as f:
        src = f.read()
    n0 = src.count("\n")
    dst = scrub_text(src)
    with open(path, "w", encoding="utf-8") as f:
        f.write(dst)
    return n0, dst.count("\n")


def report_versions() -> None:
    import importlib.metadata as md
    for pkg in ["torch", "datasets", "trackio", "huggingface_hub",
                "numpy", "pyarrow", "pandas"]:
        try:
            print(f"VERSION {pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"VERSION {pkg}==<not installed>")


def repo_mode(repo_id: str, path: str, repo_type: str) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    files = [f for f in api.list_repo_files(repo_id, repo_type=repo_type)
             if f.startswith(path.rstrip("/") + "/") and f.endswith(".log")]
    if not files:
        print(f"[scrub] no .log files under {path}/ in {repo_id}", flush=True)
        return
    for f in files:
        local = hf_hub_download(repo_id, f, repo_type=repo_type,
                                token=os.environ.get("HF_TOKEN"))
        n0, n1 = scrub_file(local)
        print(f"[scrub] {f}: {n0} -> {n1} lines", flush=True)
        api.upload_file(path_or_fileobj=local, path_in_repo=f,
                        repo_id=repo_id, repo_type=repo_type,
                        commit_message=f"Scrub log {os.path.basename(f)} "
                                       "(gradio/scrub_logs.py)")
    report_versions()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_", nargs="?", help="directory with *.log files "
                                            "(local mode)")
    ap.add_argument("--repo", help="repo mode: OWNER/NAME")
    ap.add_argument("--path", default="gradio/logs",
                    help="in-repo directory (repo mode)")
    ap.add_argument("--repo-type", default="model")
    args = ap.parse_args()

    if args.repo:
        repo_mode(args.repo, args.path, args.repo_type)
        return
    if not args.dir_:
        ap.error("give a directory (local mode) or --repo (repo mode)")
    d = args.dir_
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".log"):
            p = os.path.join(d, fn)
            n0, n1 = scrub_file(p)
            print(f"[scrub] {fn}: {n0} -> {n1} lines", flush=True)


if __name__ == "__main__":
    main()
