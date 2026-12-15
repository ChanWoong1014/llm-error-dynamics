"""Read-only outgoing-history check for this private checkout.

Run after fetching and confirming the repository is private. This does not
query visibility, inspect ignored files, or implement a general DLP service.
"""
import argparse
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/ChanWoong1014/llm-error-dynamics.git"
MAX_FILE = 95 * 1024**2
BLOCKED = {".venv", ".git", ".ssh", ".aws", "node_modules", "__pycache__", "models", "cache", "runs"}
EXT = {".log", ".partial", ".tmp", ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".onnx", ".npz",
       ".pkl", ".parquet", ".jsonl", ".pem", ".key", ".p12", ".env", ".sqlite", ".db", ".pyc"}
PATTERNS = {
    "token": rb"(?:github_pat_[\w]{30,}|gh[pousr]_[\w]{30,}|sk-(?:proj-)?[a-zA-Z0-9_-]{25,}|hf_[a-zA-Z0-9]{25,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9a-zA-Z_-]{32})",
    "key block": rb"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----",
    "URL credentials": rb"https?://[a-zA-Z0-9_-]+:[^\x00-\x20/]{6,}@",
    "auth header": rb"(?i)\bbearer [A-Za-z0-9._=-]{18,}",
    "home path": rb"(?i)\b[A-Z]:[\\/]+users[\\/]+[a-z0-9_]{3,}",
    "raw conversation": rb'(?i)"(?:utterance|turns|dialogues)"\s*:\s*(?:"|\[\s*\{)',
}
MATCHERS = {k:re.compile(v) for k,v in PATTERNS.items()}


def check_path(name):
    path = PurePosixPath(name.lower().replace("\\","/"))
    if (not path.parts or path.is_absolute() or ".." in path.parts or ":" in str(path)
            or BLOCKED.intersection(path.parts) or path.suffix in EXT
            or any(a.startswith(".env") for a in path.parts)
            or re.fullmatch(r"dialogues?_\d+\.json",path.name)):
        raise ValueError("local-only or unexpected path")


def check_csv(data,base):
    allowed=rb'[^a-zA-Z0-9_,.+|\-\r\n]' if base=="scope_sample.csv" else rb'[^a-zA-Z0-9_,.+\-\r\n]'
    if re.search(allowed,data):
        raise ValueError("unexpected dialogue CSV text")


def check_data(name, data, depth=0):
    check_path(name)
    for key, rule in MATCHERS.items():
        if rule.search(data):
            raise ValueError("possible "+key)
    base = PurePosixPath(name).name.lower()
    if base.endswith(".csv") and (base.startswith("dialogue_") or (base.startswith("scope_") and "results/followup/" in name)):
        check_csv(data,base)
    if re.fullmatch(r"scope_(g2|q15|k21|s17)\.json",base) and set(json.loads(data))!={"config","stamp","rows"}:
        raise ValueError("unexpected scope metadata fields")
    if re.fullmatch(r"dialogue_(g2|q15|k21|s17)\.json",base):
        obj = json.loads(data)
        if set(obj)!={"config","stamp","rows","checks"} or any(
            set(r)!={"n","identity","peak","rel"} for r in obj["checks"]):
            raise ValueError("unexpected dialogue metadata fields")
    if base.endswith((".zip",".docx",".pptx",".xlsx")) or data.startswith(b"PK\x03\x04"):
        if depth>=2:
            raise ValueError("inspect deeply nested archives manually")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            entries = z.infolist()
            names = [a.filename for a in entries]
            if len(names)!=len(set(names)) or sum(e.file_size for e in entries)>MAX_FILE:
                raise ValueError("duplicate entries or large archive")
            for entry in entries:
                check_path(entry.filename)
                if not entry.is_dir():
                    check_data(entry.filename, z.read(entry), depth+1)


def git(*args):
    return subprocess.run(["git",*args],cwd=ROOT,check=True,stdout=subprocess.PIPE).stdout


def check(since=None):
    if not (ROOT/".git").exists() or Path(git("rev-parse","--show-toplevel").decode().strip()).resolve()!=ROOT:
        raise ValueError("run in the research checkout")
    if (git("branch","--show-current").strip()!=b"main"
        or any(git("remote","get-url",*opt,"--all","origin").decode().splitlines()!=[URL]
               for opt in ([],["--push"]))):
        raise ValueError("unexpected branch or remote")
    head = git("rev-parse","HEAD").decode().strip()
    if since is not None and not re.fullmatch("[0-9a-f]{7,40}",since):
        raise ValueError("expected a commit hash")
    origin = git("rev-parse","refs/remotes/origin/main").decode().strip()
    git("merge-base","--is-ancestor",origin,head)
    base = origin
    if since:
        base = git("rev-parse","--verify",since+"^{commit}").decode().strip()
        git("merge-base","--is-ancestor",base,origin)
    commits = git("rev-list",base+".."+head).decode().splitlines()
    visited = set()
    total = 0
    for rev in commits:
        changes = git("diff-tree","-r","-m","--root","--no-commit-id","--no-renames","--raw",
                      "--no-abbrev","-z",rev).split(b"\0")
        if changes.pop()!=b"" or len(changes)%2:
            raise ValueError("unexpected Git output")
        for i in range(0,len(changes),2):
            _,mode,_,key,kind = changes[i].decode().split()
            if kind=="D":
                continue
            name = changes[i+1].decode("utf8")
            if (key,name) in visited:
                continue
            try:
                check_path(name)
                if mode not in ("100644","100755") or kind not in ("A","M","T"):
                    raise ValueError("expected a regular file")
                size = int(git("cat-file","-s",key))
                if size>MAX_FILE:
                    raise ValueError("large blob")
                check_data(name,git("cat-file","blob",key))
            except (ValueError, zipfile.BadZipFile) as e:
                raise ValueError(f"review {rev[:10]} {name!r} ({e})") from None
            total+=size
            visited.add((key,name))
    if head!=git("rev-parse","HEAD").decode().strip() or origin!=git("rev-parse","refs/remotes/origin/main").decode().strip():
        raise ValueError("Git reference changed during scan")
    print("Checked",head[:12],"since",base[:12],"| commits",len(commits),
          "| path/blob pairs",len(visited),"| bytes",total,"| tracked history only")


def test():
    def bundle(name):
        f=io.BytesIO()
        with zipfile.ZipFile(f,"w") as z:
            z.writestr(name,"x")
        return f.getvalue()
    check_data("paper.zip",bundle("paper/main.tex"))
    check_data("dialogue_g2.csv",b"index,kind,slot\n1,A,0\n")
    cases=[("runs/a.csv",b""),("data/weights.pt",b""),(".env.local",b""),
           ("cache.zip",bundle("../old")),("old.docx",bundle("x/model.safetensors")),
           ("fake.md",b"Bearer "+b"x"*30),("text.md",b"ghp_"+b"7"*45),
           ("dialogue_g2.csv",b"index,transcript\n1,example sentence"),
           ("dialogue_g2.json",b"{}"),("metadata.txt",b'{"' + b'utterance' + b'":"abc"}')]
    for name,data in cases:
        try:
            check_data(name,data)
        except ValueError:
            continue
        raise AssertionError("failed to reject "+name)
    print("Outgoing checks passed, including",len(cases),"rejections")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--since",help="Also check older material after an ancestor of cached origin/main")
    args=ap.parse_args()
    test() if args.self_test else check(args.since)
