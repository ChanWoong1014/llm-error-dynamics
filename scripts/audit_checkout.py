"""Replay an exact Git archive without weights, private data or local logs.

Offline. Fetch main yourself when checking a remote. By default this audits
the committed HEAD, irrespective of other local changes. --fetched additionally
requires the cached origin/main commit to be identical. No Git write commands.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]


def commit(name):
    out=subprocess.check_output(["git","rev-parse","--verify",name+"^{commit}"],cwd=ROOT)
    return out.decode("ascii").strip()


def unpack(rev,base):
    count=0
    with subprocess.Popen(["git","archive","--format=tar",rev],cwd=ROOT,
                          stdout=subprocess.PIPE) as proc:
        # The tar iterator stops at the first end marker. On Windows the
        # remaining tar block padding can exceed the pipe capacity. Read to
        # EOF before waiting. Close the read end on exceptions as well.
        with proc.stdout as pipe:
            with tarfile.open(fileobj=pipe,mode="r|") as stream:
                for entry in stream:
                    out=(base/entry.name).resolve()
                    if not out.is_relative_to(base) or not (entry.isfile() or entry.isdir()):
                        raise ValueError("Expected regular tracked files only")
                    if entry.isdir():
                        out.mkdir(parents=True,exist_ok=True)
                    else:
                        out.parent.mkdir(parents=True,exist_ok=True)
                        with stream.extractfile(entry) as src,out.open("xb") as dst:
                            shutil.copyfileobj(src,dst)
                        count+=1
            trailing=0
            for chunk in iter(lambda:pipe.read(65536),b""):
                if any(chunk):
                    raise ValueError("Unexpected nonzero data after the tar terminator")
                trailing+=len(chunk)
        print("Consumed trailing archive padding",trailing,"bytes",flush=True)
        if proc.wait()!=0:
            raise RuntimeError("Failed to read git archive")
    for name in (".git",".venv","models","cache","runs"):
        if (base/name).exists():
            raise RuntimeError("Unexpected archive entry "+name)
    return count


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetched",action="store_true",help="require equality with cached origin/main")
    ap.add_argument("--complete",action="store_true",help="require all follow-up exports")
    ap.add_argument("--papers",action="store_true",help="also check tracked PDF and source files with pypdf")
    args=ap.parse_args()
    if not (ROOT/".git").exists():
        ap.error("Use in the Git working copy")
    rev=commit("HEAD")
    if args.fetched and rev!=commit("origin/main"):
        ap.error("HEAD and cached origin/main differ")
    runs=ROOT/"runs"
    runs.mkdir(exist_ok=True)
    if runs.resolve()!=ROOT/"runs":
        raise ValueError("Expected local runs directory")
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
          PYTHONNOUSERSITE="1",PYTHONPATH="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    start=time.monotonic()
    print("Committed revision",rev,"| fetched ref matched" if args.fetched else "| HEAD only",
          "| excludes working changes",flush=True)
    with tempfile.TemporaryDirectory(dir=runs,prefix="tree-check-") as scratch:
        base=Path(scratch).resolve()
        if base.parent!=runs or not base.name.startswith("tree-check-"):
            raise ValueError("Unexpected temporary directory")
        count=unpack(rev,base)
        print("Archived files",count,"| offline, no model weights or local caches",flush=True)
        tasks=[["-S","followup/verify.py","--baseline"]+(["--complete"] if args.complete else [])]
        tasks.append(["-S","followup/verify_transfer.py"]+(["--complete"] if args.complete else []))
        if args.papers:
            tasks.append(["scripts/check_release.py","--tracked"])
            if args.complete or (base/"output/pdf/selective-transfer.pdf").is_file():
                tasks.append(["followup/check_short.py"])
            if args.complete or (base/"output/pdf/selective-evidence.pdf").is_file():
                tasks.append(["followup/check_supplement.py"])
            if args.complete or (base/"output/pdf/correction-study.pdf").is_file():
                tasks.append(["followup/check_correction.py"])
            if args.complete or (base/"output/pdf/transfer-study.pdf").is_file():
                tasks.append(["followup/check_transfer_paper.py"])
        for cmd in tasks:
            print("Checking",*cmd,flush=True)
            r=subprocess.run([sys.executable,"-B","-X","utf8",*cmd],cwd=base,
                             env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            lines=r.stdout.decode("utf8",errors="replace").splitlines()
            if r.returncode:
                print("\n".join(lines[-45:]),file=sys.stderr)
                raise SystemExit(r.returncode)
            print("\n".join(lines[-2:]),flush=True)
    if rev!=commit("HEAD") or (args.fetched and rev!=commit("origin/main")):
        raise SystemExit("Git reference changed during audit. Check the new revision separately.")
    print("PASS",rev,"| seconds",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
