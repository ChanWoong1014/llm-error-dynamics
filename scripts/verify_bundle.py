"""Verify the private review copy and run the three measurement readers."""
from pathlib import Path
from hashlib import sha256
import subprocess,sys

if not __debug__:raise RuntimeError('Use a regular Python interpreter, without -O.')
root=Path(__file__).resolve().parent
lines=(root/'SHA256SUMS').read_text(encoding='utf8').splitlines()
expected=set()
for line in lines:
    h,rel=line.split('  ',1)
    p=(root/rel).resolve()
    assert p.is_relative_to(root) and rel not in expected and p.is_file(),rel
    assert sha256(p.read_bytes()).hexdigest()==h,rel
    expected.add(rel)
print('Verified',len(lines),'SHA-256 hashes.',flush=True)
for s in ['scripts/review_short.py','scripts/review_followup.py','scripts/review_exact.py']:
    assert s in expected
    subprocess.run([sys.executable,'-I','-B','-S','-X','utf8',str(root/s)],cwd=root,check=True)
print('All review checks passed.')
