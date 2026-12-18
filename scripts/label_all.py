"""Run label.py over every fetched segment that has no consensus.npz yet; keeps rescanning while fetch.py runs."""
import subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[1]; PY = sys.executable
def pending():
    out = []
    for m in sorted((ROOT / "data/seg").glob("*/meta.json")):
        for s in sorted(m.parent.glob("s*")):
            if not (s / "consensus.npz").exists() and not (s / "consensus.fail").exists(): out.append(s)
    return out
def run(s):
    r = subprocess.run([PY, str(ROOT / "scripts/label.py"), str(s)], capture_output=True, text=True)
    line = (r.stdout.strip().splitlines() or [r.stderr[-300:]])[-1]
    if " ok " not in line and "skip" not in line: (s / "consensus.fail").write_text(line)
    print(line, flush=True)
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
while True:
    p = pending()
    if p:
        with ThreadPoolExecutor(workers) as ex: list(ex.map(run, p))
    elif subprocess.run(["pgrep", "-f", "scripts/fetch.py"], capture_output=True).returncode != 0: break
    else: time.sleep(30)
print("ALL DONE", flush=True)
