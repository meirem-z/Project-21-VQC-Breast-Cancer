"""run_all.py - Run the whole quantum pipeline in the right order (about 6-10 minutes on a laptop).
Run from anywhere:  python src/quantum/run_all.py"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
steps = ["test_model.py", "run_main.py", "run_ablations.py", "run_barren_plateau.py",
         "run_noise.py", "make_summary.py"]
for s in steps:
    print(f"\n=================== {s} ===================", flush=True)
    r = subprocess.run([sys.executable, s], cwd=here)
    if r.returncode != 0:
        sys.exit(f"STOP: {s} failed")
print("\nDone. Results are in the 'results' folder (see results/summary.md).")
