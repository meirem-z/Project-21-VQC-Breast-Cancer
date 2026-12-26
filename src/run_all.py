"""run_all.py - Run the whole quantum pipeline in the right order.
Run from the project's main folder:  python src/run_all.py"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
steps = ["quantum/test_model.py", "training/run_main.py", "training/run_ablations.py",
         "evaluation/run_barren_plateau.py", "evaluation/run_noise.py", "evaluation/make_summary.py"]
for s in steps:
    print(f"\n=================== {s} ===================", flush=True)
    r = subprocess.run([sys.executable, s], cwd=here)
    if r.returncode != 0:
        sys.exit(f"STOP: {s} failed")
print("\nDone. Results are in the 'results' folder (see results/summary.md).")