"""
run.py — One-click setup and launch for Investment Risk Scorer.

Usage:
    python run.py
"""

import os, sys, subprocess

BASE = os.path.dirname(os.path.abspath(__file__))

def step(msg):
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print(f"{'='*55}")

step("Step 1/3 — Generating dataset...")
subprocess.run([sys.executable, os.path.join(BASE, "data", "generate_dataset.py")], check=True)

step("Step 2/3 — Training ML model...")
subprocess.run([sys.executable, os.path.join(BASE, "model", "train.py")], check=True)

step("Step 3/3 — Launching Flask app at http://127.0.0.1:5000")
print("  Press Ctrl+C to stop the server.\n")
subprocess.run([sys.executable, os.path.join(BASE, "app.py")])
