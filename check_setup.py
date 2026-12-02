"""Run this first:  python check_setup.py
Tells you, in plain words, what is missing or too old before you run the project."""
import importlib, sys
from pathlib import Path

print("Python:", sys.version.split()[0], "(3.10 or newer needed)")
ok = sys.version_info >= (3, 10)
for name in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "joblib", "streamlit"]:
    try:
        m = importlib.import_module(name)
        print(f"  OK       {name:11s} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  MISSING  {name:11s} -> run: pip install -r requirements.txt")
root = Path(__file__).resolve().parent
for f in ["run_pipeline.py", "mandi/config.py", "tests/test_core.py", "app/streamlit_app.py"]:
    if not (root / f).exists():
        ok = False
        print(f"  NOT FOUND {f}  -> open the folder that contains run_pipeline.py in VS Code")
print("\nAll good, go to the next step." if ok else "\nFix the lines above, then run this again.")
