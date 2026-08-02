"""
Convenience entry point.

Usage:
    python app.py api          # launch FastAPI backend (uvicorn)
    python app.py dashboard    # launch Streamlit dashboard
"""
import subprocess
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"api", "dashboard"}:
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] == "api":
        subprocess.run(["uvicorn", "api.main:app", "--reload", "--port", "8000"])
    else:
        subprocess.run(["streamlit", "run", "dashboard/app.py"])


if __name__ == "__main__":
    main()
