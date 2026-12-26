"""Write data/ethiopian_holidays.csv again. Use --check to only compare."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.ethiopian_calendar import CSV_PATH, build_csv  # noqa: E402

if __name__ == "__main__":
    text = build_csv()
    if "--check" in sys.argv:
        same = CSV_PATH.read_text(encoding="utf-8") == text
        print("The holiday file is up to date." if same else "The holiday file is old. Run scripts/make_holidays.py.")
        sys.exit(0 if same else 1)
    CSV_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {text.count(chr(10)) - 1} holidays to {CSV_PATH}")
