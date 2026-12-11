"""Print which challenges pass: uv run python challenges/progress.py"""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    rows = []
    for folder in sorted(p for p in HERE.iterdir() if p.is_dir() and re.match(r"\d\d_", p.name)):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(folder), "-q", "--no-header", "-p", "no:cacheprovider"],
            capture_output=True,
            check=False,  # failing tests are the normal state here
            text=True,
            cwd=HERE.parent,
        )
        summary = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "no output"
        passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", summary)) else 0
        total = passed + sum(int(n) for n in re.findall(r"(\d+) (?:failed|error)", summary))
        rows.append((folder.name, passed, total))

    done = 0
    for name, passed, total in rows:
        mark = "✅" if total and passed == total else ("🟡" if passed else "⬜")
        done += mark == "✅"
        print(f"{mark}  {name:<32} {passed:>3}/{total}")
    print(f"\n{done}/{len(rows)} challenges complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
