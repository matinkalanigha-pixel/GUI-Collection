#!/usr/bin/env python3
"""Check that the collection README links to the expected project folders."""
from __future__ import annotations

import argparse
from pathlib import Path

PROJECTS = ("CRIMSON-ASCII-EYES", "ASCII-METRO")


def validate_collection(root: Path) -> list[str]:
    root = Path(root)
    readme_path = root / "README.md"
    if not readme_path.is_file():
        return ["README.md is missing."]
    readme = readme_path.read_text(encoding="utf-8")
    errors: list[str] = []
    for project in PROJECTS:
        project_path = root / project
        if not project_path.is_dir():
            errors.append(f"Project directory is missing: {project}")
        if f"[Open folder]({project}/)" not in readme:
            errors.append(f"README link is missing for: {project}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = validate_collection(args.root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("GUI-Collection structure and README links: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
