#!/usr/bin/env python3
"""
Fix YOLO label files: if a .txt file has exactly 2 lines,
change the class id (first token) of the 2nd line from 0 to 1.

Usage:
  python fix_second_line_class.py --dir "/path/to/train/labels"
  # or rely on default path in this script's --dir default.
"""

import argparse
from pathlib import Path

def process_file(p: Path) -> tuple[bool, bool]:
    """
    Returns (changed, skipped) for this file.
    - changed = True if we modified the second line's first token 0->1
    - skipped = True if file didn't meet conditions (e.g., not 2 lines or second line didn't start with 0)
    """
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Fallback if encoding odd
        text = p.read_text(errors="ignore")
    lines = text.splitlines(keepends=True)
    if len(lines) != 2:
        return (False, True)

    second = lines[1]
    # Split by whitespace while preserving the remainder
    tokens = second.strip().split()
    if not tokens:
        return (False, True)

    if tokens[0] != "0":
        return (False, True)

    tokens[0] = "1"
    lines[1] = " ".join(tokens) + "\n"

    # backup original
    backup = p.with_suffix(p.suffix + ".bak")
    if not backup.exists():
        backup.write_text(text)

    # write modified
    p.write_text("".join(lines), encoding="utf-8")
    return (True, False)

def main():
    parser = argparse.ArgumentParser(description="Fix YOLO label files with exactly 2 lines by changing 2nd line class id 0 -> 1.")
    parser.add_argument("--dir", default="/Users/wonjin-choi/yolo-detection-train/KTP-SIM-PASSPORT-SEGMENTATION.v3i.yolov11/train/labels/", help="Directory containing YOLO .txt label files")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    args = parser.parse_args()

    base = Path(args.dir).expanduser()
    pattern = "**/*.txt" if args.recursive else "*.txt"

    changed = 0
    skipped = 0
    total = 0

    for p in base.glob(pattern):
        if not p.is_file():
            continue
        total += 1
        c, s = process_file(p)
        changed += 1 if c else 0
        skipped += 1 if s else 0

    print(f"[Done] scanned={total}, changed={changed}, skipped={skipped}")
    if changed > 0:
        print("Backups saved alongside originals with '.bak' extension.")

if __name__ == "__main__":
    main()
