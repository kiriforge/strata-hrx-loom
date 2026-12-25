#!/usr/bin/env python3
"""Check that i32 constants in kernels/*.loom match the hex word documented in their own comment.

Loom source has no hex literals, so lookup tables are written as decimals with a `// 0x...` comment.
Usage: python3 tools/check_loom_constants.py [kernel_dir]
"""
import re
import sys
from pathlib import Path

CONST = re.compile(r"scalar\.constant\s+(-?\d+)\s*:\s*i32")
HEX = re.compile(r"//.*?0x([0-9A-Fa-f]{8})\b")


def main() -> int:
    kernel_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "kernels"
    checked = bad = 0
    for path in sorted(kernel_dir.glob("*.loom")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            const, comment = CONST.search(line), HEX.search(line)
            if not const or not comment:
                continue
            checked += 1
            want = int(comment.group(1), 16)
            if int(const.group(1)) & 0xFFFFFFFF != want:
                bad += 1
                signed = want - (1 << 32) if want >> 31 else want
                print(f"{path.name}:{number}: {const.group(1)} does not match 0x{want:08X} (= {signed})")
    print(f"LOOM CONSTANTS {'FAIL' if bad or not checked else 'PASS'} ({checked} checked, {bad} mismatches)")
    return 1 if bad or not checked else 0


if __name__ == "__main__":
    raise SystemExit(main())
