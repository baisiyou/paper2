#!/usr/bin/env python3
"""Build flattened JAMIA .tex for Word export (expand \\input tables)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JAMIA = ROOT / "paper" / "jamia"
SRC = JAMIA / "main.tex"
OUT = JAMIA / "main_flat.tex"


def expand_inputs(text: str, base: Path) -> str:
    def repl(m: re.Match) -> str:
        rel = m.group(1)
        path = (base / rel).resolve()
        if not path.exists():
            return m.group(0)
        inner = path.read_text()
        if path.suffix == ".tex" and "\\begin{table}" not in inner:
            return inner
        return inner

    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\\input\{([^}]+)\}", repl, text)
    return text


def main() -> None:
    text = SRC.read_text()
    text = expand_inputs(text, JAMIA)
    OUT.write_text(text)
    print(OUT)


if __name__ == "__main__":
    main()
