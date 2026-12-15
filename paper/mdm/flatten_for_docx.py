#!/usr/bin/env python3
"""Build flattened JAMIA .tex for Word export (expand \\input; resolve \\ref)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

JAMIA = Path(__file__).resolve().parent
SRC = JAMIA / "main.tex"
OUT = JAMIA / "main_flat.tex"


def expand_inputs(text: str, base: Path) -> str:
    def repl(m: re.Match) -> str:
        rel = m.group(1)
        path = (base / rel).resolve()
        if not path.suffix:
            path = path.with_suffix(".tex")
        if not path.exists():
            return f"% MISSING INPUT: {rel}\n"
        return path.read_text()

    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\\input\{([^}]+)\}", repl, text)
    return text


def pandoc_sanitize(text: str) -> str:
    """Make LaTeX digestible for pandoc docx (tables, sizing, refs)."""
    text = text.replace("\\begin{table*}", "\\begin{table}")
    text = text.replace("\\end{table*}", "\\end{table}")
    text = re.sub(r"\\resizebox\{[^}]+\}\{[^}]+\}\{%\s*", "", text)
    text = text.replace("%}\n", "\n")
    # booktabs rules are not understood by pandoc and leak into Word cells
    text = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}\s*", "", text)
    text = re.sub(r"\\toprule\s*", "", text)
    text = re.sub(r"\\midrule\s*", "", text)
    text = re.sub(r"\\bottomrule\s*", "", text)
    text = re.sub(r"Table\s+\\ref\{", r"Table~\\ref{", text)
    text = re.sub(r"Figure\s+\\ref\{", r"Figure~\\ref{", text)
    text = re.sub(r"Section\s+\\ref\{", r"Section~\\ref{", text)
    text = re.sub(r"Supplement Table~S-", r"Supplement Table S-", text)
    return text


def resolve_refs(text: str) -> str:
    labels: list[str] = []
    for m in re.finditer(r"\\label\{([^}]+)\}", text):
        lab = m.group(1)
        if lab not in labels:
            labels.append(lab)

    tab_i, fig_i, sec_i = 0, 0, 0
    mapping: dict[str, str] = {}
    for lab in labels:
        if lab.startswith("tab:"):
            tab_i += 1
            mapping[lab] = str(tab_i)
        elif lab.startswith("fig:"):
            fig_i += 1
            mapping[lab] = str(fig_i)
        elif lab.startswith("sec:"):
            sec_i += 1
            mapping[lab] = str(sec_i)
        else:
            mapping[lab] = lab.replace("_", " ")

    def repl(m: re.Match) -> str:
        key = m.group(1)
        return mapping.get(key, key.replace(":", " "))

    return re.sub(r"\\ref\{([^}]+)\}", repl, text)


def convert_cites(text: str) -> tuple[str, list[str]]:
    """Replace \\cite{...} with numeric [n]; return keys in first-appearance order."""

    order: list[str] = []

    def note_keys(keys_str: str) -> None:
        for k in keys_str.split(","):
            k = k.strip()
            if k and k not in order:
                order.append(k)

    for m in re.finditer(r"\\cite\{([^}]+)\}", text):
        note_keys(m.group(1))

    def repl(m: re.Match) -> str:
        nums = []
        for k in m.group(1).split(","):
            k = k.strip()
            if k in order:
                nums.append(str(order.index(k) + 1))
        return "[" + ",".join(nums) + "]"

    text = re.sub(r"\\cite\{([^}]+)\}", repl, text)
    return text, order


def _parse_plain_bibliography(stdout: str) -> list[str]:
    """Join wrapped citeproc plain-text lines into one string per reference."""
    entries: list[str] = []
    current: str | None = None
    started = False
    for raw in stdout.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln in {"References", "Refs", "Bibliography"}:
            started = True
            continue
        if re.match(r"^\(\d+\)$", ln):  # in-text (1) stubs from cite paragraphs
            continue
        if not started and re.match(r"^\d+\.\s+", ln):
            started = True
        if not started:
            continue
        if re.match(r"^\d+\.\s+", ln):
            if current:
                entries.append(current)
            current = re.sub(r"^\d+\.\s+", "", ln)
        elif current is not None:
            current += " " + ln
    if current:
        entries.append(current)
    return entries


def _format_references_via_citeproc(keys: list[str], bib: Path, csl: Path) -> list[str]:
    """Ordered Vancouver bibliography via pandoc citeproc (one [@key] per entry)."""
    md = "\n\n".join(f"[@{k}]" for k in keys)
    proc = subprocess.run(
        [
            "pandoc",
            "--citeproc",
            f"--bibliography={bib}",
            f"--csl={csl}",
            "-t",
            "plain",
            "--metadata",
            "reference-section-title=References",
        ],
        input=md,
        text=True,
        capture_output=True,
        check=True,
    )
    entries = _parse_plain_bibliography(proc.stdout)
    if len(entries) != len(keys):
        raise RuntimeError(
            f"citeproc returned {len(entries)} entries for {len(keys)} keys"
        )
    return entries


def append_reference_section(text: str, keys: list[str], bib: Path, csl: Path) -> str:
    if not keys:
        return text
    entries = _format_references_via_citeproc(keys, bib, csl)
    text = re.sub(r"\\bibliographystyle\{[^}]+\}\s*", "", text)
    text = re.sub(r"\\bibliography\{[^}]+\}\s*", "", text)
    lines = ["\\section*{References}", "\\begin{enumerate}"]
    for ent in entries:
        # escape latex specials minimally for pandoc
        ent = ent.replace("&", "\\&")
        lines.append(f"\\item {ent}")
    lines.append("\\end{enumerate}")
    block = "\n".join(lines) + "\n"
    if "\\end{document}" in text:
        return text.replace("\\end{document}", block + "\\end{document}")
    return text.rstrip() + "\n\n" + block


def main() -> None:
    text = SRC.read_text()
    text = expand_inputs(text, JAMIA)
    text = pandoc_sanitize(text)
    text = resolve_refs(text)
    text, cite_keys = convert_cites(text)
    # Prefer inline thebibliography (references.tex); fall back to .bib citeproc.
    if "\\begin{thebibliography}" not in text:
        bib = JAMIA.parent / "references.bib"
        csl = JAMIA / "vancouver.csl"
        if cite_keys and bib.exists() and csl.exists():
            text = append_reference_section(text, cite_keys, bib, csl)
    OUT.write_text(text)
    print(OUT)


if __name__ == "__main__":
    main()
