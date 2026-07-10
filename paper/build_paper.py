from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper/monodratic_proof.tex"
OUTPUT = ROOT / "output/pdf"
PDF = OUTPUT / "monodratic_proof.pdf"
CHECKSUMS = OUTPUT / "monodratic_proof.checksums.sha256"
BUILD = ROOT / "tmp/pdfs/monodratic-paper-build"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lint_source() -> None:
    text = TEX.read_text()
    for character in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        if character in text:
            raise ValueError("paper contains a forbidden Unicode dash")
    lowered = text.lower()
    for token in ("twocolumn", "multicols", "table*", "figure*", "minipage"):
        if token in lowered:
            raise ValueError(f"paper contains disallowed layout: {token}")


def run() -> None:
    lint_source()
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    command = [
        "uvx",
        "tecto",
        "-X",
        "compile",
        "--keep-intermediates",
        "--outdir",
        str(BUILD.relative_to(ROOT)),
        str(TEX.relative_to(ROOT)),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    log = completed.stdout + completed.stderr
    (BUILD / "build.log").write_text(log)
    if completed.returncode != 0:
        raise RuntimeError(f"Tectonic failed:\n{log}")
    if re.search(r"Overfull|LaTeX Error|(?:^|\n)error:", log):
        raise RuntimeError(f"LaTeX layout error:\n{log}")
    built_pdf = BUILD / PDF.name
    if not built_pdf.is_file() or not built_pdf.read_bytes().startswith(b"%PDF-"):
        raise RuntimeError("Tectonic did not produce a valid PDF")
    shutil.copy2(built_pdf, PDF)
    info = subprocess.run(
        ["pdfinfo", str(PDF)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    pages_match = re.search(r"^Pages:\s+(\d+)$", info, re.MULTILINE)
    if pages_match is None or not 4 <= int(pages_match.group(1)) <= 8:
        raise RuntimeError("unexpected paper page count")
    if "A4" not in info:
        raise RuntimeError("paper must render on A4 pages")
    CHECKSUMS.write_text(f"{sha256(PDF)}  {PDF.name}\n")
    print(PDF)


if __name__ == "__main__":
    run()
