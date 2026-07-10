# Monodratic proof paper

Build the single-column paper with Tectonic:

```text
python paper/build_paper.py
```

The build checks the source, rejects multi-column layouts and overfull boxes,
produces an A4 PDF, and writes its SHA-256 checksum.
