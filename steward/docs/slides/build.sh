#!/bin/sh
# Convert steward-system1-instruction-set.md into .pptx and .pdf.
# Needs pandoc, LibreOffice (soffice), and python3 with python-pptx and PyMuPDF.
set -eu
cd "$(dirname "$0")"
NAME=steward-system1-instruction-set

python3 build_deck.py --figures figures
python3 build_reference.py reference.pptx
pandoc "$NAME.md" --from markdown --slide-level=2 --reference-doc=reference.pptx -o "$NAME.pptx"
soffice --headless --convert-to pdf "$NAME.pptx" >/dev/null
echo "$PWD/$NAME.pptx"
echo "$PWD/$NAME.pdf"
