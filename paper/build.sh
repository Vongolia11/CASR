#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v xelatex >/dev/null || { echo 'xelatex not installed; upload main.tex and figures/tables to Overleaf' >&2; exit 2; }
xelatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/casr_paper_build1.log || { tail -70 /tmp/casr_paper_build1.log; exit 1; }
xelatex -interaction=nonstopmode -halt-on-error main.tex >/tmp/casr_paper_build2.log || { tail -70 /tmp/casr_paper_build2.log; exit 1; }
echo "Compiled $(pwd)/main.pdf"
