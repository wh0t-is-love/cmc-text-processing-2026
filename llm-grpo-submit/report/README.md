# Отчёт в PDF (LaTeX)

Сборка `../REPORT.pdf` из `main.tex`:

```bash
pdflatex main && biber main && pdflatex main && pdflatex main
# или: latexmk -pdf main.tex (если biber не запустится сам: biber main && latexmk -pdf main.tex)
```

Артефакты сборки (aux/log/bbl и т.п.) в git не попадают.
