.PHONY: all figures pdf clean

PYTHON = ../.venv/bin/python

all: figures pdf

figures:
	$(PYTHON) figures/generate_paper_figures.py

pdf: main.tex references.bib
	pdflatex main
	bibtex main
	pdflatex main
	pdflatex main

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf
	rm -f main.fls main.fdb_latexmk main.synctex.gz main.spl
	rm -f figures/fig1_*.pdf figures/fig1_*.png
	rm -f figures/fig2_*.pdf figures/fig3_*.pdf
	rm -f figures/fig4_*.pdf figures/fig4_*.png
