TEXBIN := /home/metax/.TinyTeX/bin/x86_64-linux
PATH := $(TEXBIN):$(PATH)

.PHONY: all assets pdf clean

all: assets pdf

assets:
	python3 scripts/generate_paper_assets.py

pdf:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc
