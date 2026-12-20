all:
	latexmk -pdf -interaction=nonstopmode report.tex
	latexmk -pdf -interaction=nonstopmode report_appendix.tex
	latexmk -pdf -interaction=nonstopmode report.tex
	latexmk -pdf -interaction=nonstopmode report_appendix.tex

clean:
	latexmk -C

install-deps:
	command -v latexmk >/dev/null && command -v biber >/dev/null && command -v pdflatex >/dev/null \
		|| sudo dnf install -y texlive-scheme-medium biber texlive-biblatex texlive-biblatex-apa latexmk

install-deps-apt:
	command -v latexmk >/dev/null && command -v biber >/dev/null && command -v pdflatex >/dev/null \
		|| (sudo apt-get update && sudo apt-get install -y texlive-latex-recommended texlive-latex-extra texlive-bibtex-extra biber latexmk)
