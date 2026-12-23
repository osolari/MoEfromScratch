LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error
BUILD := build

.PHONY: all book clean

all: book

$(BUILD):
	mkdir -p $(BUILD)

book: | $(BUILD)
	$(LATEXMK) -outdir=$(BUILD) -jobname=saim-book main.tex

clean:
	rm -rf $(BUILD)
