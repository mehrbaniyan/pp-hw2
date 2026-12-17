CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm
PYTHON ?= python3

.PHONY: all test clean
all: heat

heat: heat.c Makefile
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

test: heat
	$(PYTHON) tests/test_serial.py
	$(PYTHON) tests/test_parallel.py

clean:
	rm -f heat

OUT ?= results/basic

.PHONY: sweep plots
sweep: heat
	$(PYTHON) scripts/benchmark.py --out $(OUT)

plots:
	$(PYTHON) scripts/plot_scaling.py $(OUT)
