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

clean:
	rm -f heat
