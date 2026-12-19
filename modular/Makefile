CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
CPPFLAGS = -Iinclude -I..
LDLIBS = -lm
PYTHON ?= python3

SOURCES = $(wildcard src/*.c)
OBJECTS = $(patsubst src/%.c,build/normal/%.o,$(SOURCES))
LTO_OBJECTS = $(patsubst src/%.c,build/lto/%.o,$(SOURCES))

.PHONY: all lto test clean
all: build/heat
lto: build/heat_lto

build/heat: $(OBJECTS)
	$(CC) $(CFLAGS) $(LDFLAGS) $^ -o $@ $(LDLIBS)

build/heat_lto: $(LTO_OBJECTS)
	$(CC) $(CFLAGS) -flto $(LDFLAGS) $^ -o $@ $(LDLIBS)

build/normal/%.o: src/%.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

build/lto/%.o: src/%.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -flto -MMD -MP -c $< -o $@

-include $(OBJECTS:.o=.d) $(LTO_OBJECTS:.o=.d)

test: all lto
	$(PYTHON) test.py build/heat build/heat_lto

clean:
	rm -rf build
