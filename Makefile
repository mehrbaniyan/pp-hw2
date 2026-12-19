CC = gcc
CFLAGS = -std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra
LDLIBS = -lm
PYTHON ?= python3

.PHONY: all test clean
all: heat false_sharing

heat: heat.c Makefile adaptive_rule.h
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

false_sharing: false_sharing.c Makefile
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: test-false-sharing test-fused test-buffers
test-false-sharing: false_sharing
	$(PYTHON) tests/test_false_sharing.py

test-fused: heat
	$(PYTHON) tests/test_fused.py

test-buffers: heat
	$(PYTHON) tests/test_buffers.py

test: heat false_sharing
	$(PYTHON) tests/test_serial.py
	$(PYTHON) tests/test_parallel.py
	$(PYTHON) tests/test_convergence.py
	$(PYTHON) tests/test_adaptive.py
	$(PYTHON) tests/test_adaptive_rule.py
	$(PYTHON) tests/test_functional.py
	$(PYTHON) tests/test_false_sharing.py
	$(PYTHON) tests/test_fused.py
	$(PYTHON) tests/test_buffers.py

clean:
	rm -f heat false_sharing

TRAINING ?= results/break_even/timings.csv

.PHONY: adaptive-rule
adaptive-rule:
	$(PYTHON) scripts/adaptive_rule.py "$(TRAINING)"

EXPERIMENT ?= all
OUT ?= results/$(EXPERIMENT)
PERF ?= perf
GNU_TIME ?= /usr/bin/time
EVENTS ?= task-clock:u,context-switches:u,cycles:u,instructions:u,cache-misses:u,L1-dcache-load-misses:u
PERF_LOG ?= perf
SWEEPS = basic loop schedule tile persistent barrier convergence scaling break_even adaptive functional false_sharing fused
PROFILES = loop tile persistent scaling functional fused

.PHONY: sweep plots profile
sweep: heat false_sharing
ifeq ($(EXPERIMENT),all)
	@test ! -e "$(OUT)" || { echo "Choose a new OUT directory for the combined run"; exit 1; }
	@mkdir -p "$(OUT)/serial"
	@set -e; for k in 1 20 100; do \
		./heat --version serial --rows 256 --cols 256 --steps $$k \
		    --dump "$(OUT)/serial/grid_K$$k.csv" > "$(OUT)/serial/grid_K$$k.txt"; \
	done
	@set -e; for exp in $(SWEEPS); do \
		$(MAKE) sweep EXPERIMENT=$$exp OUT="$(OUT)/$$exp"; \
	done
	$(MAKE) residuals EXPERIMENT=convergence OUT="$(OUT)/convergence"
	$(MAKE) trace EXPERIMENT=functional OUT="$(OUT)/functional"
else ifeq ($(EXPERIMENT),false_sharing)
	$(PYTHON) scripts/benchmark_false_sharing.py --out $(OUT)
else ifeq ($(EXPERIMENT),convergence)
	$(PYTHON) scripts/benchmark_convergence.py --out $(OUT)
else ifeq ($(EXPERIMENT),fused)
	$(PYTHON) scripts/benchmark_functional.py --fused --out $(OUT)
else ifeq ($(EXPERIMENT),functional)
	$(PYTHON) scripts/benchmark_functional.py --out $(OUT)
else
	$(PYTHON) scripts/benchmark.py --experiment $(EXPERIMENT) --out $(OUT)
endif

plots:
ifeq ($(EXPERIMENT),all)
	@if [ -d "$(OUT)/serial" ]; then $(PYTHON) scripts/plot_heatmaps.py "$(OUT)/serial"; fi
	@set -e; for exp in $(SWEEPS); do \
		if [ "$$exp" = false_sharing ] && [ ! -f "$(OUT)/$$exp/timings.csv" ]; then continue; fi; \
		if [ "$$exp" = fused ] && [ ! -f "$(OUT)/$$exp/functional.csv" ]; then continue; fi; \
		$(MAKE) plots EXPERIMENT=$$exp OUT="$(OUT)/$$exp"; \
	done
else ifeq ($(EXPERIMENT),false_sharing)
	$(PYTHON) scripts/plot_false_sharing.py $(OUT)
else ifeq ($(EXPERIMENT),loop)
	$(PYTHON) scripts/plot_loop.py $(OUT)
else ifeq ($(EXPERIMENT),schedule)
	$(PYTHON) scripts/plot_schedule.py $(OUT)
else ifeq ($(EXPERIMENT),tile)
	$(PYTHON) scripts/plot_tiles.py $(OUT)
else ifeq ($(EXPERIMENT),persistent)
	$(PYTHON) scripts/plot_persistent.py $(OUT)
else ifeq ($(EXPERIMENT),barrier)
	$(PYTHON) scripts/plot_barrier.py $(OUT)
else ifeq ($(EXPERIMENT),convergence)
	$(PYTHON) scripts/plot_convergence.py $(OUT)
else ifeq ($(EXPERIMENT),scaling)
	$(PYTHON) scripts/plot_strong_scaling.py $(OUT)
else ifeq ($(EXPERIMENT),break_even)
	$(PYTHON) scripts/plot_break_even.py $(OUT)
else ifeq ($(EXPERIMENT),adaptive)
	$(PYTHON) scripts/plot_adaptive.py $(OUT)
else ifeq ($(EXPERIMENT),fused)
	$(PYTHON) scripts/plot_fused.py $(OUT)
else ifeq ($(EXPERIMENT),functional)
	$(PYTHON) scripts/plot_functional.py $(OUT)
else
	$(PYTHON) scripts/plot_scaling.py $(OUT)
endif

profile: heat
ifeq ($(EXPERIMENT),all)
	@set -e; for exp in $(PROFILES); do \
		if [ "$$exp" = fused ] && [ ! -f "$(OUT)/$$exp/functional.csv" ]; then continue; fi; \
		$(MAKE) profile EXPERIMENT=$$exp OUT="$(OUT)/$$exp"; \
	done
else ifeq ($(EXPERIMENT),scaling)
	$(PYTHON) scripts/profile_heat.py --out $(OUT) --perf $(PERF) --time $(GNU_TIME) --events $(EVENTS) --log-dir $(PERF_LOG)/256 --experiment scaling --grid 256
	$(PYTHON) scripts/profile_heat.py --out $(OUT) --perf $(PERF) --time $(GNU_TIME) --events $(EVENTS) --log-dir $(PERF_LOG)/2048 --experiment scaling --grid 2048
else ifeq ($(EXPERIMENT),fused)
	$(PYTHON) scripts/profile_functional.py --fused --out $(OUT) --perf $(PERF) --time $(GNU_TIME) --events $(EVENTS) --log-dir $(PERF_LOG)
else ifeq ($(EXPERIMENT),functional)
	$(PYTHON) scripts/profile_functional.py --out $(OUT) --perf $(PERF) --time $(GNU_TIME) --events $(EVENTS) --log-dir $(PERF_LOG)
else
	$(PYTHON) scripts/profile_heat.py --out $(OUT) --perf $(PERF) --time $(GNU_TIME) --events $(EVENTS) --log-dir $(PERF_LOG) --experiment $(EXPERIMENT)
endif

.PHONY: residuals
residuals: heat
	$(PYTHON) scripts/residual_history.py --out $(OUT)

.PHONY: trace
trace: heat
	$(PYTHON) scripts/trace_sections.py --out $(OUT)
