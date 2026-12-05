PYTHON ?= .venv/bin/python
CXX ?= c++
LIB ?= data/inference/libcapri.so
ARGS ?=

.PHONY: verify native test integration train evaluate inference tournament experiments
verify:
	git status --short --branch
	$(PYTHON) -c 'import sys, chess, torch, pyarrow; print(sys.version.split()[0], torch.__version__, "CUDA:", torch.cuda.is_available())'

native: $(LIB)
$(LIB): native/capri_inference.cpp
	mkdir -p "$(@D)"
	$(CXX) -std=c++17 -O3 -fPIC -shared "$<" -o "$@.tmp"
	mv "$@.tmp" "$@"

test:
	OMP_NUM_THREADS=2 $(PYTHON) -m unittest discover -s tests $(ARGS)

integration: native
	CAPRI_TEST_NATIVE_LIBRARY="$(abspath $(LIB))" $(MAKE) test

train evaluate:
	$(PYTHON) -m scripts.train_neural_model $(ARGS)

inference:
	$(PYTHON) -m scripts.benchmark_inference $(ARGS)

tournament experiments:
	$(PYTHON) -m scripts.run_experiments $(ARGS)
