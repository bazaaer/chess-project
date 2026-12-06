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

.PHONY: self-play annotate dataset learn report
self-play:
	$(PYTHON) -m scripts.learn_from_play generate $(ARGS)
annotate:
	$(PYTHON) -m scripts.learn_from_play annotate $(ARGS)
dataset:
	$(PYTHON) -m scripts.learn_from_play prepare $(ARGS)
learn:
	$(PYTHON) -m scripts.learn_from_play cycle $(ARGS)
report:
	$(PYTHON) -m scripts.summarize_experiment $(ARGS)

.PHONY: feedback-train feedback-evaluate
feedback-train:
	$(PYTHON) -m scripts.learn_from_play train $(ARGS)
feedback-evaluate:
	$(PYTHON) -m scripts.learn_from_play evaluate $(ARGS)

.PHONY: capri
capri:
	@./scripts/capri-uci.sh $(ARGS)
