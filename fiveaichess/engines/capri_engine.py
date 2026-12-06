import argparse
from contextlib import nullcontext
import json
import logging
from pathlib import Path

from fiveaichess.agents.capri import capri
from fiveaichess.config import INFERENCE_BACKENDS, InferenceConfig, load_config
from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.utilities.material_utility import MaterialUtility


def make_agent(config: InferenceConfig, telemetry=None) -> capri:
    if config.evaluator == "neural":
        checkpoint = config.checkpoint_path
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        # Material-only UCI sessions do not import PyTorch.
        import torch

        from fiveaichess.utilities.neural_utility import NeuralUtility

        torch.set_num_threads(config.cpu_threads)
        utility = NeuralUtility(checkpoint, config.encoder, config.backend, config.native_library)
        if config.expected_hidden_widths is not None:
            widths = tuple(layer.out_features for layer in utility.model
                           if isinstance(layer, torch.nn.Linear))[:-1]
            if widths != config.expected_hidden_widths:
                raise ValueError(f"Checkpoint {checkpoint} has hidden widths {widths}, "
                                 f"expected {config.expected_hidden_widths}")
    else:
        utility = MaterialUtility()

    agent = capri(
        utility, config.time_budget_seconds, adaptive_stopping=config.adaptive_stopping,
        soft_time_fraction=config.soft_time_fraction, stable_transitions=config.stable_transitions,
        stable_score_change_cp=config.stable_score_change_cp, telemetry=telemetry,
        search_config=config,
    )
    if config.evaluator == "neural":
        agent.name = f"Capri Neural ({config.checkpoint_path.stem})"
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Capri as a UCI chess engine.",
                                     argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--evaluator", choices=("material", "neural"))
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument("--checkpoint", type=Path)
    checkpoint_args.add_argument("--no-checkpoint", dest="checkpoint", action="store_const", const=None)
    parser.add_argument("--device", choices=("cpu",))
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--backend", choices=INFERENCE_BACKENDS)
    parser.add_argument("--encoder", choices=("piece-map", "bitboards"))
    parser.add_argument("--time-budget-seconds", type=float)
    parser.add_argument("--adaptive-stopping", action=argparse.BooleanOptionalAction)
    parser.add_argument("--soft-time-fraction", type=float)
    parser.add_argument("--stable-transitions", type=int)
    parser.add_argument("--stable-score-change-cp", type=int)
    parser.add_argument("--pv-ordering", action=argparse.BooleanOptionalAction)
    parser.add_argument("--promotion-ordering", action=argparse.BooleanOptionalAction)
    parser.add_argument("--claim-draws", action=argparse.BooleanOptionalAction)
    parser.add_argument("--search-instrumentation", action=argparse.BooleanOptionalAction)
    parser.add_argument("--mvv-lva", action=argparse.BooleanOptionalAction)
    parser.add_argument("--killer-moves", action=argparse.BooleanOptionalAction)
    parser.add_argument("--history-heuristic", action=argparse.BooleanOptionalAction)
    parser.add_argument("--quiescence", action=argparse.BooleanOptionalAction)
    parser.add_argument("--quiescence-depth", type=int)
    parser.add_argument("--quiescence-evasions", type=int)
    parser.add_argument("--quiescence-nodes", type=int)
    parser.add_argument("--transposition-table", action=argparse.BooleanOptionalAction)
    parser.add_argument("--tt-move-ordering", action=argparse.BooleanOptionalAction)
    parser.add_argument("--tt-memory-mib", type=int)
    parser.add_argument("--tt-entries", type=int)
    parser.add_argument("--search-debug", action=argparse.BooleanOptionalAction,
                        help="Log completed depths to stderr")
    telemetry_args = parser.add_mutually_exclusive_group()
    telemetry_args.add_argument("--telemetry", type=Path,
                                help="Append structured search events to this JSONL file")
    telemetry_args.add_argument("--no-telemetry", dest="telemetry", action="store_const", const=None)
    overrides = vars(parser.parse_args())
    try:
        config = load_config(InferenceConfig, overrides.pop("config", None), overrides)
        if config.search_debug:
            logging.basicConfig(level=logging.DEBUG, format="%(message)s")
        if config.telemetry is not None:
            config.telemetry.parent.mkdir(parents=True, exist_ok=True)
        stream = (config.telemetry.open("a", encoding="utf-8", buffering=1)
                  if config.telemetry is not None else nullcontext())
        with stream as output:
            def write_event(event):
                output.write(json.dumps(event, allow_nan=False) + "\n")

            agent = make_agent(config, telemetry=write_event if output is not None else None)
            UCIEngine(agent).run()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
