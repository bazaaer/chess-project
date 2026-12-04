import argparse
import logging
from pathlib import Path

from fiveaichess.agents.capri import capri
from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.utilities.material_utility import MaterialUtility


DEFAULT_CHECKPOINT = Path("data/capri_training/capri_mlp.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Capri as a UCI chess engine.")
    parser.add_argument("--evaluator", choices=("material", "neural"), default="material")
    parser.add_argument(
        "--checkpoint", type=Path, help=f"Neural weights (default: {DEFAULT_CHECKPOINT})"
    )
    parser.add_argument("--search-debug", action="store_true", help="Log completed depths to stderr")
    args = parser.parse_args()
    if args.search_debug:
        logging.basicConfig(level=logging.DEBUG, format="%(message)s")

    if args.evaluator == "neural":
        checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")

        # Import PyTorch only when running the neural evaluator.
        import torch

        from fiveaichess.utilities.neural_utility import NeuralUtility

        # Search evaluates one position at a time.
        torch.set_num_threads(1)
        utility = NeuralUtility(checkpoint)
        agent = capri(utility, time_limit_move=5.0)
        agent.name = f"Capri Neural ({checkpoint.stem})"
    else:
        if args.checkpoint is not None:
            parser.error("--checkpoint requires --evaluator neural")
        agent = capri(MaterialUtility(), time_limit_move=5.0)

    UCIEngine(agent).run()


if __name__ == "__main__":
    main()
