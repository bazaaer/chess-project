from fiveaichess.agents.capri import capri
from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.utilities.material_utility import MaterialUtility


if __name__ == "__main__":
    agent = capri(MaterialUtility(), time_limit_move=5.0)
    UCIEngine(agent).run()
