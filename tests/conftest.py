import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config          # noqa: E402
from src.data import load_data              # noqa: E402
from src.bilevel import Problem             # noqa: E402

SYN = {
    'data': {'name': 'synthetic', 'n_bins': 8,
             'synthetic': {'n_cells': 1500, 'n_genes': 80, 'n_classes': 4, 'n_techs': 6}},
    'problem': {'depth': 3, 'panel_min': 2, 'panel_max': 10, 'init_filter_top': 40},
    'budget': {'fe': 6000, 'cart_fe_cost': 10, 'mem_gb': 0.5},
    'upper': {'pop': 8},
    'lower': {'regrow_frac': 0.25},           # off in the study, kept on here so the code stays tested
    'nested': {'pop': 8, 'gens': 4},
    'codba': {'subpops': 2, 'sub_size': 4, 'gens': 3, 'coevo_gens': 2},
    'cemba': {'islands': 2, 'lower_pop': 4, 'ls_rounds': 4, 'migrate_every': 2, 'migrants': 1},
    'out_dir': 'outputs_test',
}


@pytest.fixture(scope='session')
def cfg():
    return load_config(overrides=SYN)


@pytest.fixture(scope='session')
def data(cfg):
    return load_data(cfg)


@pytest.fixture()
def prob(cfg, data):
    return Problem(cfg, data, 'cpu')
