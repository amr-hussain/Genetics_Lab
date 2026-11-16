"""Load config.yaml, apply the `fast:` overrides, and fix random seeds."""
from pathlib import Path
import copy
import random
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, fast=False, overrides=None):
    cfg = yaml.safe_load(open(path or ROOT / 'config.yaml'))
    fast_block = cfg.pop('fast', {})
    if fast:
        _merge(cfg, copy.deepcopy(fast_block))
    if overrides:
        _merge(cfg, copy.deepcopy(overrides))
    cfg['fast_mode'] = bool(fast)
    cfg['root'] = str(ROOT)
    return cfg


def out_dir(cfg):
    p = Path(cfg['root']) / cfg['out_dir']
    for sub in ('runs', 'tables', 'figures'):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
