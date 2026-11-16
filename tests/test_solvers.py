"""Every solver must run, improve, respect its constraints, and resume exactly."""
import numpy as np
import pytest
import torch
from src.bilevel import Problem
from src.solvers import METHODS
from src import operators as op


@pytest.mark.parametrize('name', list(METHODS))
def test_solver_improves_and_respects_constraints(name, cfg, data):
    prob = Problem(cfg, data, 'cpu')
    s = METHODS[name](prob, cfg, seed=3, budget_fe=cfg['budget']['fe'])
    res = s.run()
    h = res['history']
    assert h[-1]['best_F'] <= h[0]['best_F'] + 1e-9         # elitism: the best never gets worse
    assert all(b['best_F'] <= a['best_F'] + 1e-9 for a, b in zip(h, h[1:]))
    sizes = res['final_masks'].sum(1)
    assert sizes.min() >= prob.kmin and sizes.max() <= prob.kmax
    assert set(res['feat'][np.isin(res['feat'], np.flatnonzero(res['mask']), invert=True)].tolist()) == set() \
        or name == 'never'                                  # the tree only uses genes of its panel
    assert res['report']['err_val'] < 0.35                  # 4 balanced classes: chance is 0.75
    assert res['fe'] >= cfg['budget']['fe']


def test_search_prefers_transferable_genes(cfg, data):
    """Synthetic data has 'marker' genes (work on every technology) and 'trap' genes (work only
    on training technologies). A tree fitted on training cells likes both; the upper level
    should push traps out of the panel."""
    prob = Problem(cfg, data, 'cpu')
    res = METHODS['NE-CEMBA'](prob, cfg, seed=0, budget_fe=3 * cfg['budget']['fe']).run()
    used = np.unique(res['feat'][prob._effective(torch.as_tensor(res['feat'])[None], torch.as_tensor(res['thr'])[None])[0].numpy()])
    names = data.genes[used]
    n_marker = sum(n.startswith('marker') for n in names)
    n_trap = sum(n.startswith('trap') for n in names)
    assert n_marker > n_trap, names


@pytest.mark.parametrize('name', ['CODBA', 'NE-CEMBA', 'GA-single-FB'])
def test_resume_gives_identical_result(name, cfg, data, tmp_path):
    full = METHODS[name](Problem(cfg, data, 'cpu'), cfg, 5, cfg['budget']['fe']).run()
    ck = tmp_path / 'ck.pt'
    first = METHODS[name](Problem(cfg, data, 'cpu'), cfg, 5, cfg['budget']['fe'], ckpt=ck)
    assert first.run(stop_after_gen=2) is None              # stopped early, checkpoint written
    resumed = METHODS[name](Problem(cfg, data, 'cpu'), cfg, 5, cfg['budget']['fe'], ckpt=ck).run(resume=True)
    assert resumed['generations'] == full['generations']
    assert np.array_equal(resumed['mask'], full['mask'])
    assert abs(resumed['report']['F'] - full['report']['F']) < 1e-9


def test_operators_keep_trees_inside_panel():
    g = torch.Generator().manual_seed(0)
    panel = torch.tensor([[5, 9, 2, 0], [1, 4, 0, 0]])
    ps = torch.tensor([3, 2])
    feat = torch.tensor([[5, 5, 9], [1, 1, 4]])
    thr = torch.tensor([[1, 2, 3], [0, 7, 2]])
    for _ in range(50):
        feat, thr = op.tree_mutate(feat, thr, panel, ps, 8, g, pm=0.5)
        assert set(feat[0].tolist()) <= {5, 9, 2} and set(feat[1].tolist()) <= {1, 4}
        assert int(thr.min()) >= 0 and int(thr.max()) <= 7
    mask = torch.zeros(2, 12, dtype=torch.bool)
    mask[0, [5, 9, 2]] = True
    mask[1, [1, 4]] = True
    fixed = op.repair_to_panel(torch.tensor([[11, 5, 3], [1, 8, 4]]), mask, panel, ps, g)
    assert set(fixed[0].tolist()) <= {5, 9, 2} and set(fixed[1].tolist()) <= {1, 4}
    big = torch.rand(4, 30, generator=g) < 0.9
    assert int(op.repair_mask(big, 2, 6, g).sum(1).max()) <= 6
    assert int(op.repair_mask(torch.zeros(4, 30, dtype=torch.bool), 2, 6, g).sum(1).min()) >= 2
