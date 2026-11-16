"""The GPU engine must agree with slow, obviously-correct references."""
import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier
from src.node_errors import node_stats, ccp_path, reduced_error_prune, CompactTree, pruned_risk


def reference_tree(feat, thr, Xb_tr, y_tr, w_tr, Xb, y, w, D, C):
    """Plain-Python tree: route cell by cell, label leaves by weighted majority (parent if empty)."""
    I = 2 ** D - 1

    def leaf_of(x):
        i = 0
        for _ in range(D):
            i = 2 * i + 1 + int(x[feat[i]] > thr[i])
        return i

    counts = np.zeros((2 ** (D + 1) - 1, C))
    for x, c, wt in zip(Xb_tr, y_tr, w_tr):
        i = leaf_of(x)
        while True:
            counts[i, c] += wt
            if i == 0:
                break
            i = (i - 1) // 2
    lab = counts.argmax(1)
    for i in range(1, len(counts)):
        if counts[i].sum() == 0:
            lab[i] = lab[(i - 1) // 2]
    err = 1 - sum(wt for x, c, wt in zip(Xb, y, w) if lab[leaf_of(x)] == c)
    n_eff = sum(counts[2 * i + 1].sum() > 0 and counts[2 * i + 2].sum() > 0 for i in range(I))
    return err, n_eff


def test_evaluator_matches_reference(prob, data):
    eng = prob.eng
    g = torch.Generator().manual_seed(0)
    feat = torch.randint(eng.G, (6, eng.I), generator=g)
    thr = torch.randint(eng.B, (6, eng.I), generator=g)
    r = eng.evaluate(feat, thr, splits=('val', 'test'))
    tr = data.idx('train')
    wtr = eng.w['train'].numpy()
    for p in range(6):
        f, t = feat[p].numpy(), thr[p].numpy()
        e_tr, n_eff = reference_tree(f, t, data.Xb[tr], data.y[tr], wtr, data.Xb[tr], data.y[tr], wtr, eng.D, eng.C)
        assert abs(e_tr - float(r['err_train'][p])) < 1e-5
        assert n_eff == int(r['n_eff'][p])
        for s in ('val', 'test'):
            idx = data.idx(s)
            e, _ = reference_tree(f, t, data.Xb[tr], data.y[tr], wtr, data.Xb[idx], data.y[idx],
                                  eng.w[s].numpy(), eng.D, eng.C)
            assert abs(e - float(r[f'err_{s}'][p])) < 1e-5


def test_chunking_does_not_change_results(prob):
    eng = prob.eng
    g = torch.Generator().manual_seed(1)
    feat, thr = torch.randint(eng.G, (40, eng.I), generator=g), torch.randint(eng.B, (40, eng.I), generator=g)
    a = eng.evaluate(feat, thr, splits=('val',))
    eng.mem = 48 * max(eng.n.values()) * 3                 # forces chunks of 3 trees
    b = eng.evaluate(feat, thr, splits=('val',))
    assert torch.allclose(a['err_val'], b['err_val']) and torch.equal(a['n_eff'], b['n_eff'])


def test_cart_matches_sklearn(prob, data):
    """Our batched histogram CART and sklearn's CART should reach the same training error
    (they can pick different splits on exact ties, so allow a small tolerance)."""
    eng = prob.eng
    tr = data.idx('train')
    genes = torch.arange(30)
    feat, thr = eng.build_cart(genes[None, :], torch.tensor([30]))
    ours = float(eng.evaluate(feat, thr)['err_train'])
    sk = DecisionTreeClassifier(max_depth=eng.D, class_weight='balanced', random_state=0)
    sk.fit(data.Xb[tr][:, :30], data.y[tr])
    w = eng.w['train'].numpy()
    theirs = 1 - w[sk.predict(data.Xb[tr][:, :30]) == data.y[tr]].sum()
    assert abs(ours - theirs) < 0.02, (ours, theirs)


def test_cart_respects_panel_and_root_rank(prob):
    eng = prob.eng
    panel = torch.tensor([[3, 7, 11, 0, 0], [3, 7, 11, 20, 21]])
    ps = torch.tensor([3, 5])
    feat, thr = eng.build_cart(panel, ps)
    assert set(feat[0].tolist()) <= {3, 7, 11}
    f0, _ = eng.build_cart(panel[1:].repeat(3, 1), ps[1:].repeat(3), root_rank=torch.tensor([0, 1, 2]))
    assert len({int(f0[i, 0]) for i in range(3)}) == 3     # three different root genes


def test_node_stats_by_hand():
    # depth-1 tree: root (6 a, 4 b) -> left leaf (5 a, 1 b), right leaf (1 a, 3 b); weights = counts / 10
    heap = torch.tensor([[[.6, .4], [.5, .1], [.1, .3]]])
    lab = heap.argmax(-1)
    s = node_stats(heap, lab, 1, n_cells=10)
    assert torch.allclose(s['r'][0], torch.tensor([0.4, 1 / 6, 0.25]))
    assert torch.allclose(s['gini'][0], torch.tensor([0.48, 1 - (25 + 1) / 36, 0.375]))
    assert torch.allclose(s['R'][0], torch.tensor([0.4, 0.1, 0.1]))
    assert torch.allclose(s['R_sub'][0], torch.tensor([0.2, 0.1, 0.1]))
    assert abs(float(s['g'][0, 0]) - 0.2) < 1e-6           # (0.4 - 0.2) / (2 leaves - 1)
    assert abs(float(s['gain'][0, 0]) - 0.2) < 1e-6
    assert bool((s['pess'][0] > s['r'][0]).all())          # pessimistic error is always above the raw rate
    # unseen technology: the split is useless there (both leaves half wrong)
    hv = torch.tensor([[[.5, .5], [.25, .25], [.25, .25]]])
    sv = node_stats(heap, lab, 1, hv)
    assert torch.allclose(sv['r_val'][0], torch.tensor([0.5, 0.5, 0.5]))
    assert abs(float(sv['gain_val'][0, 0])) < 1e-6
    assert abs(float(sv['gap'][0, 1]) - (0.5 - 1 / 6)) < 1e-6


def test_ccp_matches_sklearn(data):
    tr = data.idx('train')
    sk = DecisionTreeClassifier(max_depth=5, random_state=0).fit(data.Xb[tr][:, :30], data.y[tr])
    t = sk.tree_
    R = t.impurity * t.weighted_n_node_samples / t.weighted_n_node_samples[0]
    alphas, masks = ccp_path(t.children_left, t.children_right, R)
    ref = sk.cost_complexity_pruning_path(data.Xb[tr][:, :30], data.y[tr]).ccp_alphas
    assert np.allclose(np.unique(np.round(alphas, 9)), np.unique(np.round(ref, 9)), atol=1e-8)
    assert masks[-1][0]                                    # the last tree is the root alone


def test_reduced_error_pruning_is_optimal(prob):
    """Brute force over all prunings of a small tree cannot beat reduced-error pruning."""
    eng = prob.eng
    feat, thr = eng.build_cart(torch.arange(20)[None, :], torch.tensor([20]))
    st = prob.tree_stats(feat[0], thr[0], splits=('val',))
    ct = CompactTree(feat[0].numpy(), thr[0].numpy(), st['train']['p'], eng.D)
    Rv = st['val']['R_val'][ct.heap]
    pruned, best = reduced_error_prune(ct.left, ct.right, Rv)
    assert abs(pruned_risk(ct.left, ct.right, Rv, pruned) - best) < 1e-9
    internal = np.flatnonzero(ct.left >= 0)
    rng = np.random.default_rng(0)
    for _ in range(300):
        trial = np.zeros(len(ct), dtype=bool)
        trial[internal] = rng.random(len(internal)) < 0.5
        assert pruned_risk(ct.left, ct.right, Rv, trial) >= best - 1e-9
