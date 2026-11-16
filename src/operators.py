"""Search operators, all batched on the GPU and driven by one torch.Generator `g`.

Upper level: a gene panel is a boolean mask over the candidate genes.
Lower level: a tree is (feat, thr), two integer vectors over the internal nodes.
"""
import torch


def rand(g, *shape):
    return torch.rand(*shape, device=g.device, generator=g)


def randint(g, high, shape):
    return torch.randint(high, shape, device=g.device, generator=g)


def tournament(fit, n, g):
    """Binary tournament inside each row of fit [R, P] (lower is better). Returns indices [R, n]."""
    a, b = randint(g, fit.shape[1], (fit.shape[0], n)), randint(g, fit.shape[1], (fit.shape[0], n))
    return torch.where(fit.gather(1, a) <= fit.gather(1, b), a, b)


# ─────────────────────────────── upper level: gene panels ───────────────────────────────

def repair_mask(mask, kmin, kmax, g):
    """Keep every panel between kmin and kmax genes: drop random extras, add random genes if too few."""
    score = rand(g, *mask.shape) * mask
    kth = score.topk(kmax, dim=1).values[:, -1:]
    mask = mask & (score >= kth)
    need = (kmin - mask.sum(1)).clamp_min(0)
    if need.any():
        rank = (rand(g, *mask.shape) * ~mask).argsort(1, descending=True).argsort(1)
        mask = mask | ((rank < need[:, None]) & ~mask)
    return mask


def panel_index(mask, kmax):
    """Mask [M, G] -> padded list of gene ids [M, kmax] and the panel sizes [M]."""
    return mask.float().topk(kmax, dim=1).indices, mask.sum(1)


def panel_crossover(a, b, rate, g):
    """Uniform crossover: each gene's in/out state comes from either parent."""
    child = torch.where(rand(g, *a.shape) < 0.5, a, b)
    return torch.where(rand(g, a.shape[0], 1) < rate, child, a)


def panel_mutate(mask, remove_rate, add_max, g, add_w=None, rm_factor=None):
    """Drop about `remove_rate` genes and add 0..add_max genes.

    add_w [G] or [M, G]: how likely each gene is to be added (uniform if None).
    rm_factor [M, G]:    multiplies each gene's chance of being dropped (1 if None).
    NE-CEMBA's panel feedback only changes these two weights.
    """
    M, G = mask.shape
    p_rm = remove_rate / mask.sum(1, keepdim=True).clamp_min(1)
    if rm_factor is not None:
        p_rm = p_rm * rm_factor
    out = mask & ~(rand(g, M, G) < p_rm)
    w = torch.ones(M, G, device=mask.device) if add_w is None else add_w.expand(M, G).clone()
    w = w.masked_fill(mask, 0) + 1e-12
    pick = torch.multinomial(w, add_max, replacement=False, generator=g)
    use = torch.arange(add_max, device=mask.device)[None, :] < randint(g, add_max + 1, (M, 1))
    add = torch.zeros_like(mask)
    add.scatter_(1, pick, use)
    return out | add


def jaccard_diversity(mask):
    """Mean pairwise Jaccard distance between panels: 0 = all identical, 1 = no shared genes."""
    m = mask.float()
    inter = m @ m.T
    union = m.sum(1)[:, None] + m.sum(1)[None, :] - inter
    d = 1 - inter / union.clamp_min(1)
    n = len(m)
    return float((d.sum() - d.diag().sum()) / max(n * (n - 1), 1))


# ──────────────────────────────── lower level: trees ────────────────────────────────

def sample_gene(panel, psize, n_nodes, g):
    """A random panel gene for every node of every tree. panel [M, K], psize [M] -> [M, n_nodes]."""
    slot = (rand(g, panel.shape[0], n_nodes) * psize[:, None]).long()
    return panel.gather(1, torch.minimum(slot, psize[:, None] - 1))


def tree_crossover(fa, ta, fb, tb, sub, g):
    """Subtree crossover: the child is parent A with one random subtree taken from parent B."""
    m = sub[randint(g, sub.shape[0], (fa.shape[0],))]
    return torch.where(m, fb, fa), torch.where(m, tb, ta)


def tree_mutate(feat, thr, panel, psize, B, g, pm=None, hit=None):
    """Change some nodes. For each chosen node, one of:
        40%  new gene from the panel, with a new random threshold
        40%  move the threshold up or down by 1-2 bins
        20%  switch the split off (a simpler tree) or back on
    Chosen nodes: each with probability pm, or exactly the nodes marked in `hit`."""
    M, I = feat.shape
    if hit is None:
        hit = rand(g, M, I) < pm
    kind = rand(g, M, I)
    new_thr = randint(g, B - 1, (M, I))
    step = randint(g, 2, (M, I)) + 1
    moved = (thr.clamp_max(B - 2) + torch.where(rand(g, M, I) < 0.5, step, -step)).clamp(0, B - 2)
    toggled = torch.where(thr >= B - 1, new_thr, torch.full_like(thr, B - 1))
    t2 = torch.where(kind < 0.4, new_thr, torch.where(kind < 0.8, moved, toggled))
    f2 = torch.where(kind < 0.4, sample_gene(panel, psize, I, g), feat)
    return torch.where(hit, f2, feat), torch.where(hit, t2, thr)


def mutate_one_node(feat, thr, panel, psize, B, g, w=None):
    """A local-search neighbour: change exactly one node per tree.
    w [M, I] = how likely each node is to be the one (uniform if None)."""
    M, I = feat.shape
    node = randint(g, I, (M, 1)) if w is None else torch.multinomial(w, 1, generator=g)
    hit = torch.zeros(M, I, dtype=torch.bool, device=feat.device).scatter_(1, node, True)
    return tree_mutate(feat, thr, panel, psize, B, g, hit=hit)


def repair_to_panel(feat, mask, panel, psize, g):
    """Nodes that use a gene outside the tree's panel get a random panel gene instead."""
    bad = ~mask.gather(1, feat)
    return torch.where(bad, sample_gene(panel, psize, feat.shape[1], g), feat)


def tree_diversity(feat, thr):
    """Lower population diversity: share of nodes on which two trees differ, averaged over pairs.
    feat, thr [U, P, I] -> [U]."""
    code = feat * 64 + thr
    diff = (code[:, :, None, :] != code[:, None, :, :]).float().mean(-1)
    P = feat.shape[1]
    return diff.sum((1, 2)) / max(P * (P - 1), 1)
