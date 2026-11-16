"""How wrong is each node of a decision tree?  Every measure used in the tutorial lives here.

For a node t with class counts c_1..c_K (n = their sum, N = all cells):

    p(t)        = n / N                      share of the data that reaches t
    r(t)        = 1 - max_k c_k / n          misclassification rate if t were a leaf
    gini(t)     = 1 - sum_k (c_k / n)^2      chance two random cells of t disagree
    entropy(t)  = - sum_k (c_k/n) log2(c_k/n)
    R(t)        = r(t) * p(t)                node risk: t's share of the total error
    R(T_t)      = sum of R over the leaves below t           (subtree risk)
    g(t)        = (R(t) - R(T_t)) / (leaves below t - 1)     cost-complexity "link strength":
                  error saved per extra leaf; the smallest g is the weakest link, pruned first
    pess(t)     = C4.5 pessimistic error: upper confidence bound on r(t) given only n cells
    gain(t)     = R(t) - R(left) - R(right)  error removed by the split at t

With cells from technologies the tree has never seen ("val"), the same node gets
    r_val(t)    = error of t's TRAINING label on the unseen cells that reach t
    gap(t)      = r_val(t) - r(t)            the node's transfer gap
    gain_val(t) = error the split removes on unseen cells (can be negative: a split that
                  only works inside the training technologies)

The torch functions work on batches of heap-layout trees (see tree_gpu.py); the numpy
functions at the bottom work on one compact tree and implement the classical pruning rules.
"""
import numpy as np
import torch


def _up(leaf_vals, D):
    """Sum values from the leaves up to every node of the heap. leaf_vals [P, L] -> [P, T]."""
    cur, levels = leaf_vals, [leaf_vals]
    for d in range(D - 1, -1, -1):
        cur = cur.view(cur.shape[0], 2 ** d, 2).sum(2)
        levels.append(cur)
    return torch.cat(levels[::-1], dim=1)


def node_stats(heap, lab, D, heap_val=None, n_cells=None, z=0.6745):
    """All node measures for a batch of trees.

    heap [P, T, C] training class counts per node (weights sum to 1 at the root),
    lab  [P, T]    node labels, heap_val the same counts for unseen-technology cells.
    """
    I = 2 ** D - 1
    n = heap.sum(-1)
    frac = heap / n.clamp_min(1e-12)[..., None]
    s = {'p': n, 'r': torch.where(n > 0, 1 - frac.max(-1).values, torch.zeros_like(n))}
    s['gini'] = torch.where(n > 0, 1 - (frac ** 2).sum(-1), torch.zeros_like(n))
    s['entropy'] = -(frac * torch.log2(frac.clamp_min(1e-12))).sum(-1)
    s['R'] = n - heap.max(-1).values
    s['R_sub'] = _up(s['R'][:, I:], D)
    s['leaves'] = _up((n[:, I:] > 0).float(), D)
    s['g'] = (s['R'] - s['R_sub']) / (s['leaves'] - 1).clamp_min(1e-12)
    s['g'] = torch.where(s['leaves'] > 1, s['g'], torch.full_like(n, float('inf')))
    if n_cells:                                             # C4.5: upper bound of a binomial proportion
        m = (n * n_cells).clamp_min(1e-9)
        f = s['r']
        s['pess'] = (f + z * z / (2 * m) + z * torch.sqrt((f * (1 - f) / m + z * z / (4 * m * m)).clamp_min(0))) \
            / (1 + z * z / m)
    kids = lambda v: v[:, 1::2] + v[:, 2::2]                # value of left child + right child
    s['gain'] = s['R'][:, :I] - kids(s['R'])
    if heap_val is not None:
        nv = heap_val.sum(-1)
        hit = heap_val.gather(2, lab[..., None]).squeeze(-1)
        s['p_val'] = nv
        s['R_val'] = nv - hit
        s['r_val'] = torch.where(nv > 0, s['R_val'] / nv.clamp_min(1e-12), torch.zeros_like(nv))
        s['gap'] = torch.where((nv > 0) & (n > 0), s['r_val'] - s['r'], torch.zeros_like(nv))
        s['R_val_sub'] = _up(s['R_val'][:, I:], D)
        s['gain_val'] = s['R_val'][:, :I] - kids(s['R_val'])
    return s


# ───────────────────────── one tree, compact form (numpy) ─────────────────────────

class CompactTree:
    """One tree without its empty branches and no-op splits, for drawing and pruning.

    Arrays are indexed by compact node id (0 = root): left/right (-1 at leaves), heap
    (the node's index in the heap layout), gene, thr, depth.
    """

    def __init__(self, feat, thr, tot, D):
        self.left, self.right, self.heap, self.gene, self.thr, self.depth = [], [], [], [], [], []
        I = 2 ** D - 1

        def add(i, depth):
            while i < I:                                    # skip splits that send everything one way
                l, r = 2 * i + 1, 2 * i + 2
                if tot[l] > 0 and tot[r] > 0:
                    break
                if tot[l] <= 0 and tot[r] <= 0:
                    break
                i = l if tot[l] > 0 else r
            me = len(self.heap)
            for arr, v in ((self.left, -1), (self.right, -1), (self.heap, i), (self.gene, -1),
                           (self.thr, -1), (self.depth, depth)):
                arr.append(v)
            if i < I and tot[2 * i + 1] > 0 and tot[2 * i + 2] > 0:
                self.gene[me], self.thr[me] = int(feat[i]), int(thr[i])
                self.left[me] = add(2 * i + 1, depth + 1)
                self.right[me] = add(2 * i + 2, depth + 1)
            return me

        add(0, 0)
        for k in ('left', 'right', 'heap', 'gene', 'thr', 'depth'):
            setattr(self, k, np.array(getattr(self, k)))

    def __len__(self):
        return len(self.heap)

    @property
    def is_leaf(self):
        return self.left < 0


def subtree_sum(left, right, leaf_value, pruned=None):
    """For every node: sum of leaf_value over the leaves below it (a pruned node counts as a leaf)."""
    out = np.array(leaf_value, dtype=float)
    for t in range(len(left) - 1, -1, -1):                  # children always have larger ids
        if left[t] >= 0 and not (pruned is not None and pruned[t]):
            out[t] = out[left[t]] + out[right[t]]
    return out


def ccp_path(left, right, R):
    """Cost-complexity (weakest-link) pruning, Breiman et al. 1984.

    R[t] = risk of node t if it were a leaf. Repeatedly collapse the internal node with the
    smallest g(t). Returns (alphas, list of boolean `pruned` masks); alphas[0] = 0 is the full tree.
    """
    n = len(left)
    pruned = np.zeros(n, dtype=bool)                        # True = node has been collapsed into a leaf
    alive = np.ones(n, dtype=bool)                          # False = node sits below a collapsed node
    alphas, masks = [0.0], [pruned.copy()]
    while True:
        internal = alive & (left >= 0) & ~pruned
        if not internal.any():
            break
        R_sub = subtree_sum(left, right, R, pruned)
        leaves = subtree_sum(left, right, np.ones(n), pruned)
        g = np.full(n, np.inf)
        g[internal] = (R[internal] - R_sub[internal]) / (leaves[internal] - 1)
        t = int(np.argmin(g))
        pruned[t] = True
        stack = [left[t], right[t]]
        while stack:
            c = stack.pop()
            alive[c] = False
            if left[c] >= 0:
                stack += [left[c], right[c]]
        alphas.append(max(float(g[t]), alphas[-1]))
        masks.append(pruned.copy())
    return np.array(alphas), masks


def reduced_error_prune(left, right, R_holdout):
    """Reduced-error pruning (Quinlan 1987): bottom-up, collapse a node whenever doing so does
    not increase the error on held-out cells. R_holdout[t] = held-out risk of t as a leaf.
    This is exact: no search can find a pruned tree with lower held-out error."""
    n = len(left)
    pruned = np.zeros(n, dtype=bool)
    best = np.array(R_holdout, dtype=float)
    for t in range(n - 1, -1, -1):
        if left[t] >= 0:
            below = best[left[t]] + best[right[t]]
            if R_holdout[t] <= below:
                pruned[t] = True
            else:
                best[t] = below
    return pruned, float(best[0])


def pruned_risk(left, right, R, pruned):
    """Total risk of the tree after collapsing the nodes marked in `pruned`."""
    return float(subtree_sum(left, right, R, pruned)[0])


def n_leaves(left, right, pruned):
    return int(subtree_sum(left, right, np.ones(len(left)), pruned)[0])
