"""GPU decision-tree engine: evaluate thousands of trees at once, and grow many greedy trees at once.

Tree layout ("heap"): a complete binary tree of depth D.
    internal nodes 0 .. I-1   (I = 2^D - 1), node i has children 2i+1 (left) and 2i+2 (right)
    leaves         I .. T-1   (T = 2^(D+1) - 1)
A tree is two integer vectors of length I:
    feat[i] = which gene node i looks at
    thr[i]  = bin threshold: a cell goes RIGHT if its binned expression > thr[i]
    thr[i] = B-1 can never be exceeded, so it means "no split here" (every cell goes left).
Leaf labels are not searched: each leaf predicts the (class-balanced) majority of the
training cells that reach it.

All errors are BALANCED errors: every cell carries weight 1 / (cells of its type * number
of types), so each cell type counts the same and the weights of a split sum to 1.
"""
import torch


class TreeEngine:
    def __init__(self, data, depth, device='cpu', mem_gb=2.0, min_eval_cells=1):
        self.device = torch.device(device)
        self.D = depth
        self.I, self.L, self.T = 2 ** depth - 1, 2 ** depth, 2 ** (depth + 1) - 1
        self.B, self.C, self.G = data.n_bins, len(data.classes), data.Xb.shape[1]
        self.mem = int(mem_gb * 1e9)
        self.XT, self.y, self.w, self.n = {}, {}, {}, {}
        for s in ('train', 'val', 'test'):
            idx = data.idx(s)
            if len(idx) == 0:
                continue
            y = torch.as_tensor(data.y[idx], dtype=torch.long)
            cnt = torch.bincount(y, minlength=self.C).float()
            # On val/test, a cell type with only a handful of cells would make the balanced
            # error jump by 1/C for a single cell, so types below min_eval_cells are not scored.
            scored = cnt >= (min_eval_cells if s != 'train' else 1)
            w = scored[y].float() / (cnt[y] * scored.sum())
            self.scored = getattr(self, 'scored', {})
            self.scored[s] = scored
            self.XT[s] = torch.as_tensor(data.Xb[idx].T.copy()).contiguous().to(self.device)   # genes x cells
            self.y[s], self.w[s], self.n[s] = y.to(self.device), w.to(self.device), len(idx)
        # sub[t, j] is True when node j lies in the subtree rooted at t (used by subtree crossover)
        sub = torch.eye(self.I, dtype=torch.bool)
        for t in range(self.I - 1, -1, -1):
            for c in (2 * t + 1, 2 * t + 2):
                if c < self.I:
                    sub[t] |= sub[c]
        self.sub = sub.to(self.device)
        self.node_depth = torch.floor(torch.log2(torch.arange(1, self.T + 1).float())).long().to(self.device)

    # ------------------------------------------------------------------ routing
    def route(self, feat, thr, split):
        """Send every cell of `split` down every tree. Returns the leaf index (0..L-1), shape [P, N]."""
        XT = self.XT[split]
        node = torch.zeros(feat.shape[0], XT.shape[1], dtype=torch.long, device=self.device)
        for _ in range(self.D):
            x = XT.gather(0, feat.gather(1, node))          # expression of the node's gene, per cell
            node = 2 * node + 1 + (x > thr.gather(1, node)).long()
        return node - self.I

    def _heap_counts(self, leaf, split):
        """Weighted class counts for every node of the heap, shape [P, T, C]."""
        P = leaf.shape[0]
        cnt = torch.zeros(P, self.L * self.C, device=self.device)
        cnt.scatter_add_(1, leaf * self.C + self.y[split], self.w[split].expand(P, -1))
        cur = cnt.view(P, self.L, self.C)
        levels = [cur]
        for d in range(self.D - 1, -1, -1):                 # a parent's counts = sum of its two children
            cur = cur.view(P, 2 ** d, 2, self.C).sum(2)
            levels.append(cur)
        return torch.cat(levels[::-1], dim=1)

    def _labels(self, heap):
        """Majority label of every node; an empty node inherits its parent's label."""
        tot, lab = heap.sum(-1), heap.argmax(-1)
        for d in range(1, self.D + 1):
            lo, hi = 2 ** d - 1, 2 ** (d + 1) - 1
            parent = lab[:, 2 ** (d - 1) - 1: lo].repeat_interleave(2, dim=1)
            lab[:, lo:hi] = torch.where(tot[:, lo:hi] > 0, lab[:, lo:hi], parent)
        return lab

    def _chunk(self, P):
        n = max(self.n.values())
        return max(1, min(P, self.mem // (48 * n)))

    # --------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self, feat, thr, splits=(), stats=False):
        """Fit leaf labels on the training cells and score the trees.

        Returns a dict with
            err_train [P]   balanced training error
            n_eff     [P]   number of splits that really separate cells
            err_<s>   [P]   balanced error on every split named in `splits`
        and, when stats=True, the per-node class counts `heap_train`, `heap_<s>` [P, T, C]
        and the node labels `lab` [P, T] that node_errors.node_stats turns into node errors.
        """
        out = {}
        for a in range(0, feat.shape[0], self._chunk(feat.shape[0])):
            f, t = feat[a:a + self._chunk(feat.shape[0])], thr[a:a + self._chunk(feat.shape[0])]
            heap = self._heap_counts(self.route(f, t, 'train'), 'train')
            lab, tot = self._labels(heap), heap.sum(-1)
            leaf_lab = lab[:, self.I:]
            part = {'err_train': 1.0 - heap[:, self.I:].max(-1).values.sum(1),
                    'n_eff': ((tot[:, 1::2] > 0) & (tot[:, 2::2] > 0)).sum(1)}
            if stats:
                part['heap_train'], part['lab'] = heap, lab
            for s in splits:
                leaf = self.route(f, t, s)
                hit = leaf_lab.gather(1, leaf) == self.y[s]
                part[f'err_{s}'] = 1.0 - (hit.float() * self.w[s]).sum(1)
                if stats:
                    part[f'heap_{s}'] = self._heap_counts(leaf, s)
            for k, v in part.items():
                out.setdefault(k, []).append(v)
        return {k: torch.cat(v) for k, v in out.items()}

    @torch.no_grad()
    def predict(self, feat, thr, split):
        """Predicted labels of ONE tree for the cells of `split` (used for confusion matrices)."""
        f, t = feat.view(1, -1), thr.view(1, -1)
        lab = self._labels(self._heap_counts(self.route(f, t, 'train'), 'train'))
        return lab[:, self.I:].gather(1, self.route(f, t, split))[0]

    # ------------------------------------------------------------- greedy CART
    @torch.no_grad()
    def build_cart(self, panel, psize, q=None, root_rank=None, gen=None, uniform=None, entropy=None,
                   init=None, frozen=None):
        """Grow one greedy tree per row of `panel`, all at once (histogram CART).

        panel [Tn, K]  gene ids each tree may use (padded), psize [Tn] how many are real.
        q     [Tn]     share of the panel each node may look at (1 = plain CART, <1 = randomised,
                       like a random forest), which gives diverse seeds.
        root_rank [Tn] force the root to use the r-th best gene (0 = best). CODBA uses this to
                       start its sub-populations in different regions of the search space.
        uniform [Tn]   bool: grow this tree with every CELL weighted equally instead of every
                       cell TYPE. Class-balanced greedy trees peel off rare types one at a time
                       (a long chain); cell-weighted ones split the big types first (a bushy
                       tree). Both shapes are useful starting material for the search.
        entropy [Tn]   bool: choose splits by entropy (information gain) instead of Gini.
                       Gini rewards carving out one pure group; entropy rewards splits that
                       sort all types at once, which matters a lot when depth is limited.
        init, frozen   init = (feat, thr) of existing trees and frozen [Tn, I] bool: frozen nodes
                       keep their split from `init`, every other node is chosen greedily. This
                       is the "regrow" move: keep the top of a tree, regrow one subtree.
        """
        Tn, K = panel.shape
        N, B, C, dev = self.n['train'], self.B, self.C, self.device
        feat = panel[:, :1].repeat(1, self.I)
        thr = torch.full((Tn, self.I), B - 1, dtype=torch.long, device=dev)
        per_tree = K * N * 12 + (2 ** (self.D - 1)) * K * B * C * 24
        step = max(1, min(Tn, self.mem // per_tree))
        y, w = self.y['train'], self.w['train']
        ar_k = torch.arange(K, device=dev)
        for a in range(0, Tn, step):
            pan, ps = panel[a:a + step], psize[a:a + step]
            n = pan.shape[0]
            Xp = self.XT['train'][pan]                                  # [n, K, N] binned expression
            node = torch.zeros(n, N, dtype=torch.long, device=dev)      # position inside the current level
            pad = ar_k[None, :] >= ps[:, None]                          # padded panel slots
            wt = w.expand(n, N)
            if uniform is not None:
                wt = torch.where(uniform[a:a + step, None], torch.full_like(wt, 1.0 / N), wt)
            for d in range(self.D):
                nn = 2 ** d
                idx = ((node[:, None, :] * K + ar_k[None, :, None]) * B + Xp) * C + y
                hist = torch.zeros(n, nn * K * B * C, device=dev)
                hist.scatter_add_(1, idx.view(n, -1), wt[:, None, :].expand(n, K, N).reshape(n, -1))
                del idx
                hist = hist.view(n, nn, K, B, C)                        # class counts per node, gene, bin
                tot = hist.sum(3, keepdim=True)
                left = hist.cumsum(3)[:, :, :, :B - 1]                  # cells with bin <= b go left
                right = (tot - left).clamp_min(0)               # rounding can leave -1e-9, which breaks log
                nl, nr, nt = left.sum(-1), right.sum(-1), tot.sum(-1)
                # n * Gini = n - sum(c^2) / n ; gain = impurity before - impurity after
                imp = lambda c, m: m - (c * c).sum(-1) / m.clamp_min(1e-12)
                gain = imp(tot, nt) - imp(left, nl) - imp(right, nr)    # [n, nn, K, B-1]
                if entropy is not None and bool(entropy[a:a + step].any()):
                    # n * H = n log n - sum(c log c)
                    ent = lambda c, m: torch.xlogy(m, m) - torch.xlogy(c, c).sum(-1)
                    gain_e = ent(tot, nt) - ent(left, nl) - ent(right, nr)
                    gain = torch.where(entropy[a:a + step, None, None, None], gain_e, gain)
                bad = (nl <= 0) | (nr <= 0) | pad[:, None, :, None]
                if q is not None:
                    hide = torch.rand(n, nn, K, device=dev, generator=gen) >= q[a:a + step, None, None]
                    bad = bad | hide[..., None]
                gain = gain.masked_fill(bad, -1.0)
                best, flat = gain.view(n, nn, -1).max(-1)
                k, b = flat // (B - 1), flat % (B - 1)
                if d == 0 and root_rank is not None:                    # forced root gene
                    per_gene, per_bin = gain[:, 0].max(-1)              # [n, K]
                    order = per_gene.argsort(1, descending=True)
                    rk = torch.minimum(root_rank[a:a + step], ps - 1).view(n, 1)
                    k0 = order.gather(1, rk)
                    ok = per_gene.gather(1, k0) > 1e-9
                    k = torch.where(ok, k0, k)
                    b = torch.where(ok, per_bin.gather(1, k0), b)
                    best = torch.where(ok, per_gene.gather(1, k0), best)
                split_ok = best > 1e-9
                b = torch.where(split_ok, b, torch.full_like(b, B - 1))
                lo = nn - 1
                gene = pan.gather(1, k)
                if frozen is not None:
                    fr = frozen[a:a + step, lo:lo + nn]
                    gene = torch.where(fr, init[0][a:a + step, lo:lo + nn], gene)
                    b = torch.where(fr, init[1][a:a + step, lo:lo + nn], b)
                feat[a:a + step, lo:lo + nn] = gene
                thr[a:a + step, lo:lo + nn] = b
                x = self.XT['train'].gather(0, gene.gather(1, node))
                node = 2 * node + (x > b.gather(1, node)).long()
        return feat, thr
