"""The bi-level problem.

    Upper level (leader):   choose a gene panel x_u
        minimise  F(x_u) = balanced error of tree*(x_u) on VALIDATION technologies
                           + lambda * |panel| / panel_max
    Lower level (follower): given the panel, choose the tree x_l
        minimise  f(x_l) = balanced error on TRAINING technologies
                           + beta * (splits used) / (splits available)

tree*(x_u) is the lower level's answer for that panel. The two levels look at different
technologies, so their objectives really differ: a tree can fit the training technologies
perfectly with genes that mean nothing elsewhere, and only the upper level can see that.

Every solver pays for its work in the same currency, "tree evaluations" (FE): routing one
tree over the training cells costs 1, over validation cells costs n_val / n_train, and
growing one greedy tree costs `cart_fe_cost` (measured on the hardware).
"""
import numpy as np
import torch
from .tree_gpu import TreeEngine
from .node_errors import node_stats


# The four greedy rules used to seed the lower level (and as the no-search baseline).
GREEDY_STYLES = ['entropy, cell types weighted equally', 'Gini, cell types weighted equally',
                 'entropy, cells weighted equally', 'Gini, cells weighted equally']


class Problem:
    def __init__(self, cfg, data, device='cpu'):
        p = cfg['problem']
        self.cfg, self.data = cfg, data
        self.eng = TreeEngine(data, p['depth'], device, cfg['budget']['mem_gb'], p.get('min_eval_cells', 1))
        self.kmin, self.kmax = p['panel_min'], min(p['panel_max'], self.eng.G)
        self.lam, self.beta = p['lambda_panel'], p['beta_nodes']
        self.cart_cost = cfg['budget'].get('cart_fe_cost') or 30.0
        self.fe = 0.0
        self.val_ratio = self.eng.n['val'] / self.eng.n['train']
        # ANOVA F ranking on the training cells: only used to bias the starting panels.
        from sklearn.feature_selection import f_classif
        tr = data.idx('train')
        F = np.nan_to_num(f_classif(data.X[tr], data.y[tr])[0])
        self.filter_order = torch.as_tensor(np.argsort(-F).copy(), device=self.eng.device)

    # ---- lower level -------------------------------------------------------
    def lower(self, feat, thr):
        """Lower objective for a batch of trees [M, I]."""
        r = self.eng.evaluate(feat, thr)
        self.fe += feat.shape[0]
        return r['err_train'] + self.beta * r['n_eff'] / self.eng.I

    # ---- upper level -------------------------------------------------------
    def upper(self, psize, feat, thr, stats=False):
        """Upper objective for panels of size psize [M] whose lower-level answer is (feat, thr)."""
        r = self.eng.evaluate(feat, thr, splits=('val',), stats=stats)
        self.fe += feat.shape[0] * (1 + self.val_ratio)
        out = {'F': r['err_val'] + self.lam * psize / self.kmax, 'err_val': r['err_val'],
               'err_train': r['err_train']}
        if stats:
            out['stats'] = node_stats(r['heap_train'], r['lab'], self.eng.D, r['heap_val'])
        return out

    def cart(self, panel, psize, q=None, root_rank=None, gen=None, style=None, init=None, frozen=None):
        """Greedy trees. style [T] in 0..3 picks the greedy rule (see GREEDY_STYLES)."""
        self.fe += panel.shape[0] * self.cart_cost
        if style is None:
            style = torch.zeros(panel.shape[0], dtype=torch.long, device=panel.device)
        return self.eng.build_cart(panel, psize, q, root_rank, gen, uniform=style >= 2, entropy=style % 2 == 0,
                                   init=init, frozen=frozen)

    # ---- final report (test technologies; never used during the search) -----
    def report(self, mask, feat, thr):
        from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
        eng = self.eng
        f, t = feat.view(1, -1), thr.view(1, -1)
        r = eng.evaluate(f, t, splits=('val', 'test'))
        pred = eng.predict(feat, thr, 'test').cpu().numpy()
        y = eng.y['test'].cpu().numpy()
        present = np.flatnonzero(eng.scored['test'].cpu().numpy())
        keep = np.isin(y, present)                          # only cell types with enough test cells are scored
        y, pred = y[keep], pred[keep]
        used = torch.unique(feat[(self._effective(f, t))[0]])
        return {
            'err_train': float(r['err_train']), 'err_val': float(r['err_val']),
            'err_test': float(r['err_test']),
            'acc_test': float(accuracy_score(y, pred)),
            'f1_test': float(f1_score(y, pred, labels=present, average='macro', zero_division=0)),
            'panel_size': int(mask.sum()), 'genes_used': int(len(used)), 'splits_used': int(r['n_eff']),
            'F': float(r['err_val']) + self.lam * int(mask.sum()) / self.kmax,
            'confusion': confusion_matrix(y, pred, labels=np.arange(eng.C)).tolist(),
        }

    def _effective(self, feat, thr):
        """Boolean [M, I]: splits that really separate training cells."""
        r = self.eng.evaluate(feat, thr, stats=True)
        tot = r['heap_train'].sum(-1)
        return (tot[:, 1::2] > 0) & (tot[:, 2::2] > 0)

    def tree_stats(self, feat, thr, splits=('val', 'test')):
        """Per-node statistics of ONE tree on train and on each split, as numpy arrays (for plots)."""
        eng = self.eng
        r = eng.evaluate(feat.view(1, -1), thr.view(1, -1), splits=splits, stats=True)
        out = {'lab': r['lab'][0].cpu().numpy(), 'heap_train': r['heap_train'][0].cpu().numpy()}
        st = node_stats(r['heap_train'], r['lab'], eng.D, n_cells=eng.n['train'])
        out['train'] = {k: v[0].cpu().numpy() for k, v in st.items()}
        for s in splits:
            sv = node_stats(r['heap_train'], r['lab'], eng.D, r[f'heap_{s}'])
            out[s] = {k: sv[k][0].cpu().numpy() for k in ('p_val', 'r_val', 'R_val', 'gap', 'R_val_sub', 'gain_val')}
            out[f'heap_{s}'] = r[f'heap_{s}'][0].cpu().numpy()
        return out
