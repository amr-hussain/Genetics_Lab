"""The five ways to answer "what is the best tree for this gene panel?".

GA-single   no lower-level search: grow one greedy CART tree.              (single-level baseline)
Nested      run a full GA on trees for every panel.                         (the slow reference)
CODBA       split the lower population into sub-populations that start in different regions,
            evolve them separately, archive each one's best, then cross everyone with the archive.
CEMBA       every panel keeps a small lower population that its children inherit; the population
            is improved by local search; islands of panels exchange their best members.
NE-CEMBA    CEMBA + two node-error feedback links (see ne_cemba.py).
GA-single-FB  GA-single + NE-CEMBA's second link only (panel feedback, no lower-level search).

Where CODBA/CEMBA are adapted from the originals, the docstrings say so.
"""
import torch
from .. import operators as op
from .base import Solver
from . import ne_cemba as ne


class CreditMixin:
    """NE link 2 (tree-to-panel feedback): per-gene credit from the validation gain of the
    splits that use the gene, which biases panel mutation. See ne_cemba.py."""
    feedback = False

    def init_credit(self):
        self.credit = torch.zeros(self.eng.G, device=self.dev)

    def mutation_weights(self, mask):
        if not self.feedback:
            return None, None
        return ne.panel_weights(self.credit, mask, self.cfg['ne']['eta'], self.g)

    def update_credit(self):
        if self.feedback:
            self.credit = ne.update_credit(self.credit, self.pop['feat'], self.pop['gain_val'], self.cfg['ne']['rho'])

    def extra_state(self):
        return {'credit': self.credit}

    def load_extra_state(self, s):
        self.credit = s['credit']


class GASingle(CreditMixin, Solver):
    name = 'GA-single'

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.init_credit()

    def after_generation(self):
        self.update_credit()

    def evaluate(self, mask, warm=None):
        # grow the four plain greedy trees and keep the one the lower objective prefers.
        # No search at the lower level.
        panel, ps = self.panels(mask)
        feat, thr = self.seed_trees(panel, ps, 4, 4)
        I = self.eng.I
        fit = self.prob.lower(feat.reshape(-1, I), thr.reshape(-1, I)).view(-1, 4)
        feat, thr = self._best_of(feat, thr, fit)
        r = self.prob.upper(ps, feat, thr, stats=self.feedback)
        out = {'F': r['F'], 'err_val': r['err_val'], 'err_train': r['err_train'], 'feat': feat, 'thr': thr,
               'div_low': torch.zeros(len(mask), device=self.dev)}
        if self.feedback:
            out['gain_val'] = r['stats']['gain_val']
        return out


class Nested(Solver):
    name = 'Nested'

    def evaluate(self, mask, warm=None, trace=None):
        c = self.cfg['nested']
        panel, ps = self.panels(mask)
        feat, thr = self.seed_trees(panel, ps, c['pop'], self.low['n_cart'])
        feat, thr, fit = self.lower_ga(feat, thr, panel, ps, c['gens'], trace)
        bf, bt = self._best_of(feat, thr, fit)
        r = self.prob.upper(ps, bf, bt)
        return {'F': r['F'], 'err_val': r['err_val'], 'err_train': r['err_train'], 'feat': bf, 'thr': bt,
                'div_low': op.tree_diversity(feat, thr)}


class CODBA(Solver):
    """Co-evolutionary decomposition-based algorithm (Chaabani, Bechikh, Ben Said).

    Lower level, as in the original: (1) decomposition into M sub-populations spread over the
    search space, (2) independent evolution of each, (3) an archive of each sub-population's
    best, (4) co-evolution: every individual is crossed with an archive member.
    Adaptation: "spread over the search space" is done by forcing sub-population m to grow its
    seed tree from the m-th best root gene, so each one explores trees with a different root.
    The original runs the sub-populations in threads; here they run as one GPU batch.
    """
    name = 'CODBA'

    def evaluate(self, mask, warm=None, trace=None):
        c = self.cfg['codba']
        M, S, I = c['subpops'], c['sub_size'], self.eng.I
        U = len(mask)
        panel, ps = self.panels(mask)
        panM, psM = panel.repeat_interleave(M, 0), ps.repeat_interleave(M)
        rank = torch.arange(M, device=self.dev).repeat(U)[:, None]              # root gene rank per sub-population
        feat, thr = self.seed_trees(panM, psM, S, 1, root_rank=rank,            # [U*M, S, I]
                                    style=rank[:, 0] % 4)                       # and a different greedy rule each
        feat, thr, fit = self.lower_ga(feat, thr, panM, psM, c['gens'], trace)  # independent evolution
        panS, psS = panM.repeat_interleave(S, 0), psM.repeat_interleave(S)
        for _ in range(c['coevo_gens']):                                        # co-evolution with the archive
            af, at = self._best_of(feat, thr, fit)                              # archive: best of each sub-population
            af, at = af.view(U, M, I), at.view(U, M, I)
            pick = op.randint(self.g, M, (U, M * S))[..., None].expand(-1, -1, I)
            pf, pt = af.gather(1, pick).reshape(-1, I), at.gather(1, pick).reshape(-1, I)
            cf, ct = op.tree_crossover(feat.reshape(-1, I), thr.reshape(-1, I), pf, pt, self.eng.sub, self.g)
            cf, ct = op.tree_mutate(cf, ct, panS, psS, self.eng.B, self.g, pm=self.low['pm_node'])
            sel = (op.rand(self.g, len(cf)) < self.low['regrow_frac']).nonzero().flatten()
            if len(sel):
                cf[sel], ct[sel] = self.regrow(feat.reshape(-1, I)[sel], thr.reshape(-1, I)[sel], panS[sel], psS[sel])
            cfit = self.prob.lower(cf, ct).view(U * M, S)
            feat, thr, fit = self._keep_best(torch.cat([feat, cf.view(U * M, S, I)], 1),
                                             torch.cat([thr, ct.view(U * M, S, I)], 1),
                                             torch.cat([fit, cfit], 1), S)
            if trace is not None:
                trace.append({'best': fit.view(U, -1).min(1).values.mean().item(),
                              'div': op.tree_diversity(feat.view(U, M * S, I), thr.view(U, M * S, I)).mean().item(),
                              'phase': 'co-evolution'})
        feat, thr, fit = feat.view(U, M * S, I), thr.view(U, M * S, I), fit.view(U, M * S)
        bf, bt = self._best_of(feat, thr, fit)
        r = self.prob.upper(ps, bf, bt)
        return {'F': r['F'], 'err_val': r['err_val'], 'err_train': r['err_train'], 'feat': bf, 'thr': bt,
                'div_low': op.tree_diversity(feat, thr)}


class CEMBA(CreditMixin, Solver):
    """Co-evolutionary migration-based algorithm (Said, Bechikh, Louati, Aldaej, Ben Said).

    Kept from the original: several upper populations (islands), each paired with lower
    populations that persist between generations instead of being restarted; a local search
    at the lower level; migration of the best members every `migrate_every` generations.
    Adaptations: the original is multi-objective and uses indicator-based selection (IBEA /
    IBMOLS); our two levels each have one objective, so selection is by that objective and the
    local search is first-improvement hill climbing. Each panel owns its lower population and
    passes it to its children, whose trees are repaired to the child's panel.
    """
    name = 'CEMBA'
    ls_mode = 'uniform'          # which node the local search changes: uniform | reach | risk
    feedback = False             # tree-to-panel feedback (NE-CEMBA link 2)

    def __init__(self, prob, cfg, *a, **k):
        self.islands = cfg['cemba']['islands']
        super().__init__(prob, cfg, *a, **k)
        self.init_credit()

    def evaluate(self, mask, warm=None, trace=None):
        c = self.cfg['cemba']
        P, I, U = c['lower_pop'], self.eng.I, len(mask)
        panel, ps = self.panels(mask)
        panP, psP = panel.repeat_interleave(P, 0), ps.repeat_interleave(P)
        if warm is None:
            feat, thr = self.seed_trees(panel, ps, P, self.low['n_cart'])
            fit = self.prob.lower(feat.reshape(-1, I), thr.reshape(-1, I)).view(U, P)
        else:                                               # inherit the parent's trees + one fresh CART tree
            wf = op.repair_to_panel(warm['low_f'].reshape(-1, I), mask.repeat_interleave(P, 0), panP, psP, self.g)
            cf, ct = self.prob.cart(panel, ps)
            feat = torch.cat([wf.view(U, P, I), cf[:, None]], 1)
            thr = torch.cat([warm['low_t'], ct[:, None]], 1)
            fit = self.prob.lower(feat.reshape(-1, I), thr.reshape(-1, I)).view(U, P + 1)
            feat, thr, fit = self._keep_best(feat, thr, fit, P)
        feat, thr, fit = feat.reshape(-1, I), thr.reshape(-1, I), fit.reshape(-1)
        w = None
        for it in range(c['ls_rounds']):                    # local search: change one node, keep if better
            if self.ls_mode != 'uniform' and it % self.cfg['ne']['refresh'] == 0:
                w = ne.node_weights(self.prob, feat, thr, self.ls_mode, self.cfg['ne']['gamma_gap'])
            nf, nt = op.mutate_one_node(feat, thr, panP, psP, self.eng.B, self.g, w)
            sel = (op.rand(self.g, len(feat)) < self.low['regrow_frac']).nonzero().flatten()
            if len(sel):                                    # some neighbours come from the "regrow" move
                nf[sel], nt[sel] = self.regrow(feat[sel], thr[sel], panP[sel], psP[sel],
                                               None if w is None else w[sel])
            nfit = self.prob.lower(nf, nt)
            better = nfit < fit
            feat = torch.where(better[:, None], nf, feat)
            thr = torch.where(better[:, None], nt, thr)
            fit = torch.where(better, nfit, fit)
            if trace is not None:
                trace.append({'best': fit.view(U, P).min(1).values.mean().item(),
                              'div': op.tree_diversity(feat.view(U, P, I), thr.view(U, P, I)).mean().item(),
                              'accepted': better.float().mean().item()})
        feat, thr, fit = feat.view(U, P, I), thr.view(U, P, I), fit.view(U, P)
        bf, bt = self._best_of(feat, thr, fit)
        r = self.prob.upper(ps, bf, bt, stats=self.feedback)
        out = {'F': r['F'], 'err_val': r['err_val'], 'err_train': r['err_train'], 'feat': bf, 'thr': bt,
               'div_low': op.tree_diversity(feat, thr), 'low_f': feat, 'low_t': thr}
        if self.feedback:
            out['gain_val'] = r['stats']['gain_val']
        return out

    def after_generation(self):
        self.update_credit()
        c = self.cfg['cemba']
        K, n, m = self.islands, self.n, c['migrants']
        if K > 1 and self.gen > 0 and self.gen % c['migrate_every'] == 0:
            # ring migration: the best m of island k replace the worst m of island k+1
            F = self.pop['F'].view(K, n)
            base = (torch.arange(K, device=self.dev) * n)[:, None]
            best = (F.topk(m, dim=1, largest=False).indices + base).reshape(-1)
            worst = (F.topk(m, dim=1, largest=True).indices + base).roll(1, 0).reshape(-1)
            self.pop = {k: v.index_copy(0, worst, v[best]) for k, v in self.pop.items()}

class CEMBAReach(CEMBA):
    """Control for NE-CEMBA's link 1: local search picks uniformly among nodes that cells reach."""
    name = 'CEMBA-reach'
    ls_mode = 'reach'


class NECEMBA(CEMBA):
    name = 'NE-CEMBA'
    ls_mode = 'risk'
    feedback = True


class NECEMBANoLS(CEMBA):
    """Ablation: panel feedback only (local search picks nodes uniformly)."""
    name = 'NE-CEMBA-noLS'
    feedback = True


class NECEMBANoFB(CEMBA):
    """Ablation: node-risk-directed local search only (no panel feedback)."""
    name = 'NE-CEMBA-noFB'
    ls_mode = 'risk'


class GASingleFB(GASingle):
    """GA-single + NE link 2 only: node-error feedback steers the panel search, no lower-level search."""
    name = 'GA-single-FB'
    feedback = True


METHODS = {c.name: c for c in (GASingle, GASingleFB, Nested, CODBA, CEMBA, CEMBAReach, NECEMBA, NECEMBANoLS, NECEMBANoFB)}
