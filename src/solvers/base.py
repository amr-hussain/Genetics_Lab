"""Shared upper-level evolutionary loop.

Every method uses the same upper-level GA (binary tournament, uniform crossover, add/drop
mutation, elitist replacement, same starting panels for the same seed). The methods differ
ONLY in `evaluate`: how they answer "what is the best tree for this gene panel?".

The population lives in `self.pop`, a dict of tensors whose first dimension is the
individual: mask, F, err_val, feat, thr (its best tree) and anything a method adds.
Individuals are grouped into `islands` equal islands (1 for all methods except CEMBA).
"""
import time
from pathlib import Path
import torch
from .. import operators as op


class Solver:
    name = 'base'
    islands = 1

    def __init__(self, prob, cfg, seed, budget_fe, max_seconds=None, ckpt=None):
        self.prob, self.cfg, self.seed = prob, cfg, seed
        self.eng, self.dev = prob.eng, prob.eng.device
        self.budget, self.max_seconds, self.ckpt = budget_fe, max_seconds, ckpt
        self.g = torch.Generator(device=self.dev)
        self.g.manual_seed(seed)
        self.n = max(2, cfg['upper']['pop'] // self.islands)        # individuals per island
        self.gen, self.elapsed, self.hist, self.pop = 0, 0.0, [], None
        self.low = cfg['lower']

    # ------------------------------------------------------------ to override
    def evaluate(self, mask, warm=None):
        """Solve the lower level for every panel in `mask` and return the population fields
        (at least F, err_val, err_train, feat, thr, div_low). `warm` holds the fields of each
        panel's first parent, for methods that reuse earlier lower-level work."""
        raise NotImplementedError

    def mutation_weights(self, mask):
        """(add_w, rm_factor) for panel_mutate; None = uniform."""
        return None, None

    def after_generation(self):
        pass

    def extra_state(self):
        return {}

    def load_extra_state(self, s):
        pass

    # ------------------------------------------------------------- shared parts
    def initial_masks(self):
        """Starting panels: random sizes; part of each panel comes from the top ANOVA-F genes.
        With several islands, each island draws its biased share from a different slice of
        that list, so the islands start in different regions (CEMBA's decomposition idea)."""
        P, G = self.prob, self.eng.G
        M, bias = self.n * self.islands, P.cfg['problem']['init_filter_bias']
        top = P.filter_order[: min(P.cfg['problem']['init_filter_top'], G)]
        w = torch.full((M, G), (1 - bias) / G, device=self.dev)
        for k in range(self.islands):
            mine = top[k::self.islands]
            w[k * self.n:(k + 1) * self.n, mine] += bias / len(mine)
        pick = torch.multinomial(w, P.kmax, replacement=False, generator=self.g)
        size = op.randint(self.g, P.kmax - P.kmin + 1, (M, 1)) + P.kmin
        use = torch.arange(P.kmax, device=self.dev)[None, :] < size
        return torch.zeros(M, G, dtype=torch.bool, device=self.dev).scatter_(1, pick, use)

    def panels(self, mask):
        return op.panel_index(mask, self.prob.kmax)

    def seed_trees(self, panel, psize, P, n_cart, root_rank=None, style=None):
        """A starting lower population [U, P, I] for each panel: n_cart greedy trees, and the
        rest are mutated copies of those. The first four greedy trees use the four greedy
        rules (bilevel.GREEDY_STYLES); any further ones are randomised versions of them."""
        U, I = panel.shape[0], self.eng.I
        pan, ps = panel.repeat_interleave(n_cart, 0), psize.repeat_interleave(n_cart)
        q = torch.full((U, n_cart), self.low['cart_q'], device=self.dev)
        q[:, :4] = 1.0
        if style is None:
            style = (torch.arange(n_cart, device=self.dev) % 4).repeat(U)
        if root_rank is not None:
            q[:] = 1.0
        rr = None if root_rank is None else root_rank.reshape(-1)
        f, t = self.prob.cart(pan, ps, q.reshape(-1), rr, self.g, style.reshape(-1))
        f, t = f.view(U, n_cart, I), t.view(U, n_cart, I)
        if P <= n_cart:
            return f[:, :P], t[:, :P]
        src = torch.arange(P, device=self.dev) % n_cart
        f, t = f[:, src].clone(), t[:, src].clone()
        mf, mt = op.tree_mutate(f[:, n_cart:].reshape(-1, I), t[:, n_cart:].reshape(-1, I),
                                panel.repeat_interleave(P - n_cart, 0), psize.repeat_interleave(P - n_cart),
                                self.eng.B, self.g, pm=self.low['seed_pm'])
        f[:, n_cart:], t[:, n_cart:] = mf.view(U, -1, I), mt.view(U, -1, I)
        return f, t

    def regrow(self, feat, thr, panel, psize, w=None):
        """The strong lower-level move, for trees [M, I]: pick one node, then greedily regrow
        the whole subtree below it while the rest of the tree stays as it is. Half of the time
        the picked node first gets a random new split (so the greedy rule is forced to work
        from a choice it would never make itself). Costs one greedy tree per tree.
        w [M, I]: how likely each node is to be picked; default gives every DEPTH the same chance."""
        M, I = feat.shape
        if w is None:
            w = (0.5 ** self.eng.node_depth[:I].float()).expand(M, I)
        node = torch.multinomial(w, 1, generator=self.g)
        hit = torch.zeros(M, I, dtype=torch.bool, device=self.dev).scatter_(1, node, True)
        mf, mt = op.tree_mutate(feat, thr, panel, psize, self.eng.B, self.g, hit=hit)
        rnd = op.rand(self.g, M, 1) < 0.5
        f0, t0 = torch.where(rnd, mf, feat), torch.where(rnd, mt, thr)
        frozen = ~self.eng.sub[node[:, 0]] | (hit & rnd)
        return self.prob.cart(panel, psize, style=op.randint(self.g, 4, (M,)), init=(f0, t0), frozen=frozen)

    def lower_ga(self, feat, thr, panel, psize, gens, trace=None):
        """A plain GA on trees, run for every row of feat [R, P, I] at the same time.
        Returns the final populations and their lower objective values [R, P]."""
        R, P, I = feat.shape
        pan, ps = panel.repeat_interleave(P, 0), psize.repeat_interleave(P)
        fit = self.prob.lower(feat.reshape(-1, I), thr.reshape(-1, I)).view(R, P)
        ex = lambda i: i[..., None].expand(-1, -1, I)
        for _ in range(gens):
            ia, ib = op.tournament(fit, P, self.g), op.tournament(fit, P, self.g)
            cf, ct = op.tree_crossover(feat.gather(1, ex(ia)).reshape(-1, I), thr.gather(1, ex(ia)).reshape(-1, I),
                                       feat.gather(1, ex(ib)).reshape(-1, I), thr.gather(1, ex(ib)).reshape(-1, I),
                                       self.eng.sub, self.g)
            cf, ct = op.tree_mutate(cf, ct, pan, ps, self.eng.B, self.g, pm=self.low['pm_node'])
            n_re = int(round(self.low['regrow_frac'] * P))          # a few children come from "regrow" instead
            if n_re:
                sel = (torch.arange(R, device=self.dev)[:, None] * P + torch.arange(n_re, device=self.dev)).reshape(-1)
                src_f, src_t = feat.gather(1, ex(ia)).reshape(-1, I)[sel], thr.gather(1, ex(ia)).reshape(-1, I)[sel]
                cf[sel], ct[sel] = self.regrow(src_f, src_t, pan[sel], ps[sel])
            cfit = self.prob.lower(cf, ct).view(R, P)
            feat, thr, fit = self._keep_best(torch.cat([feat, cf.view(R, P, I)], 1),
                                             torch.cat([thr, ct.view(R, P, I)], 1),
                                             torch.cat([fit, cfit], 1), P)
            if trace is not None:
                trace.append({'best': fit.min(1).values.mean().item(),
                              'div': op.tree_diversity(feat, thr).mean().item()})
        return feat, thr, fit

    @staticmethod
    def _keep_best(feat, thr, fit, P):
        top = fit.topk(P, dim=1, largest=False).indices
        ex = top[..., None].expand(-1, -1, feat.shape[-1])
        return feat.gather(1, ex), thr.gather(1, ex), fit.gather(1, top)

    @staticmethod
    def _best_of(feat, thr, fit):
        b = fit.argmin(1)
        ar = torch.arange(feat.shape[0], device=feat.device)
        return feat[ar, b], thr[ar, b]

    # ---------------------------------------------------------------- main loop
    def _take(self, pop, idx):
        return {k: v[idx] for k, v in pop.items()}

    def step(self):
        K, n, P = self.islands, self.n, self.prob
        pop = self.pop
        F = pop['F'].view(K, n)
        base = (torch.arange(K, device=self.dev) * n)[:, None]
        ia = (op.tournament(F, n, self.g) + base).reshape(-1)
        ib = (op.tournament(F, n, self.g) + base).reshape(-1)
        child = op.panel_crossover(pop['mask'][ia], pop['mask'][ib], self.cfg['upper']['crossover_rate'], self.g)
        add_w, rm = self.mutation_weights(child)
        child = op.panel_mutate(child, self.cfg['upper']['remove_rate'], self.cfg['upper']['add_max'],
                                self.g, add_w, rm)
        child = op.repair_mask(child, P.kmin, P.kmax, self.g)
        kids = self.evaluate(child, warm=self._take(pop, ia))
        kids['mask'] = child
        self.last_div_low = float(kids['div_low'].mean())
        # elitist replacement inside each island: best n of parents + children
        both = {k: torch.cat([pop[k].view(K, n, *pop[k].shape[1:]), kids[k].view(K, n, *kids[k].shape[1:])], 1)
                for k in pop}
        top = both['F'].topk(n, dim=1, largest=False).indices
        flat = (top + (torch.arange(K, device=self.dev) * 2 * n)[:, None]).reshape(-1)
        self.pop = {k: v.reshape(K * 2 * n, *v.shape[2:])[flat] for k, v in both.items()}
        self.gen += 1
        self.after_generation()

    def log(self, t0):
        pop = self.pop
        b = int(pop['F'].argmin())
        test = self.eng.evaluate(pop['feat'][b:b + 1], pop['thr'][b:b + 1], splits=('test',))
        self.hist.append({
            'gen': self.gen, 'fe': self.prob.fe, 'seconds': self.elapsed + time.time() - t0,
            'best_F': float(pop['F'][b]), 'best_err_val': float(pop['err_val'][b]),
            'best_err_train': float(pop['err_train'][b]), 'best_size': int(pop['mask'][b].sum()),
            'best_err_test': float(test['err_test']),               # monitoring only, never used to decide
            'mean_F': float(pop['F'].mean()), 'div_upper': op.jaccard_diversity(pop['mask']),
            'div_lower': getattr(self, 'last_div_low', 0.0),
        })

    def save(self, t0):
        if not self.ckpt:
            return
        state = {'pop': self.pop, 'gen': self.gen, 'hist': self.hist, 'fe': self.prob.fe,
                 'elapsed': self.elapsed + time.time() - t0, 'g': self.g.get_state(),
                 'extra': self.extra_state()}
        tmp = Path(str(self.ckpt) + '.tmp')
        torch.save(state, tmp)
        tmp.replace(self.ckpt)

    def load(self):
        s = torch.load(self.ckpt, map_location=self.dev, weights_only=False)
        self.pop, self.gen, self.hist = s['pop'], s['gen'], s['hist']
        self.prob.fe, self.elapsed = s['fe'], s['elapsed']
        self.g.set_state(s['g'])
        self.load_extra_state(s['extra'])

    def run(self, resume=False, save_every=60.0, stop_after_gen=None):
        t0 = last = time.time()
        if resume and self.ckpt and Path(self.ckpt).exists():
            self.load()
        else:
            self.prob.fe = 0.0
            mask = self.initial_masks()
            self.pop = self.evaluate(mask, warm=None)
            self.pop['mask'] = mask
            self.last_div_low = float(self.pop['div_low'].mean())
            self.after_generation()
            self.log(t0)
        while self.prob.fe < self.budget:
            if self.max_seconds and self.elapsed + time.time() - t0 > self.max_seconds:
                break
            if stop_after_gen is not None and self.gen >= stop_after_gen:
                self.save(t0)
                return None
            self.step()
            self.log(t0)
            if time.time() - last > save_every:
                self.save(t0)
                last = time.time()
        self.elapsed += time.time() - t0
        return self.result()

    def result(self):
        pop = self.pop
        b = int(pop['F'].argmin())
        rep = self.prob.report(pop['mask'][b], pop['feat'][b], pop['thr'][b])
        return {'method': self.name, 'seed': self.seed, 'fe': self.prob.fe, 'seconds': self.elapsed,
                'generations': self.gen, 'history': self.hist, 'report': rep,
                'mask': pop['mask'][b].cpu().numpy(), 'feat': pop['feat'][b].cpu().numpy(),
                'thr': pop['thr'][b].cpu().numpy(),
                'final_masks': pop['mask'].cpu().numpy(), 'final_F': pop['F'].cpu().numpy(),
                'final_err_val': pop['err_val'].cpu().numpy()}
