# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Bi-level metaheuristics for gene panels and decision trees on single-cell RNA
#
# **CODBA, CEMBA and a node-error-guided CEMBA, on human pancreas cells from nine sequencing technologies**
#
# This tutorial asks one practical question: *which handful of genes, read by one small decision tree, can
# name the cell type of a pancreas cell measured with a sequencing technology the tree has never seen?*
# Answering it needs two decisions at once, which genes go in the panel and how the tree uses them, and that
# makes it a **bi-level optimisation problem**. We use it to teach:
#
# 1. the data, and why moving between sequencing technologies is hard;
# 2. decision trees and **every way to measure the error at a single node**;
# 3. metaheuristics: genetic algorithms, exploration and exploitation;
# 4. bi-level optimisation, and why the obvious nested solution is expensive;
# 5. **CODBA**, the co-evolutionary decomposition-based algorithm;
# 6. **CEMBA**, the co-evolutionary migration-based algorithm;
# 7. **NE-CEMBA**, a new variant in which node errors feed back into both levels of the search;
# 8. the full study: 8 methods x 10 seeds at equal budget, with statistics;
# 9. limitations and how to turn this into a paper.
#
# Sections 1-7 run live (a few minutes on one GPU). Section 8 reads the results of the full study, which
# `run_study.py` produces in about 6 hours on two GPUs.
#
# **How to run.** `python run_study.py --hours 6` first (or `--fast` for a small version), then open this
# notebook. Set the environment variable `TUTORIAL_FAST=1` to use the small configuration everywhere.

# %%
import copy
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from IPython.display import Image, Markdown, display
from sklearn.metrics import balanced_accuracy_score

from src.config import load_config, set_seed
from src.data import load_data, summarize
from src.bilevel import Problem, GREEDY_STYLES
from src.node_errors import CompactTree, ccp_path, reduced_error_prune, pruned_risk, n_leaves
from src.solvers import METHODS
from src.solvers import ne_cemba as ne
from src import plots
from src.plots import METHOD_STYLE, ROLE_COLOR, SEQ, DIV, INK2, MUTED

import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=UserWarning)
pd.set_option('display.precision', 3)
pd.set_option('display.width', 160)

FAST = os.environ.get('TUTORIAL_FAST', '0') == '1'
cfg = load_config(fast=FAST)
DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'
RESULTS = Path(cfg['root']) / cfg['out_dir']                # where run_study.py wrote the full study
TUT = Path(cfg['root']) / ('outputs_tutorial_fast' if FAST else 'outputs_tutorial')
(TUT / 'figures').mkdir(parents=True, exist_ok=True)
DEMO_FE = 2e4 if FAST else 4e5                              # budget of the live demo runs, in tree evaluations


def show(fig):
    """Show a figure inline (the plotting module uses a non-interactive backend) and free it."""
    display(fig)
    plt.close(fig)


set_seed(cfg['seed'])
data = load_data(cfg)
prob = Problem(cfg, data, DEV)
eng = prob.eng
print(f"device {DEV}; {'FAST' if FAST else 'FULL'} configuration")
print(f'{data.X.shape[0]:,} cells x {data.X.shape[1]:,} candidate genes, {len(data.classes)} cell types')
print(f'tree depth {eng.D}: {eng.I} internal nodes, {eng.L} leaves')

# %% [markdown]
# ## 1. The data, and why other technologies are hard
#
# The **human pancreas benchmark** (from the scIB integration benchmark, Luecken et al. 2022) joins
# pancreas cells measured with nine protocols: four inDrop batches, CEL-seq, CEL-seq2, Fluidigm C1,
# Smart-seq2 and SMARTer. The same cell type looks different under each protocol: they capture different
# amounts of RNA, some read whole transcripts and some only one end, and droplet methods pick up "ambient"
# RNA spilled from burst cells.
#
# We split **by technology**, never by cell:
#
# | role | technologies | used for |
# |---|---|---|
# | train | inDrop1-3, CEL-seq2, Fluidigm C1 | the lower level fits trees here |
# | validation | inDrop4, Smart-seq2 | the upper level scores gene panels here |
# | test | CEL-seq, SMARTer | touched once, at the very end |
#
# Candidate genes (2,000 highly variable genes) and the expression bins are computed from training
# technologies only, so no information leaks from validation or test. Each gene is cut into 16 levels:
# level 0 = not detected, levels 1-15 = equal-count slices of the detected values in training cells. A tree
# split then reads "gene > level b".

# %%
by_tech, by_class = summarize(data)
display(by_tech)
display(by_class)
print('Cell types dropped (too few training cells):', data.meta.get('dropped_classes'))
print('Val/test errors only score cell types with at least', cfg['problem']['min_eval_cells'],
      'cells in that split:', {s: [str(data.classes[c]) for c in np.flatnonzero(~eng.scored[s].cpu().numpy())]
                               for s in ('val', 'test')})

# %% [markdown]
# **The technology problem in one picture.** For a few textbook marker genes, the left panel shows how often
# the gene is detected in *its own* cell type, and the right panel how often it is detected in *other* cell
# types, per technology. A marker is only useful if the left is high and the right is low, everywhere.

# %%
mk = {'INS': 'beta', 'GCG': 'alpha', 'SST': 'delta', 'PPY': 'gamma', 'PRSS1': 'acinar', 'KRT19': 'ductal'}
mk = {g: t for g, t in mk.items() if g in set(data.genes) and t in data.classes}
techs = by_tech.sort_values(['split', 'tech'], key=lambda c: c.map({'train': 0, 'val': 1, 'test': 2})
                            if c.name == 'split' else c)['tech'].tolist()
own, other = np.zeros((len(mk), len(techs))), np.zeros((len(mk), len(techs)))
for i, (g, t) in enumerate(mk.items()):
    gi, ci = list(data.genes).index(g), data.classes.index(t)
    for j, tc in enumerate(techs):
        m = data.tech == tc
        det = data.X[m, gi] > 0
        own[i, j] = det[data.y[m] == ci].mean() if (data.y[m] == ci).any() else np.nan
        other[i, j] = det[data.y[m] != ci].mean()
fig, axes = plt.subplots(1, 2, figsize=(13, 3.2), sharey=True)
for ax, M, title in ((axes[0], own, 'Detected in its own cell type'),
                     (axes[1], other, 'Detected in OTHER cell types (ambient RNA, doublets)')):
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                        color='white' if M[i, j] > 0.55 else 'black')
    role = dict(zip(by_tech['tech'], by_tech['split']))
    ax.set_xticks(range(len(techs)))
    ax.set_xticklabels([f'{t}\n({role[t]})' for t in techs], fontsize=7.5)
    ax.set_title(title)
    ax.grid(False)
axes[0].set_yticks(range(len(mk)))
axes[0].set_yticklabels([f'{g} ({t})' for g, t in mk.items()])
fig.suptitle('Share of cells in which each marker gene is detected', x=0.01, ha='left', fontweight='bold')
show(fig)

# %% [markdown]
# Droplet protocols (inDrop) detect insulin in a large share of *non*-beta cells, because insulin RNA from
# burst beta cells floats in every droplet. A tree trained on such data learns thresholds that do not mean
# the same thing elsewhere. This is why we need an objective measured on other technologies.
#
# **A first tree.** Greedy CART (the standard decision-tree algorithm) with all 2,000 genes, class-balanced
# entropy splits, depth as configured. Balanced error = 1 - mean recall over cell types, so rare types count
# as much as common ones.

# %%
all_genes = torch.arange(eng.G, device=eng.device)[None, :]
f0, t0 = prob.cart(all_genes, torch.tensor([eng.G], device=eng.device), style=torch.tensor([0], device=eng.device))
rows = []
for s in ('train', 'val', 'test'):
    idx = data.idx(s)
    pred = eng.predict(f0[0], t0[0], s).cpu().numpy()
    for tc in sorted(np.unique(data.tech[idx])):
        m = data.tech[idx] == tc
        rows.append({'role': s, 'technology': tc, 'cells': int(m.sum()),
                     'balanced error': 1 - balanced_accuracy_score(data.y[idx][m], pred[m])})
display(pd.DataFrame(rows))
rep0 = prob.report(torch.ones(eng.G, dtype=torch.bool, device=eng.device), f0[0], t0[0])
print({k: round(v, 3) for k, v in rep0.items() if k.startswith('err')})

# %% [markdown]
# The tree is good on the technologies it was grown on and clearly worse on the others: this difference is
# the **transfer gap**. Everything below is about making it smaller with a small, readable gene panel.
#
# ## 2. Decision trees and the error at each node
#
# A tree routes each cell from the root down: at an internal node t it asks "is gene g above level b?" and
# goes left or right. Every node, not only the leaves, holds a group of cells and a majority label, so we can
# ask how wrong each node is. For node t with class shares $\pi_k(t)$ (class-balanced: each cell type has the
# same total weight):
#
# | measure | formula | what it tells you |
# |---|---|---|
# | share $p(t)$ | weight of cells reaching t | how much of the problem passes through t |
# | misclassification $r(t)$ | $1 - \max_k \pi_k(t)$ | error if t were a leaf |
# | Gini $G(t)$ | $1 - \sum_k \pi_k(t)^2$ | chance two random cells of t disagree; CART's split rule |
# | entropy $H(t)$ | $-\sum_k \pi_k \log_2 \pi_k$ | bits needed to name a cell's type; C4.5 / ID3 rule |
# | node risk $R(t)$ | $r(t)\,p(t)$ | t's contribution to the total error if t were a leaf |
# | subtree risk $R(T_t)$ | $\sum$ of $R$ over leaves below t | error still made below t |
# | link strength $g(t)$ | $\dfrac{R(t) - R(T_t)}{\lvert\text{leaves}(T_t)\rvert - 1}$ | error saved per extra leaf; the smallest $g$ is pruned first (Breiman 1984) |
# | pessimistic error | upper confidence bound on $r(t)$ given $n(t)$ cells | C4.5's correction for small nodes (Quinlan 1993) |
# | split gain | $R(t) - R(t_L) - R(t_R)$ | error the split at t removes |
# | **transfer gap** | $r_{\text{unseen}}(t) - r(t)$ | how much worse t's label is on cells from other technologies |
# | **unseen gain** | split gain measured on unseen cells | negative = the split only works inside the training technologies |
#
# The last two use the *training* label of the node and cells from technologies the tree has never seen.
# They are what NE-CEMBA (section 7) feeds back into the search.
#
# We grow a small depth-3 tree on the 30 genes with the highest ANOVA F score and print every measure.

# %%
cfg3 = load_config(fast=FAST, overrides={'problem': {'depth': 3}})
prob3 = Problem(cfg3, data, DEV)
top30 = prob3.filter_order[:30][None, :]
f3, t3 = prob3.cart(top30, torch.tensor([30], device=DEV), style=torch.tensor([0], device=DEV))
st3 = prob3.tree_stats(f3[0], t3[0], splits=('val',))
ct3 = CompactTree(f3[0].cpu().numpy(), t3[0].cpu().numpy(), st3['train']['p'], 3)
I3, tr, va = prob3.eng.I, st3['train'], st3['val']
rows = []
for i, h in enumerate(ct3.heap):
    leaf = ct3.left[i] < 0
    rows.append({
        'node': i, 'depth': ct3.depth[i],
        'split / label': data.classes[st3['lab'][h]] if leaf else f'{data.genes[ct3.gene[i]]} > {ct3.thr[i]}',
        'p(t)': tr['p'][h], 'r(t)': tr['r'][h], 'Gini': tr['gini'][h], 'entropy': abs(tr['entropy'][h]),
        'R(t)': tr['R'][h], 'R(T_t)': tr['R_sub'][h], 'g(t)': np.nan if leaf else tr['g'][h],
        'pessimistic': tr['pess'][h], 'gain': np.nan if leaf else tr['gain'][h],
        'r unseen': va['r_val'][h], 'gap': va['gap'][h], 'unseen gain': np.nan if leaf else va['gain_val'][h]})
display(pd.DataFrame(rows).set_index('node'))
p = plots.fig_tree(prob3, data, {'feat': f3[0].cpu().numpy(), 'thr': t3[0].cpu().numpy(),
                                 'method': 'greedy CART, depth 3', 'seed': 0}, TUT, name='tiny_tree', split='val')
display(Image(str(p)))

# %% [markdown]
# Read the table from the root down: $R(t) - R(T_t)$ is what the whole subtree under t buys, and $g(t)$
# divides that by the leaves it costs. Nodes with a large positive **gap** are where the tree learnt
# something that does not carry over to other technologies.
#
# ### Pruning: the classical use of node errors
#
# Pruning collapses internal nodes into leaves. Two textbook rules, both computed exactly from node errors:
#
# * **Cost-complexity pruning** (CART): repeatedly collapse the node with the smallest $g(t)$, giving a
#   sequence of ever smaller trees; pick one with held-out data.
# * **Reduced-error pruning** (Quinlan 1987): bottom-up, collapse a node whenever that does not raise the
#   error on held-out cells. This is exact: no other pruning of the tree has lower held-out error.
#
# Pruning is solved exactly by one bottom-up pass. That is why, in this study, the lower level searches over
# *whole trees* (which genes and thresholds at every node), not over prunings: a metaheuristic is only worth
# its cost when no exact method exists.

# %%
st = prob.tree_stats(f0[0], t0[0], splits=('val', 'test'))
ct = CompactTree(f0[0].cpu().numpy(), t0[0].cpu().numpy(), st['train']['p'], eng.D)
R_tr, R_va, R_te = st['train']['R'][ct.heap], st['val']['R_val'][ct.heap], st['test']['R_val'][ct.heap]
alphas, masks = ccp_path(ct.left, ct.right, R_tr)
path = pd.DataFrame([{'alpha': a, 'leaves': n_leaves(ct.left, ct.right, m),
                      'train': pruned_risk(ct.left, ct.right, R_tr, m),
                      'val': pruned_risk(ct.left, ct.right, R_va, m),
                      'test': pruned_risk(ct.left, ct.right, R_te, m)} for a, m in zip(alphas, masks)])
rep_mask, _ = reduced_error_prune(ct.left, ct.right, R_va)
best_ccp = path.loc[path['val'].idxmin()]
summary = pd.DataFrame([
    {'tree': 'full greedy tree', **path.iloc[0][['leaves', 'train', 'val', 'test']].to_dict()},
    {'tree': 'cost-complexity, alpha chosen on val', **best_ccp[['leaves', 'train', 'val', 'test']].to_dict()},
    {'tree': 'reduced-error pruning on val', 'leaves': n_leaves(ct.left, ct.right, rep_mask),
     **{k: pruned_risk(ct.left, ct.right, R, rep_mask) for k, R in (('train', R_tr), ('val', R_va), ('test', R_te))}},
]).set_index('tree')
display(summary)

fig, ax = plt.subplots(figsize=(7.5, 4))
for s in ('train', 'val', 'test'):
    ax.step(path['leaves'], path[s], where='post', color=ROLE_COLOR[s], label=f'{s} technologies')
ax.axvline(best_ccp['leaves'], color=MUTED, ls=':', lw=1.2)
ax.set_xlabel('leaves left after cost-complexity pruning')
ax.set_ylabel('balanced error')
ax.set_title('Pruning trades training fit for size; unseen error barely moves')
ax.legend()
show(fig)

# %% [markdown]
# Pruning removes leaves but cannot change *which genes* the tree splits on. If the panel holds genes whose
# meaning shifts between technologies, no pruning fixes that. The gene panel has to be chosen with the
# unseen-technology error in view: that is the upper level of our problem.
#
# ## 3. Metaheuristics in one page
#
# A **metaheuristic** is a general recipe for searching a huge space when no exact method is practical. A
# **genetic algorithm (GA)** keeps a population of candidate solutions and repeats:
#
# 1. **selection**: pick parents, better ones more often (we use binary tournaments);
# 2. **crossover**: mix two parents (for panels: each gene taken from one parent or the other);
# 3. **mutation**: small random changes (drop a few genes, add one or two);
# 4. **replacement**: keep the best of parents and children (elitism).
#
# The balance between **exploration** (trying new regions) and **exploitation** (refining the best found) is
# the central design question. We track it by **diversity**: the mean Jaccard distance between gene panels
# in the population. High = still exploring, low = converged.
#
# Every method in this tutorial pays in the same currency: **tree evaluations (FE)**. Routing one tree over
# the training cells costs 1 FE; scoring it on validation cells costs a little more; growing one greedy tree
# costs about 40 FE (measured). All methods get the same FE budget, so differences come from how they spend
# it, not from more compute.
#
# Our simplest method, **GA-single**, is a GA over gene panels where the tree for a panel is just the best of
# four greedy CART trees (no search at the lower level).

# %%
set_seed(0)
ga = METHODS['GA-single'](prob, cfg, 0, DEMO_FE)
res_ga = ga.run()
h = pd.DataFrame(res_ga['history'])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(h['fe'], h['best_F'], color=METHOD_STYLE['GA-single'][0], label='best panel: F (validation)')
axes[0].plot(h['fe'], h['mean_F'], color=METHOD_STYLE['GA-single'][0], ls='--', label='population mean F')
axes[0].plot(h['fe'], h['best_err_test'], color=ROLE_COLOR['test'], label='best panel: test error (monitor only)')
axes[0].set_xlabel('tree evaluations used')
axes[0].set_ylabel('error')
axes[0].legend(fontsize=8.5)
axes[0].set_title('GA-single: the search improves the validation objective')
axes[1].plot(h['fe'], h['div_upper'], color=METHOD_STYLE['GA-single'][0])
axes[1].set_xlabel('tree evaluations used')
axes[1].set_ylabel('mean Jaccard distance between panels')
axes[1].set_title('Diversity falls as the population converges')
show(fig)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in res_ga['report'].items() if k != 'confusion'})

# %% [markdown]
# ## 4. Bi-level optimisation
#
# Our problem has a **leader** and a **follower** (Stackelberg game):
#
# $$\min_{x_u}\; F(x_u, x_l^*) = \text{err}_{\text{val}}\big(\text{tree } x_l^*\big) + \lambda\frac{|x_u|}{k_{\max}}
# \quad\text{s.t.}\quad x_l^* \in \arg\min_{x_l \in \mathcal{T}(x_u)} f(x_l) = \text{err}_{\text{train}}(x_l) + \beta\frac{\text{splits used}}{\text{splits}}$$
#
# * **upper level** $x_u$: the gene panel (4 to 48 genes out of 2,000), scored on **validation**
#   technologies, with a small penalty per gene;
# * **lower level** $x_l$: the tree, i.e. a gene from the panel and a threshold at every internal node,
#   scored on **training** technologies, with a small penalty per split.
#
# The two levels look at different cells on purpose. The follower fits the data it has; only the leader can
# see whether that fit transfers. A panel is only as good as the tree its follower builds with it, so
# **every upper-level evaluation requires solving a lower-level problem**. Choosing all splits of a tree
# jointly is NP-hard (Hyafil and Rivest 1976); greedy CART is only a heuristic.
#
# The obvious method, **Nested**, runs a full GA on trees for every candidate panel. The table measures what
# one upper-level evaluation costs under each method.

# %%
probe_mask = METHODS['GA-single'](prob, cfg, 1, 0).initial_masks()[:8]
rows, outs = [], {}
for m in METHODS:
    set_seed(1)
    s = METHODS[m](prob, cfg, 1, float('inf'))
    prob.fe = 0.0
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    t = time.time()
    out = s.evaluate(probe_mask)
    if DEV.startswith('cuda'):
        torch.cuda.synchronize()
    rows.append({'method': m, 'FE per panel': prob.fe / len(probe_mask), 'ms per panel': 1e3 * (time.time() - t) / 8,
                 'lower objective of the tree': float(prob.lower(out['feat'], out['thr']).mean()),
                 'validation error': float(out['err_val'].mean())})
    outs[m] = out
s = METHODS['CEMBA'](prob, cfg, 1, float('inf'))
prob.fe = 0.0
out = s.evaluate(probe_mask, warm={k: v for k, v in outs['CEMBA'].items()})
rows.append({'method': 'CEMBA, child panel (inherits parent trees)', 'FE per panel': prob.fe / 8, 'ms per panel': np.nan,
             'lower objective of the tree': float(prob.lower(out['feat'], out['thr']).mean()),
             'validation error': float(out['err_val'].mean())})
display(pd.DataFrame(rows).set_index('method'))

# %% [markdown]
# The lower-level search lowers the training objective a little but costs tens to hundreds of greedy trees
# per panel. At a fixed budget, a method that spends more per panel sees fewer panels. **This trade-off
# between lower-level accuracy and upper-level exploration is what CODBA and CEMBA are designed around.**
#
# Below: what the Nested lower GA does for one batch of panels, generation by generation.

# %%
nest = METHODS['Nested'](prob, cfg, 2, float('inf'))
trace = []
nest.evaluate(probe_mask, trace=trace)
tr = pd.DataFrame(trace)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot(tr.index + 1, tr['best'], color=METHOD_STYLE['Nested'][0])
axes[0].set_xlabel('lower-level generation')
axes[0].set_ylabel('best lower objective (mean over panels)')
axes[0].set_title('Nested: the lower GA improves on greedy CART, slowly')
axes[1].plot(tr.index + 1, tr['div'], color=METHOD_STYLE['Nested'][0])
axes[1].set_xlabel('lower-level generation')
axes[1].set_ylabel('share of nodes that differ')
axes[1].set_title('Tree diversity inside each lower population')
show(fig)

# %% [markdown]
# ## 5. CODBA: decomposition and co-evolution
#
# **CODBA** (Chaabani, Bechikh and Ben Said) attacks the cost of the lower level by **decomposition**:
#
# 1. split the lower population of each panel into $M$ sub-populations that start in different regions of
#    the search space (here: sub-population $m$ forces the root of its seed tree to use the $m$-th best gene,
#    and uses a different greedy rule);
# 2. evolve them **independently** (a small GA each, all in one GPU batch);
# 3. keep an **archive** with the best tree of each sub-population;
# 4. **co-evolution**: cross every tree with a random archive member, so good subtrees found in one region
#    spread to the others.
#
# The upper level is the same GA over panels as GA-single. Below: one batch of panels, with the switch from
# independent evolution to co-evolution marked.

# %%
cod = METHODS['CODBA'](prob, cfg, 3, float('inf'))
trace = []
cod.evaluate(probe_mask, trace=trace)
tr = pd.DataFrame(trace)
tr['phase'] = tr.get('phase', pd.Series(index=tr.index, dtype=object)).fillna('independent')
switch = int((tr['phase'] == 'independent').sum())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, col, lab in ((axes[0], 'best', 'best lower objective'), (axes[1], 'div', 'share of nodes that differ')):
    ax.plot(tr.index + 1, tr[col], color=METHOD_STYLE['CODBA'][0], marker='o', ms=3)
    ax.axvline(switch + 0.5, color=MUTED, ls=':')
    ax.text(switch + 0.7, ax.get_ylim()[1], 'co-evolution with archive', va='top', fontsize=8, color=INK2)
    ax.set_xlabel('lower-level generation')
    ax.set_ylabel(lab)
axes[0].set_title('CODBA lower level, mean over panels')
axes[1].set_title('Diversity drops when sub-populations mix')
show(fig)

# %% [markdown]
# ## 6. CEMBA: persistent lower populations, local search and migration
#
# **CEMBA** (Said, Bechikh, Louati, Aldaej and Ben Said) avoids restarting the lower level from scratch:
#
# * **islands**: the upper population is split into several sub-populations that start from different parts
#   of the gene ranking;
# * **persistent lower populations**: each panel keeps a small population of trees, and a child panel
#   *inherits its parent's trees* (repaired to its own genes) plus one fresh greedy tree. Work done for the
#   parent is not thrown away;
# * **local search** at the lower level: change one node of a tree, keep the change if the lower objective
#   improves (the original uses the indicator-based IBMOLS; our levels have one objective each, so it becomes
#   first-improvement hill climbing);
# * **migration**: every few generations the best panels of each island replace the worst of the next.
#
# The table in section 4 showed the effect of inheritance: a child panel costs far fewer FE than a fresh
# one, and starts from better trees. Below, the local search on one batch of panels. The question for the
# next section is visible here already: most proposed changes are rejected.

# %%
cfg_ls = copy.deepcopy(cfg)
cfg_ls['cemba']['ls_rounds'] = 40
ls_rows, ls_traces = [], {}
for m in ('CEMBA', 'CEMBA-reach', 'NE-CEMBA-noFB'):
    s = METHODS[m](prob, cfg_ls, 4, float('inf'))          # same seed -> same starting trees for all three
    prob.fe = 0.0
    trace = []
    s.evaluate(probe_mask, trace=trace)
    ls_traces[m] = pd.DataFrame(trace)
    ls_rows.append({'node choice': {'CEMBA': 'uniform', 'CEMBA-reach': 'reached nodes only',
                                    'NE-CEMBA-noFB': 'node risk + transfer gap (NE link 1)'}[m],
                    'FE used': prob.fe, 'final lower objective': ls_traces[m]['best'].iloc[-1],
                    'mean acceptance rate': ls_traces[m]['accepted'].mean()})
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for m, tr in ls_traces.items():
    c, ls, _ = METHOD_STYLE[m]
    axes[0].plot(tr.index + 1, tr['best'], color=c, ls=ls, label=m)
    axes[1].plot(tr.index + 1, tr['accepted'], color=c, ls=ls, label=m)
axes[0].set_ylabel('best lower objective')
axes[1].set_ylabel('share of moves accepted')
for ax in axes:
    ax.set_xlabel('local-search round')
axes[0].legend(fontsize=8.5)
axes[0].set_title('Local search with three ways to pick the node')
axes[1].set_title('Most random moves are wasted')
show(fig)
display(pd.DataFrame(ls_rows).set_index('node choice'))

# %% [markdown]
# ## 7. NE-CEMBA: letting node errors steer both levels
#
# Plain CODBA and CEMBA treat a tree as a black box: they only look at its total error. But we can measure
# the error **at every node**, on training and on unseen technologies, for almost nothing (one extra pass of
# the cells through the tree). **NE-CEMBA** (node-error-guided CEMBA, the method proposed here) adds two
# feedback links.
#
# **Link 1, node-risk-directed local search (lower level).** Instead of changing a uniformly random node,
# pick node t with probability proportional to
#
# $$w(t) = R(T_t) + \gamma \max\big(0,\; R_{\text{val}}(T_t) - R(T_t)\big)$$
#
# the training error still made under t, plus how much worse that subtree does on validation technologies.
# Nodes no cell reaches get no weight. Moves are still accepted only if the *lower* objective improves, so
# the follower keeps its own goal; the leader only says where to look.
#
# **Link 2, tree-to-panel feedback (upper level).** Each gene earns **credit** when splits that use it
# reduce the error on validation technologies (the *unseen gain* of section 2), averaged over the population
# and smoothed over generations. Panel mutation then drops low-credit genes more often and draws part of its
# additions in proportion to positive credit. A gene that only helps inside the training technologies earns
# nothing.
#
# Two ablations switch one link off each (**NE-CEMBA-noLS**, **NE-CEMBA-noFB**), and **CEMBA-reach** is a
# control for link 1: it skips unreached nodes but ignores risk, which separates "don't waste moves on empty
# nodes" from "go where the error is".
#
# Below: the weights $w(t)$ link 1 puts on the nodes of GA-single's best tree from section 3.

# %%
fb, tb = torch.as_tensor(res_ga['feat'], device=DEV), torch.as_tensor(res_ga['thr'], device=DEV)
w = ne.node_weights(prob, fb[None], tb[None], 'risk', cfg['ne']['gamma_gap'])[0].cpu().numpy()
stb = prob.tree_stats(fb, tb, splits=('val',))
ctb = CompactTree(res_ga['feat'], res_ga['thr'], stb['train']['p'], eng.D)
share = np.full(eng.T, np.nan)
share[:eng.I] = w / w.sum()
fig, ax = plt.subplots(figsize=(max(10, 0.6 * int(ctb.is_leaf.sum())), 5))
plots.draw_tree(ax, ctb, share[ctb.heap], stb['lab'][ctb.heap], data.genes, data.classes, SEQ, 0,
                np.nanmax(share[ctb.heap]), 'Chance that link 1 picks each node for the next local-search move',
                fmt='{:.2f}', na_text='')
show(fig)

# %% [markdown]
# Now a short run of NE-CEMBA next to plain CEMBA with the same seed and budget, to look at the credit link 2
# builds. (One seed proves nothing; section 8 has ten.)

# %%
set_seed(0)
nec = METHODS['NE-CEMBA'](prob, cfg, 0, DEMO_FE)
res_ne = nec.run()
set_seed(0)
res_ce = METHODS['CEMBA'](prob, cfg, 0, DEMO_FE).run()
print('CEMBA    ', {k: round(res_ce['report'][k], 3) for k in ('F', 'err_val', 'err_test', 'panel_size')})
print('NE-CEMBA ', {k: round(res_ne['report'][k], 3) for k in ('F', 'err_val', 'err_test', 'panel_size')})
credit = nec.credit.cpu().numpy()
marker_of = {g: t for t, gs in cfg.get('markers', {}).items() for g in gs}
order = np.argsort(-credit)
pick = np.concatenate([order[:15], order[::-1][:8][::-1]])
pick = pick[credit[pick] != 0]
fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(pick) + 1.5))
vals = credit[pick][::-1]
names = [f"{data.genes[g]}{'  (' + marker_of[data.genes[g]] + ' marker)' if data.genes[g] in marker_of else ''}"
         for g in pick[::-1]]
ax.barh(names, vals, color=[DIV(0.85) if v < 0 else DIV(0.1) for v in vals], height=0.7)
ax.axvline(0, color=MUTED, lw=1)
ax.set_xlabel('credit = smoothed error removed on validation technologies by splits on this gene')
ax.set_title('Link 2: genes the trees say transfer (blue) or do not (orange)')
ax.grid(axis='y', visible=False)
show(fig)

# %% [markdown]
# ## 8. The full study
#
# `run_study.py` runs every method with 10 seeds at **the same budget of tree evaluations**, set by a short
# calibration so the whole study fits in the time given (`--hours`). Two GPUs work through the queue of runs
# in parallel; every run checkpoints and resumes.
#
# | method | upper level | lower level |
# |---|---|---|
# | GA-single | GA over panels | best of 4 greedy trees, no search |
# | GA-single-FB | GA over panels + credit-guided mutation (NE link 2) | best of 4 greedy trees, no search |
# | Nested | GA over panels | fresh GA on trees for every panel |
# | CODBA | GA over panels | decomposed sub-populations, archive, co-evolution |
# | CEMBA | GA on islands + migration | inherited lower populations + local search (uniform node) |
# | CEMBA-reach | same | local search on reached nodes only (control) |
# | NE-CEMBA | same + credit-guided mutation (link 2) | local search guided by node risk and gap (link 1) |
# | NE-CEMBA-noLS | same + link 2 | uniform local search |
# | NE-CEMBA-noFB | no link 2 | link 1 |
#
# Baselines without any search: rank genes by variance, ANOVA F or mutual information, keep the top k, grow
# one greedy tree. Each final panel is also given to a Random Forest, kNN and XGBoost, to see whether it is a
# good panel in general or only for one tree.
#
# **Selection is honest:** each run returns the panel with the best *validation* objective. Test
# technologies are only used to report. Statistics: medians with inter-quartile ranges over seeds, paired
# Wilcoxon signed-rank tests (same seed = same starting panels) with Holm correction, a Friedman test across
# all methods.

# %%
from src import stats
runs = [torch.load(p, weights_only=False) for p in sorted((RESULTS / 'runs').glob('*.pt'))]
tables = RESULTS / 'tables'
print(f'{len(runs)} runs found in {RESULTS}')
if (RESULTS / 'budget.json').exists():
    b = pd.read_json(RESULTS / 'budget.json', typ='series')
    print(f"budget per run: {b['fe']:,.0f} tree evaluations; one greedy tree = {b['cart_fe_cost']} evaluations")
if (tables / 'summary.csv').exists():
    display(pd.read_csv(tables / 'summary.csv', index_col=0))

# %%
for name in ('convergence', 'results', 'diversity', 'error_vs_size'):
    p = RESULTS / 'figures' / f'{name}.png'
    if p.exists():
        display(Image(str(p)))

# %% [markdown]
# ### Statistics
#
# Paired tests compare each method with NE-CEMBA and with CEMBA on the same seeds. `p_holm` is corrected for
# the number of comparisons; with 10 seeds, the smallest possible two-sided Wilcoxon p-value is about 0.002,
# so only consistent differences can be significant.

# %%
for name in ('paired_tests', 'friedman', 'panel_stability'):
    p = tables / f'{name}.csv'
    if p.exists():
        print(name)
        display(pd.read_csv(p))

# %% [markdown]
# ### Baselines, and are the panels good beyond one tree?

# %%
if (tables / 'baselines.csv').exists():
    display(pd.read_csv(tables / 'baselines.csv')[['method', 'panel_size', 'genes_used', 'err_val', 'err_test', 'f1_test']])
if (tables / 'panel_classifiers.csv').exists():
    pc = pd.read_csv(tables / 'panel_classifiers.csv')
    display(pc.groupby('method')[[c for c in pc.columns if c.endswith('_test')] + ['n_genes']].median()
            .sort_values('RF_test'))
for name in ('panel_classifiers',):
    p = RESULTS / 'figures' / f'{name}.png'
    if p.exists():
        display(Image(str(p)))

# %% [markdown]
# ### Inside the winning tree
#
# The best NE-CEMBA tree (chosen by validation objective), drawn three times: node error on training
# technologies, on the unseen test technologies, and the difference. Then the transfer gap by depth for
# several methods, the genes chosen most often across seeds, the confusion matrix, and a UMAP of all cells
# using only the panel's genes.

# %%
for name in ('tree_node_errors', 'tree_node_errors_ga_single', 'gap_by_depth', 'gene_frequency', 'confusion',
             'umap_panel'):
    p = RESULTS / 'figures' / f'{name}.png'
    if p.exists():
        display(Image(str(p)))

# %% [markdown]
# ### What the study shows
#
# Interpretation of the full study (9 methods x 10 seeds, 16.7M tree evaluations per run). The cell below
# re-reads the tables so you can check each claim.
#
# 1. **Searching for the panel is what pays.** Every searched panel (12-18 genes) beats one greedy tree on all
#    2,000 genes (test error 0.12-0.21 vs 0.26) and every filter baseline, even at 48 genes. The searches keep
#    finding textbook markers (PPY, INS, SST, PRSS1).
# 2. **At equal budget, lower-level search did not help.** The methods differ (Friedman p = 0.008), and GA-single,
#    which does no lower-level search, has the best validation objective. After Holm correction the only
#    significant pairwise result is GA-single beating CEMBA-reach (9 of 10 seeds).
# 3. **NE-CEMBA does not beat plain CEMBA** (median F difference 0.002, p = 0.92). Link 1, the node-risk-guided
#    local search, shows no benefit. Link 2, the gene credit, is the more useful one: added to GA-single
#    (GA-single-FB), it gives the lowest median test error (0.121 vs 0.152, better in 8 of 10 seeds), but this
#    is **not significant** (p = 0.19). It is the lead worth testing with more seeds and technology folds.
# 4. The CEMBA family's panels shrink to 12-13 genes early and stay there (convergence figure, right panel).
#    Inherited lower populations make children cheap but tie them to their parents. Nested and CODBA run far
#    fewer upper generations yet transfer well to the test technologies.
# 5. Test error scores only the 6 cell types with at least 10 test cells, while training error covers all 13.
#    That is why test error can be lower than training error.
#
# A negative result for the proposed method is still a result: it shows that node errors are cheap to compute
# and easy to feed back, but that steering the follower with them is not worth the budget it takes from the
# leader.

# %%
if (tables / 'summary.csv').exists():
    sm = pd.read_csv(tables / 'summary.csv', index_col=0)
    lines = [f"- **{m}**: validation {r['err_val']:.3f}, test {r['err_test']:.3f}, "
             f"{r['genes_used']:.0f} genes used, {r['generations']:.0f} generations"
             for m, r in sm.sort_values('F').iterrows()]
    display(Markdown('Methods ranked by median upper objective F:\n\n' + '\n'.join(lines)))
    if (tables / 'paired_tests.csv').exists():
        pt = pd.read_csv(tables / 'paired_tests.csv')
        sig = pt[pt['p_holm'] < 0.05] if 'p_holm' in pt else pt.iloc[:0]
        display(Markdown(f'{len(sig)} of {len(pt)} paired comparisons are significant after Holm correction.'))

# %% [markdown]
# ## 9. Limitations and how to extend this into a paper
#
# **What this study does not show.**
#
# * One tissue, one split of technologies. A claim about generalisation needs **leave-one-technology-out
#   rotation**: every technology takes a turn as the test set (9 folds), and the method ranking should hold
#   in most folds.
# * Ten seeds detect consistent differences only. Small effects need more seeds or more folds.
# * The upper objective uses two validation technologies, so the search can overfit them. The test column is
#   the check; a gap between validation and test error is that overfitting.
# * Trees are complete binary trees of fixed depth, with axis-aligned splits on 16 expression levels.
# * CODBA and CEMBA are adapted from multi-objective, CPU-threaded originals to single-objective GPU batches;
#   the adaptations are listed in `src/solvers/methods.py`.
#
# **Extensions.**
#
# 1. Leave-one-technology-out rotation, and a second tissue (e.g. the scIB lung or immune benchmarks).
# 2. **Multi-objective upper level** (error vs panel size as a Pareto front), which is CEMBA's native setting
#    (IBEA) and removes the penalty weight λ.
# 3. Unbalanced or deeper trees, oblique splits (two genes per node), or small forests at the lower level.
# 4. Use the transfer gap as a *constraint* in the lower level (a bi-level problem where the follower is
#    also asked to transfer), and compare with the current feedback design.
# 5. Compare with gradient-based panel selection (e.g. concrete autoencoders) at the same compute budget.
#
# **References.**
# Breiman, Friedman, Olshen, Stone (1984) *Classification and Regression Trees*.
# Quinlan (1987) Simplifying decision trees; (1993) *C4.5*.
# Hyafil, Rivest (1976) Constructing optimal binary decision trees is NP-complete.
# Chaabani, Bechikh, Ben Said: CODBA, co-evolutionary decomposition-based bi-level optimisation.
# Said, Bechikh, Louati, Aldaej, Ben Said: CEMBA, co-evolutionary migration-based bi-level optimisation.
# Louati (2022), PhD thesis, appendices B-C (pseudocode of both).
# Luecken et al. (2022) Benchmarking atlas-level data integration in single-cell genomics, *Nature Methods*.
