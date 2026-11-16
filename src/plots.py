"""Every figure of the study (matplotlib, static PNG at 150 dpi).

Colour rules: each method keeps one fixed colour everywhere; error magnitudes use one blue
ramp (light = low); the transfer gap uses a two-sided blue/orange scale with a neutral
middle; text is always ink-coloured, never series-coloured.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from .node_errors import CompactTree

INK, INK2, MUTED, GRID, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
METHOD_STYLE = {                       # fixed colour + line style + marker per method
    'GA-single':     ('#2a78d6', '-',  'o'),
    'GA-single-FB':  ('#2a78d6', '--', 'd'),     # same family as GA-single: same hue, dashed
    'Nested':        ('#eb6834', '-',  's'),
    'CODBA':         ('#1baf7a', '-',  '^'),
    'CEMBA':         ('#eda100', '-',  'D'),
    'CEMBA-reach':   ('#e87ba4', '--', 'v'),
    'NE-CEMBA':      ('#008300', '-',  'P'),
    'NE-CEMBA-noLS': ('#6250d6', '--', 'X'),
    'NE-CEMBA-noFB': ('#e34948', '--', 'h'),
}
ROLE_COLOR = {'train': '#2a78d6', 'val': '#eb6834', 'test': '#1baf7a'}
TYPE_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6']
SEQ = LinearSegmentedColormap.from_list('seq', ['#eef4fc', '#b7d3f6', '#6da7ec', '#2a78d6', '#184f95', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div', ['#184f95', '#6da7ec', '#f0efec', '#f0a27f', '#b9441a'])

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'text.color': INK, 'axes.titlecolor': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9.5,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'legend.frameon': False, 'lines.linewidth': 2, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})


def _save(fig, out, name):
    path = Path(out) / 'figures' / f'{name}.png'
    fig.savefig(path)
    plt.close(fig)
    return path


def _methods(runs):
    have = {r['method'] for r in runs}
    return [m for m in METHOD_STYLE if m in have]


def _curves(runs, method, key, grid):
    """Each seed's history of `key`, resampled on a common FE grid (value of the last generation so far)."""
    rows = []
    for r in runs:
        if r['method'] != method:
            continue
        fe = np.array([h['fe'] for h in r['history']])
        v = np.array([h[key] for h in r['history']])
        rows.append(v[np.clip(np.searchsorted(fe, grid, side='right') - 1, 0, len(v) - 1)])
    return np.array(rows)


def _band(ax, runs, key, title, ylabel, label_ends=True):
    budget = max(h['fe'] for r in runs for h in r['history'])
    start = max(r['history'][0]['fe'] for r in runs)
    grid = np.linspace(start, budget, 300)
    for m in _methods(runs):
        c, ls, _ = METHOD_STYLE[m]
        Y = _curves(runs, m, key, grid)
        med = np.median(Y, 0)
        ax.fill_between(grid, np.quantile(Y, .25, 0), np.quantile(Y, .75, 0), color=c, alpha=0.12, lw=0)
        ax.plot(grid, med, color=c, ls=ls, label=m)
    ax.set_title(title)
    ax.set_xlabel('tree evaluations used (FE)')
    ax.set_ylabel(ylabel)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))


def fig_convergence(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _band(axes[0], runs, 'best_F', 'Upper objective of the best panel', 'F = validation error + panel cost')
    _band(axes[1], runs, 'best_err_test', 'Same panel on the unseen test technologies', 'balanced test error')
    _band(axes[2], runs, 'best_size', 'Size of the best panel', 'genes in panel')
    axes[0].legend(ncol=2, fontsize=8.5)
    fig.suptitle('Convergence at equal budget: median over seeds, band = middle half of seeds',
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    fig.text(0.01, -0.02, 'Test error is only monitored here; no method ever sees it during the search.',
             color=INK2, fontsize=9)
    return _save(fig, out, 'convergence')


def fig_diversity(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    _band(axes[0], runs, 'div_upper', 'Upper level: how different are the gene panels?',
          'mean Jaccard distance between panels')
    _band(axes[1], runs, 'div_lower', 'Lower level: how different are the trees for one panel?',
          'share of nodes that differ between trees')
    axes[1].legend(ncol=2, fontsize=8.5)
    fig.suptitle('Exploration vs exploitation: high = still exploring, low = converged',
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    return _save(fig, out, 'diversity')


def _strip(ax, groups, colors, markers, xlabel):
    """One row per group: every run as a dot, the median as a thick tick."""
    rng = np.random.default_rng(0)
    for i, (name, vals) in enumerate(groups):
        y = len(groups) - 1 - i
        vals = np.asarray(vals, dtype=float)
        ax.scatter(vals, y + rng.uniform(-0.16, 0.16, len(vals)), s=34, color=colors[i], marker=markers[i],
                   edgecolor=SURFACE, linewidth=0.8, alpha=0.9, zorder=3)
        med = np.median(vals)
        ax.plot([med, med], [y - 0.32, y + 0.32], color=INK, lw=2, zorder=4)
        ax.annotate(f'{med:.3f}', (med, y + 0.34), ha='center', va='bottom', fontsize=8, color=INK2)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups][::-1])
    ax.set_ylim(-0.6, len(groups) - 0.3)
    ax.set_xlabel(xlabel)
    ax.grid(axis='y', visible=False)


def fig_results(df, base, out):
    ms = [m for m in METHOD_STYLE if m in set(df['method'])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * (len(ms) + (len(base) if base is not None else 0)) + 2.2),
                             sharey=True)
    for ax, col, lab in ((axes[0], 'err_val', 'balanced error on validation technologies'),
                         (axes[1], 'err_test', 'balanced error on test technologies')):
        groups = [(m, df[df.method == m][col].values) for m in ms]
        colors, markers = [METHOD_STYLE[m][0] for m in ms], [METHOD_STYLE[m][2] for m in ms]
        if base is not None:
            for _, b in base.iterrows():
                groups.append((b['method'], [b[col]]))
                colors.append(MUTED)
                markers.append('o')
        _strip(ax, groups, colors, markers, lab)
    axes[0].set_title('Seen by the search (upper level)')
    axes[1].set_title('Never seen: the honest score')
    fig.suptitle('Final trees: one dot per seed, black tick = median. Grey rows are filter + CART baselines.',
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    return _save(fig, out, 'results')


def fig_error_vs_size(df, base, out):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for m in [m for m in METHOD_STYLE if m in set(df['method'])]:
        d = df[df.method == m]
        c, _, mk = METHOD_STYLE[m]
        ax.scatter(d['genes_used'], d['err_test'], s=46, color=c, marker=mk, edgecolor=SURFACE, linewidth=0.8, label=m)
    if base is not None:
        b = base[base['filter'] != 'All genes']
        ax.scatter(b['genes_used'], b['err_test'], s=40, color=MUTED, marker='o', edgecolor=SURFACE,
                   linewidth=0.8, label='filter + CART')
    ax.set_xlabel('genes the final tree actually uses')
    ax.set_ylabel('balanced error on test technologies')
    ax.set_title('Fewer genes and lower error is better (bottom left)')
    ax.legend(fontsize=8.5, ncol=2)
    return _save(fig, out, 'error_vs_size')


# ───────────────────────────── tree drawing ─────────────────────────────

def _layout(ct):
    x, nxt = np.zeros(len(ct)), [0]

    def place(t):
        if ct.left[t] < 0:
            x[t] = nxt[0]
            nxt[0] += 1
        else:
            place(ct.left[t])
            place(ct.right[t])
            x[t] = (x[ct.left[t]] + x[ct.right[t]]) / 2
    place(0)
    return x


def draw_tree(ax, ct, value, labels, genes, classes, cmap, vmin, vmax, title, fmt='{:.2f}', na_text='no cells'):
    """Draw a compact tree; each node is coloured by value[node] and shows it as a number."""
    x, y = _layout(ct), -ct.depth.astype(float)
    norm = plt.Normalize(vmin, vmax)
    for t in range(len(ct)):
        if ct.left[t] >= 0:
            for c in (ct.left[t], ct.right[t]):
                ax.plot([x[t], x[c]], [y[t], y[c]], color=AXIS, lw=1, zorder=1)
    for t in range(len(ct)):
        v = value[t]
        col = cmap(norm(v)) if np.isfinite(v) else '#f0efec'
        lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2] if not isinstance(col, str) else 1
        leaf = ct.left[t] < 0
        txt = (classes[labels[t]][:10] if leaf else f'{genes[ct.gene[t]]}\n> {ct.thr[t]}')
        extra = fmt.format(v) if np.isfinite(v) else na_text
        txt += '\n' + extra if extra else ''
        ax.text(x[t], y[t], txt, ha='center', va='center', fontsize=6.3, zorder=3,
                color='#ffffff' if lum < 0.5 else INK, linespacing=1.05,
                bbox=dict(boxstyle='round,pad=0.25', fc=col, ec=SURFACE, lw=1.2))
    ax.set_title(title)
    ax.set_xlim(-0.8, x.max() + 0.8)
    ax.set_ylim(y.min() - 0.6, 0.6)
    ax.axis('off')


def fig_tree(prob, data, run, out, name='tree_node_errors', split='test'):
    """The same tree three times: node error on training technologies, on unseen technologies,
    and the difference (transfer gap)."""
    import torch
    feat, thr = torch.as_tensor(run['feat'], device=prob.eng.device), torch.as_tensor(run['thr'], device=prob.eng.device)
    st = prob.tree_stats(feat, thr, splits=(split,))
    ct = CompactTree(run['feat'], run['thr'], st['train']['p'], prob.eng.D)
    h = ct.heap
    r_tr = st['train']['r'][h]
    r_un = np.where(st[split]['p_val'][h] > 0, st[split]['r_val'][h], np.nan)
    gap = r_un - r_tr
    n_leaf = int(ct.is_leaf.sum())
    fig, axes = plt.subplots(3, 1, figsize=(max(11, 0.62 * n_leaf), 15))
    vmax = max(0.5, float(np.nanmax(r_un)))
    lab = st['lab'][h]
    draw_tree(axes[0], ct, r_tr, lab, data.genes, data.classes, SEQ, 0, vmax,
              'Node error r(t) on TRAINING technologies')
    draw_tree(axes[1], ct, r_un, lab, data.genes, data.classes, SEQ, 0, vmax,
              f'Node error of the same labels on UNSEEN ({split}) technologies')
    g = float(np.nanmax(np.abs(gap))) or 1.0
    draw_tree(axes[2], ct, gap, lab, data.genes, data.classes, DIV, -g, g,
              'Transfer gap = unseen error - training error (orange: worse on unseen technologies)', fmt='{:+.2f}')
    fig.suptitle(f"Best tree of {run['method']} (seed {run['seed']}): split = gene > expression bin; "
                 f"the number is the node's error if it were a leaf", x=0.01, ha='left', fontsize=12, fontweight='bold')
    return _save(fig, out, name)


def fig_gap_by_depth(prob, runs, out):
    """Where in the tree does generalisation break? Mean node error by depth, train vs unseen."""
    import torch
    ms = [m for m in ('GA-single', 'CODBA', 'CEMBA', 'NE-CEMBA') if m in _methods(runs)] or _methods(runs)[:4]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.8), sharey=True, squeeze=False)
    D = prob.eng.D
    for ax, m in zip(axes[0], ms):
        tr, un = np.zeros(D + 1), np.zeros(D + 1)
        sel = [r for r in runs if r['method'] == m]
        for r in sel:
            st = prob.tree_stats(torch.as_tensor(r['feat'], device=prob.eng.device),
                                 torch.as_tensor(r['thr'], device=prob.eng.device), splits=('test',))
            depth = prob.eng.node_depth.cpu().numpy()
            for d in range(D + 1):
                tr[d] += st['train']['R'][depth == d].sum()         # risk summed over a level = error if cut there
                un[d] += st['test']['R_val'][depth == d].sum()
        tr, un = tr / len(sel), un / len(sel)
        ax.plot(range(D + 1), tr, color=ROLE_COLOR['train'], marker='o', label='training technologies')
        ax.plot(range(D + 1), un, color=ROLE_COLOR['test'], marker='s', label='test technologies')
        ax.fill_between(range(D + 1), tr, un, color=MUTED, alpha=0.12, lw=0)
        ax.set_title(m)
        ax.set_xlabel('tree cut at this depth')
    axes[0][0].set_ylabel('balanced error')
    axes[0][0].legend(fontsize=8.5)
    fig.suptitle('Error if the tree were cut at each depth: the grey band is the transfer gap',
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    return _save(fig, out, 'gap_by_depth')


def fig_gene_frequency(cfg, data, runs, out, method, top=30):
    from .stats import gene_frequency
    marker_of = {g: t for t, gs in cfg.get('markers', {}).items() for g in gs}
    f = gene_frequency(runs, data.genes, method).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(f) + 1.6))
    known = [g in marker_of for g in f['gene']]
    ax.barh(f['gene'], f['frequency'], color=[METHOD_STYLE[method][0] if k else '#b7d3f6' for k in known], height=0.7)
    for g, v, k in zip(f['gene'], f['frequency'], known):
        if k:
            ax.text(v + 0.01, g, f'known {marker_of[g]} marker', va='center', fontsize=8, color=INK2)
    ax.set_xlim(0, 1.35)
    ax.set_xlabel('share of seeds whose final panel contains the gene')
    ax.set_title(f'Genes {method} keeps choosing (dark bars: textbook marker genes)')
    ax.grid(axis='y', visible=False)
    return _save(fig, out, 'gene_frequency')


def fig_confusion(data, run, out):
    cm = np.array(run['report']['confusion'], dtype=float)
    keep = cm.sum(1) > 0
    cm = cm[keep] / cm[keep].sum(1, keepdims=True)
    rows = np.array(data.classes)[keep]
    fig, ax = plt.subplots(figsize=(0.55 * len(data.classes) + 3, 0.45 * len(rows) + 2.4))
    ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 0.005:
                ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                        color='#ffffff' if cm[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(data.classes)))
    ax.set_xticklabels(data.classes, rotation=45, ha='right')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true cell type')
    ax.grid(False)
    ax.set_title(f"{run['method']} (seed {run['seed']}) on test technologies: share of each true type")
    return _save(fig, out, 'confusion')


def fig_umap(data, run, out, max_cells=6000):
    """Cells in the space of the selected genes only: do types separate, and do technologies mix?"""
    import umap
    genes = np.flatnonzero(run['mask'])
    rng = np.random.default_rng(0)
    idx = rng.choice(len(data.y), min(max_cells, len(data.y)), replace=False)
    Z = umap.UMAP(n_neighbors=20, min_dist=0.3, random_state=0).fit_transform(data.X[idx][:, genes])
    y, split = data.y[idx], data.split[idx]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    common = np.argsort(-np.bincount(y, minlength=len(data.classes)))[:len(TYPE_COLORS)]
    other = ~np.isin(y, common)
    axes[0].scatter(Z[other, 0], Z[other, 1], s=4, color=MUTED, alpha=0.6, lw=0, label='other types')
    for c, col in zip(common, TYPE_COLORS):
        axes[0].scatter(Z[y == c, 0], Z[y == c, 1], s=4, color=col, alpha=0.6, lw=0, label=data.classes[c])
    for c in np.unique(y):                                  # every type is named at its centre
        axes[0].text(*np.median(Z[y == c], 0), data.classes[c], fontsize=8, ha='center', color=INK,
                     bbox=dict(fc=SURFACE, ec='none', alpha=0.7, pad=0.8))
    axes[0].set_title('Coloured by cell type')
    for s in ('train', 'val', 'test'):
        axes[1].scatter(Z[split == s, 0], Z[split == s, 1], s=4, color=ROLE_COLOR[s], alpha=0.5, lw=0,
                        label=f'{s} technologies')
    axes[1].set_title('Coloured by technology role (well mixed = the panel transfers)')
    for ax in axes:
        ax.legend(markerscale=3, fontsize=8, loc='best')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(f"UMAP of cells using only the {len(genes)} genes chosen by {run['method']}",
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    return _save(fig, out, 'umap_panel')


def fig_panel_classifiers(pc, out):
    clfs = [c[:-5] for c in pc.columns if c.endswith('_test')]
    fig, axes = plt.subplots(1, len(clfs), figsize=(5.2 * len(clfs), 0.36 * pc['method'].nunique() + 2), sharey=True,
                             squeeze=False)
    names = [m for m in METHOD_STYLE if m in set(pc['method'])] + \
            [m for m in pc['method'].unique() if m not in METHOD_STYLE]
    for ax, c in zip(axes[0], clfs):
        groups = [(m, pc[pc.method == m][f'{c}_test'].values) for m in names]
        _strip(ax, groups, [METHOD_STYLE.get(m, (MUTED,))[0] for m in names],
               [METHOD_STYLE.get(m, (0, 0, 'o'))[2] for m in names], 'balanced error on test technologies')
        ax.set_title(f'{c} trained on the panel')
    fig.suptitle('Is the panel good beyond one tree? Other classifiers trained on the same genes',
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    return _save(fig, out, 'panel_classifiers')


def make_all(cfg, data, prob, runs, out):
    import pandas as pd
    from .stats import runs_table
    df = runs_table(runs)
    tables = Path(out) / 'tables'
    base = pd.read_csv(tables / 'baselines.csv') if (tables / 'baselines.csv').exists() else None
    fig_convergence(runs, out)
    fig_diversity(runs, out)
    fig_results(df, base, out)
    fig_error_vs_size(df, base, out)
    fig_gap_by_depth(prob, runs, out)
    main = 'NE-CEMBA' if 'NE-CEMBA' in set(df.method) else df.groupby('method')['F'].median().idxmin()
    mine = [r for r in runs if r['method'] == main]
    best = min(mine, key=lambda r: r['report']['F'])        # chosen by the validation objective, not by test
    fig_tree(prob, data, best, out)
    if 'GA-single' in set(df.method):
        ga = min((r for r in runs if r['method'] == 'GA-single'), key=lambda r: r['report']['F'])
        fig_tree(prob, data, ga, out, name='tree_node_errors_ga_single')
    fig_gene_frequency(cfg, data, runs, out, main)
    fig_confusion(data, best, out)
    fig_umap(data, best, out)
    if (tables / 'panel_classifiers.csv').exists():
        fig_panel_classifiers(pd.read_csv(tables / 'panel_classifiers.csv'), out)
