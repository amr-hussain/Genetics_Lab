"""Tables and statistical tests over the runs (one run = one method with one seed)."""
import itertools
import numpy as np
import pandas as pd
from scipy import stats as st


def runs_table(runs):
    rows = []
    for r in runs:
        rep = {k: v for k, v in r['report'].items() if k != 'confusion'}
        rows.append({'method': r['method'], 'seed': r['seed'], **rep, 'generations': r['generations'],
                     'fe': r['fe'], 'minutes': r['seconds'] / 60})
    return pd.DataFrame(rows)


def summary_table(df, order):
    """Median and inter-quartile range per method (medians are safer than means with few seeds)."""
    cols = ['F', 'err_val', 'err_test', 'f1_test', 'panel_size', 'genes_used', 'splits_used', 'generations', 'minutes']
    g = df.groupby('method')
    out = pd.DataFrame({'runs': g.size()})
    for c in cols:
        out[c] = g[c].median()
        if c in ('F', 'err_val', 'err_test'):
            out[f'{c}_iqr'] = g[c].quantile(0.75) - g[c].quantile(0.25)
    return out.reindex([m for m in order if m in out.index])


def holm(p):
    """Holm step-down correction for several tests at once."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def paired_tests(df, reference, metric='err_test'):
    """Wilcoxon signed-rank test of every method against `reference`, paired by seed
    (same seed = same starting panels), with Holm correction. `wins` counts the seeds where
    the reference is better (lower)."""
    wide = df.pivot(index='seed', columns='method', values=metric).dropna()
    rows = []
    for m in wide.columns:
        if m == reference:
            continue
        d = wide[m] - wide[reference]
        try:
            p = st.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        except ValueError:
            p = np.nan
        rows.append({'reference': reference, 'other': m, 'metric': metric, 'seeds': len(d),
                     'median_diff': float(d.median()), 'wins': int((d > 0).sum()),
                     'losses': int((d < 0).sum()), 'p': p})
    out = pd.DataFrame(rows)
    if len(out):
        out['p_holm'] = holm(out['p'].fillna(1.0))
    return out


def friedman(df, metric='err_test'):
    """Friedman test: do the methods differ at all? Also returns each method's mean rank."""
    wide = df.pivot(index='seed', columns='method', values=metric).dropna()
    if wide.shape[0] < 3 or wide.shape[1] < 3:
        return np.nan, wide.rank(axis=1).mean()
    return st.friedmanchisquare(*[wide[c] for c in wide.columns]).pvalue, wide.rank(axis=1).mean()


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def panel_stability(runs):
    """Mean pairwise Jaccard similarity of the final panels across seeds, per method.
    1 = every seed found the same genes; near 0 = each seed found a different panel."""
    rows = []
    for m in sorted({r['method'] for r in runs}):
        panels = [np.flatnonzero(r['mask']) for r in runs if r['method'] == m]
        pairs = [jaccard(a, b) for a, b in itertools.combinations(panels, 2)]
        rows.append({'method': m, 'stability': float(np.mean(pairs)) if pairs else np.nan})
    return pd.DataFrame(rows)


def gene_frequency(runs, genes, method):
    """How often each gene appears in the final panel of `method` across seeds."""
    masks = np.array([r['mask'] for r in runs if r['method'] == method])
    freq = masks.mean(0)
    order = np.argsort(-freq)
    return pd.DataFrame({'gene': genes[order], 'frequency': freq[order]})[freq[order] > 0]
