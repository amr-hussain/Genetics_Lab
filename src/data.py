"""Data: human pancreas across 9 sequencing technologies, split by technology.

    train technologies  -> the lower level fits trees on these cells
    val technologies    -> the upper level scores gene panels on these cells
    test technologies   -> touched once, at the very end

Candidate genes (highly variable genes) and bin edges are computed from the
training technologies only, so nothing leaks from validation or test.
"""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import urllib.request
import numpy as np


@dataclass
class Data:
    X: np.ndarray            # cells x genes, float32, log-normalised expression
    Xb: np.ndarray           # cells x genes, uint8, binned expression (0 = not expressed)
    y: np.ndarray            # integer cell-type labels
    tech: np.ndarray         # technology name per cell
    split: np.ndarray        # 'train' | 'val' | 'test' per cell
    genes: np.ndarray
    classes: list
    n_bins: int
    name: str = 'pancreas'
    meta: dict = field(default_factory=dict)

    def idx(self, split):
        return np.flatnonzero(self.split == split)


def bin_expression(X, train_rows, n_bins):
    """Cut every gene into n_bins levels.

    Bin 0 means "not expressed". Bins 1..n_bins-1 are equal-count slices of the
    non-zero values seen in TRAINING cells. A tree split "gene > b" then means
    "expressed above this training quantile", which is easy to read.
    """
    Xb = np.zeros(X.shape, dtype=np.uint8)
    probs = np.linspace(0, 1, n_bins)[1:-1]              # n_bins - 2 inner cut points
    for g in range(X.shape[1]):
        col = X[:, g]
        nz = col[train_rows]
        nz = nz[nz > 0]
        if nz.size == 0:
            continue
        edges = np.quantile(nz, probs)
        pos = col > 0
        Xb[pos, g] = 1 + np.searchsorted(edges, col[pos], side='right')
    return Xb


def stratified_subsample(y, groups, n, seed):
    """About n cells, sampled inside every (technology, cell type) group so none disappears."""
    rng = np.random.default_rng(seed)
    key = np.char.add(np.char.add(groups.astype(str), '|'), y.astype(str))
    frac, ids = n / len(y), []
    for k in np.unique(key):
        members = np.flatnonzero(key == k)
        take = min(len(members), max(int(round(frac * len(members))), 5))
        ids.extend(rng.choice(members, take, replace=False))
    return np.sort(np.array(ids))


def _download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {url} -> {dest}')
    req = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(req) as r, open(dest, 'wb') as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def _load_pancreas(cfg):
    import scanpy as sc
    import scipy.sparse as sp
    d = cfg['data']
    path = Path(cfg['root']) / d['dir'] / d['file']
    if not path.exists():
        _download(d['url'], path)
    adata = sc.read_h5ad(path)
    tech = adata.obs[d['tech_key']].astype(str).values
    label = adata.obs[d['label_key']].astype(str).values
    roles = {t: r for r in ('train', 'val', 'test') for t in d[f'{r}_techs']}
    unknown = sorted(set(tech) - set(roles))
    if unknown:
        raise ValueError(f'Technologies not assigned a role in config.yaml: {unknown}')
    split = np.array([roles[t] for t in tech])

    # Keep only cell types with enough training cells (a tree cannot learn a type it never sees).
    names, counts = np.unique(label[split == 'train'], return_counts=True)
    classes = [n for n, c in zip(names, counts) if c >= d['min_cells_per_class']]
    keep = np.isin(label, classes)
    dropped = {n: int((label == n).sum()) for n in np.unique(label) if n not in classes}
    adata, tech, label, split = adata[keep].copy(), tech[keep], label[keep], split[keep]
    y = np.searchsorted(np.array(classes), label)

    if d.get('subsample_cells'):
        ids = stratified_subsample(y, tech, d['subsample_cells'], cfg['seed'])
        adata, tech, y, split = adata[ids].copy(), tech[ids], y[ids], split[ids]

    # The file's X is already depth-normalised and log-transformed (scIB preprocessing).
    xmax = adata.X.max()
    if xmax > 50:
        raise ValueError(f'Expected log-normalised X, but max value is {xmax:.1f}')

    # Highly variable genes, chosen inside each training technology and then combined.
    tr = adata[split == 'train'].copy()
    sc.pp.highly_variable_genes(tr, n_top_genes=d['n_genes'], flavor='seurat', batch_key=d['tech_key'])
    hv = tr.var['highly_variable'].values
    adata = adata[:, hv]
    X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    X = np.ascontiguousarray(X, dtype=np.float32)
    meta = {'dropped_classes': dropped, 'source': str(path.name)}
    return X, y, tech, split, np.asarray(adata.var_names), classes, meta


def make_synthetic(n_cells=3000, n_genes=200, n_classes=6, n_techs=6, seed=0):
    """A small offline stand-in with the same difficulty: some genes mark cell types in
    every technology (transferable), others only look informative inside the training
    technologies (technology-specific traps)."""
    rng = np.random.default_rng(seed)
    techs = np.array([f'tech{i}' for i in range(n_techs)])
    tech = rng.choice(techs, n_cells)
    y = rng.integers(0, n_classes, n_cells)
    X = rng.gamma(0.4, 1.0, (n_cells, n_genes)).astype(np.float32)
    X[rng.random(X.shape) < 0.5] = 0
    n_mark = 3 * n_classes
    for g in range(n_mark):                                # true markers: work everywhere
        X[y == g % n_classes, g] += rng.gamma(4.0, 1.0, int((y == g % n_classes).sum()))
    train_like = np.isin(tech, techs[: n_techs // 2 + 1])
    for g in range(n_mark, 2 * n_mark):                    # traps: only work in training technologies
        rows = (y == g % n_classes) & train_like
        X[rows, g] += rng.gamma(6.0, 1.0, int(rows.sum()))
    scale = dict(zip(techs, rng.uniform(0.6, 1.4, n_techs)))     # technology-wide intensity shift
    X *= np.array([scale[t] for t in tech], dtype=np.float32)[:, None]
    k = n_techs // 2 + 1
    roles = {t: ('train' if i < k else 'val' if i < k + (n_techs - k + 1) // 2 else 'test')
             for i, t in enumerate(techs)}
    split = np.array([roles[t] for t in tech])
    genes = np.array([f'marker{g}' if g < n_mark else f'trap{g}' if g < 2 * n_mark else f'noise{g}'
                      for g in range(n_genes)])
    return X, y, tech, split, genes, [f'type{c}' for c in range(n_classes)], {'source': 'synthetic'}


def load_data(cfg):
    d = cfg['data']
    key = hashlib.md5(json.dumps([d, cfg['seed']], sort_keys=True).encode()).hexdigest()[:10]
    cache = Path(cfg['root']) / 'data' / f"processed_{d['name']}_{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return Data(z['X'], z['Xb'], z['y'], z['tech'], z['split'], z['genes'], list(z['classes']),
                    int(z['n_bins']), d['name'], json.loads(str(z['meta'])))
    if d['name'] == 'synthetic':
        X, y, tech, split, genes, classes, meta = make_synthetic(seed=cfg['seed'], **d.get('synthetic', {}))
    else:
        X, y, tech, split, genes, classes, meta = _load_pancreas(cfg)
    keep = X[split == 'train'].std(axis=0) > 0             # constant genes cannot split anything
    X, genes = X[:, keep], genes[keep]
    Xb = bin_expression(X, split == 'train', d['n_bins'])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, Xb=Xb, y=y, tech=tech, split=split, genes=genes,
                        classes=np.array(classes), n_bins=d['n_bins'], meta=json.dumps(meta))
    return Data(X, Xb, y, tech, split, genes, classes, d['n_bins'], d['name'], meta)


def summarize(data):
    import pandas as pd
    df = pd.DataFrame({'tech': data.tech, 'split': data.split,
                       'celltype': np.array(data.classes)[data.y]})
    by_tech = df.groupby(['split', 'tech']).size().rename('cells').reset_index()
    by_class = df.pivot_table(index='celltype', columns='split', aggfunc='size', fill_value=0)
    return by_tech, by_class[[c for c in ('train', 'val', 'test') if c in by_class]]
