"""Baselines that use no metaheuristic, and classifiers that score a finished gene panel.

Filter + CART: rank genes by a simple score on the training cells, keep the top k, grow one
greedy tree. This is what you would do without any search.
Panel classifiers: train a Random Forest, kNN and gradient-boosted trees on a panel's genes
(training technologies) and test on the unseen test technologies. This shows whether a panel
found for ONE tree is a good gene panel in general.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import balanced_accuracy_score


def filter_scores(name, X, y, seed):
    if name == 'Variance':
        return X.var(axis=0)
    if name == 'ANOVA':
        return np.nan_to_num(f_classif(X, y)[0])
    if name == 'MutualInfo':
        return mutual_info_classif(X, y, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def run_filter_baselines(cfg, data, prob):
    """Top-k genes by each filter -> one greedy CART tree -> errors on val and test technologies."""
    eng, rows, panels = prob.eng, [], {}
    tr = data.idx('train')
    todo = [(f, k) for f in cfg['baselines']['filters'] for k in cfg['baselines']['k_values']]
    scores = {f: filter_scores(f, data.X[tr], data.y[tr], cfg['seed']) for f in cfg['baselines']['filters']}
    todo.append(('All genes', eng.G))
    for f, k in todo:
        genes = np.arange(eng.G) if f == 'All genes' else np.argsort(-scores[f])[:k]
        panel = torch.as_tensor(genes.copy(), device=eng.device)[None, :]
        ps = torch.tensor([len(genes)] * 4, device=eng.device)       # the four greedy rules, keep the best fit
        f2, t2 = prob.cart(panel.repeat(4, 1), ps, style=torch.arange(4, device=eng.device))
        b = int(prob.lower(f2, t2).argmin())
        feat, thr = f2[b:b + 1], t2[b:b + 1]
        mask = torch.zeros(eng.G, dtype=torch.bool, device=eng.device)
        mask[panel[0]] = True
        rep = prob.report(mask, feat[0], thr[0])
        name = 'All genes + CART' if f == 'All genes' else f'{f} top-{k} + CART'
        rep.pop('confusion')
        rows.append({'method': name, 'filter': f, 'k': k, **rep})
        panels[name] = genes
    return pd.DataFrame(rows), panels


def make_classifier(name, seed, n_classes):
    if name == 'RF':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(300, class_weight='balanced', n_jobs=-1, random_state=seed)
    if name == 'kNN':
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(15, weights='distance', n_jobs=-1)
    if name == 'XGB':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                             tree_method='hist', n_jobs=-1, random_state=seed)
    raise ValueError(name)


def score_panel(cfg, data, genes, seed=0):
    """Balanced error on val and test technologies for each classifier trained on `genes` only."""
    from sklearn.utils.class_weight import compute_sample_weight
    tr, out = data.idx('train'), {}
    Xtr, ytr = data.X[tr][:, genes], data.y[tr]
    for name in cfg['baselines']['classifiers']:
        clf = make_classifier(name, seed, len(data.classes))
        if name == 'XGB':                                   # XGBoost needs labels 0..k-1 and explicit weights
            clf.fit(Xtr, ytr, sample_weight=compute_sample_weight('balanced', ytr))
        else:
            clf.fit(Xtr, ytr)
        for s in ('val', 'test'):
            idx = data.idx(s)
            out[f'{name}_{s}'] = 1 - balanced_accuracy_score(data.y[idx], clf.predict(data.X[idx][:, genes]))
    return out
