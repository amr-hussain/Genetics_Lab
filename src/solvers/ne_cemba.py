"""NE-CEMBA: the two node-error feedback links added to CEMBA.

Link 1, node-risk-directed local search (lower level)
    Plain local search changes a random node. Most random nodes are a waste: deep nodes that
    no cell reaches, or nodes that are already pure. Here the node is drawn with probability
    proportional to

        w(t) = R(T_t) + gamma * max(0, R_val(T_t) - R(T_t))

    R(T_t)      training error still left below node t  -> "there is something to fix here"
    the bracket how much worse that subtree does on unseen technologies than on training ones
                -> "what was learnt here does not transfer"
    Because subtree risks add up level by level, every depth gets the same total weight and,
    inside a depth, effort goes where the error is. The move is still accepted only if the
    LOWER objective (training) improves, so the lower level keeps its own goal.

Link 2, tree-to-panel feedback (upper level)
    Each gene earns credit when splits that use it reduce the error on VALIDATION technologies:

        credit[g] <- (1 - rho) * credit[g] + rho * mean over the population's trees of
                     sum of gain_val(t) over nodes t that split on g

    A gene that only helps on training technologies earns nothing (or negative credit).
    Panel mutation then (a) drops low-credit genes more often than high-credit ones and
    (b) draws a share `eta` of its additions in proportion to positive credit, which brings
    back useful genes that were lost. The rest of the additions stay uniform (exploration).
"""
import torch
from ..node_errors import node_stats


def node_weights(prob, feat, thr, mode, gamma):
    """Probability weights [M, I] for choosing the node to change. Costs one evaluation on
    train + validation per tree, which is charged to the budget."""
    eng = prob.eng
    r = eng.evaluate(feat, thr, splits=('val',) if mode == 'risk' else (), stats=True)
    prob.fe += feat.shape[0] * (1 + (prob.val_ratio if mode == 'risk' else 0))
    reached = (r['heap_train'].sum(-1)[:, :eng.I] > 0).float()
    if mode == 'reach':
        return reached + 1e-6
    s = node_stats(r['heap_train'], r['lab'], eng.D, r['heap_val'])
    I = eng.I
    w = s['R_sub'][:, :I] + gamma * (s['R_val_sub'][:, :I] - s['R_sub'][:, :I]).clamp_min(0)
    return w * reached + 1e-6


def update_credit(credit, feat, gain_val, rho):
    """Exponential moving average of each gene's validation gain over the current population."""
    new = torch.zeros_like(credit)
    new.scatter_add_(0, feat.reshape(-1), gain_val.reshape(-1))
    return (1 - rho) * credit + rho * new / feat.shape[0]


def panel_weights(credit, mask, eta, g):
    """(add_w [G], rm_factor [M, G]) for operators.panel_mutate."""
    pos = credit.clamp_min(0)
    uniform = torch.full_like(credit, 1.0 / len(credit))
    add_w = uniform if pos.sum() <= 0 else (1 - eta) * uniform + eta * pos / pos.sum()
    # rank genes inside each panel by credit (tiny noise breaks ties): lowest credit -> factor 2, highest -> 0
    noise = torch.rand(mask.shape, device=mask.device, generator=g) * 1e-9
    c = (credit[None, :] + noise).masked_fill(~mask, float('inf'))
    rank = c.argsort(1).argsort(1).float()
    size = mask.sum(1, keepdim=True).float()
    rm_factor = (2 * (1 - rank / (size - 1).clamp_min(1))).clamp(0, 2)
    return add_w, rm_factor
