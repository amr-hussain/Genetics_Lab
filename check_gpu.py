"""Report the devices and measure how fast the tree engine is on this machine.

    python check_gpu.py            # full-size problem
    python check_gpu.py --fast     # laptop-size problem

Prints tree evaluations per second and the cost of growing one greedy tree, measured in
tree evaluations (this is `cart_fe_cost`, which run_study.py uses to keep budgets fair).
"""
import argparse
import json
import time
import torch
from src.config import load_config, out_dir
from src.data import load_data
from src.bilevel import Problem


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def calibrate(cfg, data, device, seconds=3.0):
    prob = Problem(cfg, data, device)
    eng, dev = prob.eng, prob.eng.device
    g = torch.Generator(device=dev).manual_seed(0)
    P = 2048 if dev.type == 'cuda' else 128
    feat = torch.randint(eng.G, (P, eng.I), device=dev, generator=g)
    thr = torch.randint(eng.B - 1, (P, eng.I), device=dev, generator=g)
    eng.evaluate(feat, thr)                                 # warm-up
    sync(dev)
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        eng.evaluate(feat, thr)
        n += P
    sync(dev)
    eval_per_s = n / (time.time() - t0)
    T = 64 if dev.type == 'cuda' else 8
    panel = torch.stack([torch.randperm(eng.G, device=dev, generator=g)[:prob.kmax] for _ in range(T)])
    ps = torch.full((T,), prob.kmax, device=dev)
    eng.build_cart(panel, ps)
    sync(dev)
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        eng.build_cart(panel, ps)
        n += T
    sync(dev)
    cart_per_s = n / (time.time() - t0)
    return {'device': str(dev), 'evals_per_s': eval_per_s, 'carts_per_s': cart_per_s,
            'cart_fe_cost': eval_per_s / cart_per_s}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    a = ap.parse_args()
    cfg = load_config(fast=a.fast)
    print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
    devices = [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu']
    for d in devices:
        if d != 'cpu':
            i = int(d[-1])
            free, total = torch.cuda.mem_get_info(i)
            print(f'  {d}: {torch.cuda.get_device_name(i)}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free')
    data = load_data(cfg)
    print(f'data: {data.X.shape[0]} cells x {data.X.shape[1]} genes, {len(data.classes)} cell types; '
          f"train/val/test cells = {[len(data.idx(s)) for s in ('train', 'val', 'test')]}")
    for d in devices:
        r = calibrate(cfg, data, d)
        print(f"  {d}: {r['evals_per_s']:,.0f} tree evaluations/s, {r['carts_per_s']:,.0f} greedy trees/s "
              f"-> one greedy tree costs {r['cart_fe_cost']:.1f} evaluations")
        json.dump(r, open(out_dir(cfg) / f"calibration_{d.replace(':', '')}.json", 'w'), indent=1)
