"""Run the whole study.

    python run_study.py --fast                 # small end-to-end check (minutes)
    python run_study.py --hours 6              # full study sized to fit 6 hours on the available GPUs
    python run_study.py --hours 6 --resume     # continue after an interruption
    python run_study.py --stage report         # rebuild tables and figures from saved runs

Stages: budget -> search -> baselines -> report.
Every (method, seed) run is saved to <out>/runs/, so finished runs are never repeated.
"""
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import yaml
import torch.multiprocessing as mp
from src.config import load_config, out_dir, set_seed
from src.data import load_data
from src.bilevel import Problem
from src.solvers import METHODS


def log(out, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(Path(out) / 'progress.log', 'a') as f:
        f.write(line + '\n')


def run_path(out, method, seed):
    return Path(out) / 'runs' / f'{method}_s{seed}.pt'


def load_runs(out):
    return [torch.load(p, weights_only=False) for p in sorted((Path(out) / 'runs').glob('*_s*.pt'))]


# ───────────────────────────── budget ─────────────────────────────

def make_budget(cfg, data, devices, hours, out):
    """Decide how many tree evaluations (FE) every run gets, the same for all methods.

    A short pilot measures each method's real speed (FE per second, including all the
    bookkeeping around the tree engine). The budget is what the SLOWEST method can do in its
    share of the time, so the whole study fits in `hours`."""
    path = Path(out) / 'budget.json'
    if path.exists():
        return json.load(open(path))
    b = dict(cfg['budget'])
    if not b.get('cart_fe_cost'):
        from check_gpu import calibrate
        b['calibration'] = calibrate(cfg, data, devices[0])
        b['cart_fe_cost'] = round(b['calibration']['cart_fe_cost'], 1)
    cfg['budget']['cart_fe_cost'] = b['cart_fe_cost']
    if not b.get('fe'):
        n_runs = len(cfg['methods']) * cfg['seeds']
        per_run = hours * 3600 * len(devices) * 0.85 / n_runs         # 15% kept for baselines and reporting
        rates = {}
        for m in cfg['methods']:
            prob = Problem(cfg, data, devices[0])
            METHODS[m](prob, cfg, 0, budget_fe=float('inf'), max_seconds=20).run()
            rates[m] = prob.fe / 20
        b['pilot_fe_per_s'], b['seconds_per_run'] = rates, per_run
        b['fe'] = float(int(min(rates.values()) * per_run))
        b['max_minutes_per_run'] = per_run * 1.5 / 60
    json.dump(b, open(path, 'w'), indent=1)
    return b


# ───────────────────────────── search ─────────────────────────────

def worker(device, jobs, cfg, out, resume):
    try:
        data = load_data(cfg)
        while True:
            job = jobs.get()
            if job is None:
                return
            method, seed = job
            path = run_path(out, method, seed)
            if path.exists():
                continue
            set_seed(seed)
            prob = Problem(cfg, data, device)
            cap = cfg['budget'].get('max_minutes_per_run')
            solver = METHODS[method](prob, cfg, seed, cfg['budget']['fe'],
                                     max_seconds=cap * 60 if cap else None,
                                     ckpt=path.with_suffix('.ckpt'))
            t0 = time.time()
            res = solver.run(resume=resume)
            torch.save(res, path)
            path.with_suffix('.ckpt').unlink(missing_ok=True)
            r = res['report']
            log(out, f"{device} {method:14s} seed {seed}: F={r['F']:.4f} val={r['err_val']:.4f} "
                     f"test={r['err_test']:.4f} genes={r['panel_size']} gens={res['generations']} "
                     f"{(time.time() - t0) / 60:.1f} min")
    except Exception:
        log(out, f'{device} FAILED:\n{traceback.format_exc()}')
        raise


def run_search(cfg, devices, out, resume, workers_per_device=1):
    todo = [(m, s) for s in range(cfg['seeds']) for m in cfg['methods'] if not run_path(out, m, s).exists()]
    log(out, f"search: {len(todo)} runs to do, budget {cfg['budget']['fe']:,.0f} FE each, devices {devices}")
    if not todo:
        return
    slots = [d for d in devices for _ in range(workers_per_device)]
    if len(slots) == 1:                                     # one device: run in this process (easier to debug)
        q = mp.get_context('spawn').Queue()
        for j in todo + [None]:
            q.put(j)
        worker(slots[0], q, cfg, out, resume)
        return
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    for j in todo + [None] * len(slots):
        q.put(j)
    procs = [ctx.Process(target=worker, args=(d, q, cfg, out, resume)) for d in slots]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit('a worker failed; see progress.log, then rerun with --resume')


# ─────────────────────── baselines and report ───────────────────────

def run_baselines(cfg, data, device, out):
    from src.baselines import run_filter_baselines, score_panel
    import pandas as pd
    tables = Path(out) / 'tables'
    prob = Problem(cfg, data, device)
    base, panels = run_filter_baselines(cfg, data, prob)
    base.to_csv(tables / 'baselines.csv', index=False)
    np.savez(tables / 'baseline_panels.npz', **{k.replace(' ', '_'): v for k, v in panels.items()})
    log(out, 'baselines: filter + CART done')
    rows = []
    for name, genes in panels.items():
        rows.append({'method': name, 'seed': 0, 'n_genes': len(genes), **score_panel(cfg, data, genes)})
    for r in load_runs(out):
        genes = np.flatnonzero(r['mask'])
        rows.append({'method': r['method'], 'seed': r['seed'], 'n_genes': len(genes),
                     **score_panel(cfg, data, genes, r['seed'])})
    pd.DataFrame(rows).to_csv(tables / 'panel_classifiers.csv', index=False)
    log(out, 'baselines: panel classifiers done')


def run_report(cfg, data, device, out):
    from src import stats, plots
    import pandas as pd
    tables = Path(out) / 'tables'
    runs = load_runs(out)
    if not runs:
        log(out, 'report: no runs found')
        return
    df = stats.runs_table(runs)
    df.to_csv(tables / 'runs.csv', index=False)
    order = [m for m in METHODS if m in set(df['method'])]
    stats.summary_table(df, order).to_csv(tables / 'summary.csv')
    tests = [stats.paired_tests(df, ref, metric) for metric in ('F', 'err_test')
             for ref in ('NE-CEMBA', 'CEMBA', 'GA-single') if ref in order]
    if tests:
        pd.concat(tests).to_csv(tables / 'paired_tests.csv', index=False)
    fr = [{'metric': m, 'friedman_p': stats.friedman(df, m)[0], **stats.friedman(df, m)[1].to_dict()}
          for m in ('F', 'err_test')]
    pd.DataFrame(fr).to_csv(tables / 'friedman.csv', index=False)
    stats.panel_stability(runs).to_csv(tables / 'panel_stability.csv', index=False)
    plots.make_all(cfg, data, Problem(cfg, data, device), runs, out)
    log(out, f'report: tables and figures written to {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fast', action='store_true', help='small problem, small budget')
    ap.add_argument('--hours', type=float, default=6.0, help='wall-clock time the search may take')
    ap.add_argument('--methods', help='comma-separated subset of: ' + ', '.join(METHODS))
    ap.add_argument('--seeds', type=int)
    ap.add_argument('--resume', action='store_true', help='continue interrupted runs from their checkpoints')
    ap.add_argument('--stage', default='all', choices=['all', 'budget', 'search', 'baselines', 'report'])
    ap.add_argument('--devices', help="e.g. 'cuda:0,cuda:1' or 'cpu' (default: every GPU)")
    ap.add_argument('--workers-per-device', type=int, default=1)
    ap.add_argument('--synthetic', action='store_true', help='use the offline synthetic data')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help="override any config entry, e.g. --set problem.depth=8 --set out_dir=outputs_d8")
    a = ap.parse_args()

    over = {}
    if a.synthetic:
        over = {'data': {'name': 'synthetic'}, 'out_dir': 'outputs_synthetic'}
    for kv in a.set:                                        # 'a.b.c=value' -> {'a': {'b': {'c': value}}}
        key, val = kv.split('=', 1)
        node, *path = over, *key.split('.')
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = yaml.safe_load(val)
    cfg = load_config(fast=a.fast, overrides=over)
    if a.methods:
        cfg['methods'] = a.methods.split(',')
    if a.seeds:
        cfg['seeds'] = a.seeds
    devices = a.devices.split(',') if a.devices else \
        ([f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu'])
    out = out_dir(cfg)
    data = load_data(cfg)
    log(out, f"data: {data.X.shape[0]} cells x {data.X.shape[1]} genes, {len(data.classes)} cell types, "
             f"train/val/test = {[len(data.idx(s)) for s in ('train', 'val', 'test')]}")

    if a.stage in ('all', 'budget', 'search'):
        cfg['budget'].update(make_budget(cfg, data, devices, a.hours, out))
        log(out, f"budget: {cfg['budget']['fe']:,.0f} FE per run, one greedy tree = {cfg['budget']['cart_fe_cost']} FE")
    else:
        b = Path(out) / 'budget.json'
        if b.exists():
            cfg['budget'].update(json.load(open(b)))
    if a.stage in ('all', 'search'):
        run_search(cfg, devices, out, a.resume, a.workers_per_device)
    if a.stage in ('all', 'baselines'):
        run_baselines(cfg, data, devices[0], out)
    if a.stage in ('all', 'report'):
        run_report(cfg, data, devices[0], out)
