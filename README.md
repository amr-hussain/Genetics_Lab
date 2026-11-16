# meta-power: bi-level metaheuristics for gene panels and decision trees

A tutorial and a GPU study comparing **CODBA**, **CEMBA** and a new **node-error-guided CEMBA (NE-CEMBA)** on a
hard single-cell RNA problem: choose a small gene panel, and a depth-6 decision tree over it, that names the
cell type of human pancreas cells **measured with sequencing technologies the tree has never seen**.

* **Upper level (leader):** the gene panel (4 to 48 of 2,000 candidate genes). Objective: balanced error of the
  lower level's tree on the *validation* technologies + 0.05 x panel size / 48.
* **Lower level (follower):** the tree (a gene and threshold at each of 63 nodes). Objective: balanced error on the
  *training* technologies + a small cost per split.
* **Test technologies** are never used for any decision.

Data: scIB human pancreas benchmark (16,382 cells, 9 technologies). Train = inDrop1-3, CEL-seq2, Fluidigm C1;
validation = inDrop4, Smart-seq2; test = CEL-seq, SMARTer.

## Methods (equal budget in tree evaluations, 10 seeds)

| method | upper level | lower level |
|---|---|---|
| GA-single | GA over panels | best of 4 greedy CART trees, no search |
| GA-single-FB | + credit-guided panel mutation (NE link 2) | same |
| Nested | GA over panels | fresh GA on trees for every panel |
| CODBA | GA over panels | decomposed sub-populations, archive, co-evolution |
| CEMBA | island GA + migration | inherited lower populations + local search |
| CEMBA-reach | same | local search on reached nodes only (control) |
| NE-CEMBA | + credit-guided mutation (link 2) | local search weighted by node risk and transfer gap (link 1) |
| NE-CEMBA-noLS / -noFB | ablations: one link switched off | |

Baselines: Variance / ANOVA F / mutual information top-k genes + one greedy tree; all 2,000 genes + one greedy
tree. Every final panel is also scored with Random Forest, kNN and XGBoost.

Node-error measures computed for every node (training and unseen technologies): Gini, entropy, misclassification
r(t), node risk R(t), subtree risk R(T_t), cost-complexity link strength g(t), C4.5 pessimistic error, split gain,
**transfer gap** and **unseen gain**. Cost-complexity and reduced-error pruning are included as classical uses.

## Running

```bash
pip install -r requirements.txt      # torch for your CUDA first
python -m pytest tests -q            # 21 tests, synthetic data, CPU, ~10 s
python check_gpu.py                  # devices and tree evaluations per second
python run_study.py --fast           # small end-to-end version, ~3 min
python run_study.py --hours 6        # full study, both GPUs; --resume after a crash
jupytext --to notebook --execute tutorial_bilevel_trees.py    # TUTORIAL_FAST=1 for the small version
```

`run_study.py --set key=value` overrides any entry of `config.yaml`, e.g. `--set problem.depth=8 --set out_dir=outputs_d8`.

Outputs: `outputs/tables/*.csv` (per-run results, medians, paired Wilcoxon tests with Holm correction, Friedman
test, panel stability, baselines, panel classifiers), `outputs/figures/*.png`, `outputs/runs/*.pt`.

## Layout

```
config.yaml                 every setting; `fast:` block for the small version
run_study.py                budget calibration -> search on all GPUs -> baselines -> tables and figures
check_gpu.py                engine speed and greedy-tree cost
tutorial_bilevel_trees.py   the tutorial (jupytext percent format; .ipynb is generated)
src/data.py                 download, technology split, HVGs on training technologies, 16-level binning
src/tree_gpu.py             batched tree evaluator and batched histogram CART (PyTorch)
src/node_errors.py          all node-error measures, cost-complexity and reduced-error pruning
src/bilevel.py              the two objectives and the evaluation counter
src/operators.py            selection, crossover, mutation, repair
src/solvers/                GA-single, Nested, CODBA, CEMBA (+ variants), NE-CEMBA links
src/baselines.py, stats.py, plots.py
tests/                      engine vs scikit-learn, node errors by hand, CCP vs scikit-learn, solvers, resume
```

## Design decisions from the pilot

A pilot (every method, 2 seeds, 1 minute each, full data) settled two settings before the main run:

* **Depth 6, not 8.** Depth 8 gave no consistent gain and trees four times larger.
* **No "regrow" move** (change a node, then regrow the subtree below it greedily). It costs one greedy tree
  (~42 evaluations) per move; without it, the methods with a lower-level search ran about 5x more generations
  and most of them did better. The move is still in the code (`lower.regrow_frac`) and covered by tests.
* The pilot also showed GA-single, which does no lower-level search, was hard to beat at equal budget. That is
  why **GA-single-FB** was added: it tests the node-error feedback where the budget goes to the upper level.

## Results (full study: 9 methods x 10 seeds, 16.7M tree evaluations per run, 5.1 h on 2 GPUs)

Medians over 10 seeds (tables in `outputs/tables/`; figures in `outputs/figures/`):

| method | F (val + size) | val error | test error | genes | generations |
|---|---|---|---|---|---|
| GA-single | **0.086** | **0.066** | 0.152 | 18 | 3019 |
| GA-single-FB | 0.089 | 0.071 | **0.121** | 17.5 | 3019 |
| Nested | 0.092 | 0.075 | 0.126 | 15 | 774 |
| CODBA | 0.096 | 0.079 | 0.141 | 15 | 903 |
| NE-CEMBA-noLS | 0.103 | 0.089 | 0.184 | 13 | 3515 |
| CEMBA-reach | 0.103 | 0.091 | 0.173 | 12.5 | 3025 |
| NE-CEMBA | 0.103 | 0.091 | 0.170 | 12 | 2879 |
| CEMBA | 0.113 | 0.100 | 0.173 | 12.5 | 3515 |
| NE-CEMBA-noFB | 0.118 | 0.103 | 0.214 | 13.5 | 2879 |
| *All 2,000 genes + CART* | | 0.213 | 0.261 | 2000 | |
| *Best filter: Variance top-48 + CART* | | 0.235 | 0.221 | 48 | |

**What the study shows**

1. **Searching for the panel is what pays.** Every searched panel (12-18 genes) beats one greedy tree on all
   2,000 genes (test error 0.12-0.21 vs 0.26) and every filter baseline, even at 48 genes. The panels keep
   finding textbook markers (PPY, INS, SST, PRSS1 recur across seeds).
2. **Methods do differ** (Friedman test p = 0.008 on F and on test error), but **at equal budget, spending on the
   lower level did not help.** GA-single, which does no lower-level search, has the best validation objective.
   After Holm correction the only significant pairwise result is GA-single beating CEMBA-reach on F (9 of 10
   seeds, p_holm = 0.047). GA-single also beats NE-CEMBA and CEMBA in 8 and 7 of 10 seeds (unadjusted
   p = 0.02 and 0.03; not significant after correction).
3. **The proposed NE-CEMBA does not beat plain CEMBA.** The median F difference is 0.002 (6 wins vs 4 losses,
   p = 0.92), and test errors are the same (0.170 vs 0.173). Of the two links:
   * **link 1** (node-risk-directed local search) shows no benefit; on its own (NE-CEMBA-noFB) it is the worst
     method;
   * **link 2** (gene credit) is the more useful one: inside CEMBA, adding it gives 7 wins in 10 seeds over
     link 1 alone (p = 0.38). Added to GA-single (GA-single-FB), it gives the lowest median test error (0.121
     vs 0.152, better in 8 of 10 seeds), but this is **not significant** (p = 0.19 unadjusted) and its
     validation objective is slightly worse. It is the most promising lead to test with more seeds or folds.
4. **Why the CEMBA family trails:** its panels shrink to 12-13 genes within the first ~5% of the budget and stay
   there (right panel of `convergence.png`), while GA-single keeps about 18 genes and keeps improving. Inherited
   lower populations make each child panel cheap, but they also tie a child to its parent's trees. Nested and
   CODBA run 4x fewer upper generations yet transfer best to the test technologies (lowest test errors after
   GA-single-FB); a fully re-optimised tree per panel may overfit the validation technologies less.
5. **The panels are useful beyond one tree:** a Random Forest on Nested's 15 genes reaches test error 0.23,
   against 0.165 with all 2,000 genes (`panel_classifiers.csv`).

**Caveat on reading the numbers:** test error scores only the 6 cell types with at least 10 cells in the test
technologies, while training error covers all 13 types (rare types are hard). That is why test error can be
lower than training error (`gap_by_depth.png`). One split of technologies and 10 seeds detect only consistent
differences; leave-one-technology-out rotation is the next step (tutorial, section 9).
# Genetics_Lab
