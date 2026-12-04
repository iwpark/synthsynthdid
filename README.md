# SynthSynthDiD: learning synthetic difference-in-differences weights with attention

CS230 final project code. NumPy/SciPy only (pandas for Prop 99, matplotlib for figures).
The models are small and fully specified, so we implemented them directly in NumPy with
analytically derived gradients (checked against finite differences); this was simple to write and runs on our own machines.

## Files

| File | What it does |
|---|---|
| `sim.py` | Simulated factor-model panels with selection on trends; regimes `standard`, `high_noise`, `nonlinear` |
| `config.py` | Dataset sizes, seeds, and the eight mixed (N0, T0) training shapes |
| `baselines.py` | DiD, synthetic control, SDID (batched simplex solver), ridge augmented SC (with or without unit fixed effects), metrics |
| `synctwin_np.py` | Simplified SyncTwin fit to each panel (batched over panels); gradient check in `__main__` |
| `tune_synctwin.py` | Chooses SyncTwin's size / training length on validation panels -> `results/synctwin_tuning_*.json` |
| `check_baselines.py` | Solver vs. SciPy SLSQP check and quick baseline numbers |
| `neural_sdid_np.py` | Milestone model: GRU fingerprints + distance-kernel weights, fixed T0 |
| `neural_attn_np.py` | **Final model (Attn-SDID)**: pairwise GRU encoder, donor self-attention, cross-attention unit weights, attention time weights; gradient check in `__main__` |
| `train_neural.py` | Trains a milestone model (`--seed`, `--mu`) |
| `train_attn.py` | Trains an attention model (`--variant time/pair/full`, `--multi`, `--seed`, `--hidden`, `--mu`) |
| `methods.py` | One interface for all estimators; loads trained seeds from `runs/` |
| `evaluate.py` | Main simulation table and ablations -> `results/main.json` |
| `exp_prop99.py` | Prop 99 estimates, placebo-in-space, backdating, weights -> `results/prop99.json` |
| `exp_coverage.py` | Placebo confidence-interval coverage -> `results/coverage.json` |
| `exp_speed.py` | Runtime benchmark (run alone, one thread) -> `results/speed.json` |
| `exp_checks.py` | Paired tests vs augmented SC, ASCM fixed-effects sensitivity, paired Prop 99 placebo comparisons -> `results/checks.json` |
| `exp_sweeps.py` | One-at-a-time simulation sweeps (appendix) -> `results/sweeps.json` |
| `make_figures.py`, `make_arch.py` | Figures in `figures/` |
| `make_tables.py` | LaTeX tables and number macros in `tables/` (every number in the report comes from here) |


`runs/` holds every trained checkpoint (`.npz`) with its training history (`.json`), `logs/`
the training logs, `results/` the JSON outputs (`milestone_results.json` is the milestone
table), and `data/california_prop99.csv` the Prop 99 panel from the synthdid R package
(https://github.com/synth-inference/synthdid, `data/california_prop99.csv`).

## Varied post-period study (T1 ~ U{3..15})

Training and validation panels each get their own post-period length T1, drawn uniformly
from 3..15 (range fixed before any results). The eight (N0, T0) shapes are crossed with T1, so the
groups are (N0, T0, T1); each minibatch comes from one group, and each panel's loss is averaged over
its own T1. The report compares (a) the mixed-shape model trained on T1 = 12 only with (b) the same
model trained on varied T1; (b) has the lower validation loss and is the main model.

`train_attn.py --horizon` also supports horizon-conditioned time weights,
theta_j = a_j + b_j log(T1) (parameter `theta_b`). That variant was trained
(`runs/attn-full-multi-t1-hc_seed*`), but it is not part of the reported study and no experiment
script loads it; the outputs from an earlier pass that used it as the main model are kept in
`results_t1_cmain_archive/`, `tables_t1_cmain_archive/` and `figures_t1_cmain_archive/`.

| File | What it does |
|---|---|
| `config.py` | `train_val_multi_t1()`, `test_set_varied_t1()`; output folders `results_t1/`, `tables_t1/`, `figures_t1/` |
| `select_variant.py` | Picks (a) or (b) on validation loss only -> `results_t1/selection.json`; `methods.MAIN` follows it |
| `exp_varied_t1.py` | SDID vs (a) and (b) on a varied-T1 test set -> `results_t1/varied_t1.json` |

The original `results/`, `tables/` and `figures/` are not modified. `results_t1/coverage.json` and
`results_t1/sweeps.json` started as copies of the originals; only SDID (as a reproduction check)
and the main model were re-run into them.

```bash
export OMP_NUM_THREADS=1
python neural_attn_np.py                 # gradient checks, T1 = 4 and 9
for s in 0 1 2; do
  python train_attn.py --variant full --multi --vary-t1 --seed $s            # (b)
done
python select_variant.py
cp results/coverage.json results/sweeps.json results_t1/
python evaluate.py; python exp_varied_t1.py
python exp_prop99.py data/california_prop99.csv; python exp_checks.py
python exp_coverage.py 500 "Attn-SDID (varied T1)" SDID
python exp_sweeps.py 1000 "Attn-SDID (varied T1)" SDID
python exp_speed.py                      # alone on the machine
python make_tables.py && python make_figures.py && python make_arch.py
```

## Reproduce (original results)

```bash
export OMP_NUM_THREADS=1
python neural_attn_np.py                 # gradient checks, expect < 1e-6
python check_baselines.py                # solver checks
python synctwin_np.py                    # SyncTwin gradient check
python tune_synctwin.py 8 25 50 100 300 600; python tune_synctwin.py 16 25 50 100 300 600
# milestone models (already in runs/)
for s in 0 1 2; do python train_neural.py --seed $s --mu 0; done
# attention models: ablations at the Prop 99 shape, then the main mixed-shape model
for s in 0 1 2; do
  for v in time pair full; do python train_attn.py --variant $v --seed $s; done
  python train_attn.py --variant full --multi --seed $s
done
python train_attn.py --variant full --hidden 8 --seed 0
python train_attn.py --variant full --hidden 32 --seed 0
python train_attn.py --variant full --mu 0.5 --seed 0
# experiments
python evaluate.py
python exp_prop99.py data/california_prop99.csv
python exp_coverage.py 500
python exp_sweeps.py 1000
python exp_checks.py
python exp_speed.py                      # run with nothing else on the machine
python make_tables.py && python make_figures.py && python make_arch.py
```

Each training run takes about 7 minutes on one CPU core. All experiments together take about
three hours on 2 cores; most of it is SyncTwin in the coverage study (one network per placebo panel).
`exp_coverage.py` and `exp_sweeps.py` accept method names to re-run only those methods and merge them
into the existing results file. With the checkpoints in `runs/`, you can skip training and run only the
experiment lines.
