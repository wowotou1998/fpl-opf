# [ACM e-Energy 2026] Unsupervised Learning for AC Optimal Power Flow with Fast Physics-Aware Layer
The official code for our paper "Unsupervised Learning for AC Optimal Power Flow with Fast Physics-Aware Layer". [DOI](https://doi.org/10.1145/3744255.3811718)

This repository implements learning-based methods for AC Optimal Power Flow, including three categories of code:

- `baseline_fpl_opf.py`: Main method FPL-OPF (K-Decopuling) / FPL-OPF (NR) / DeepLDE
- `baseline_primal_dual.py`: Primal-dual baseline
- `baseline_DC3.py`: DC3 baseline




## Environment

Recommended to use the provided requirements.txt:

```bash
conda create -n fpl-opf python=3.12
conda activate fpl-opf
pip install -r requirements.txt
```

Core dependencies:

- Python 3.12
- PyTorch
- NumPy
- SciPy
- OmegaConf
- matplotlib
- pypower

## Data Preparation
- The power grid case files (.m files) are located in the folder `datasets/power_cases/`.
- You need to run `datasets/generate_guaranteed_acopf_samples.m` in Matlab (Need License) or Octave (Open Source) to obtain the raw training data.
- Then you need to run `datasets/make_dataset.py` to build the training data.
  - `datasets/acopf57_dataset.dat`
  - `datasets/acopf89_dataset.dat`
  - `datasets/acopf118_dataset.dat`
  - `datasets/acopf300_dataset.dat`


## Execute Methods


### Primal Dual method
  ```bash
  python baseline_primal_dual.py --power_grid 118
  ```
### DC3 method
  ```bash
  python baseline_DC3.py --power_grid 118 --complete_mode DC3
  ```
### FPL-OPF / DeepLDE
- DeepLDE method
  ```bash
  python baseline_fpl_opf.py --power_grid 118 --complete_mode DeepLDE_$max_iters$
  ```
  e.g.
    ```bash
  python baseline_fpl_opf.py --power_grid 118 --complete_mode DeepLDE_18
  ```

- FPL-OPF (NR) method
  ```bash
  python baseline_fpl_opf.py --power_grid 118 --complete_mode PQ_NR_$max_iters$
  ```
  e.g.
    ```bash
  python baseline_fpl_opf.py --power_grid 118 --complete_mode PQ_NR_17
  ```
- FPL-OPF (K-decoupling) method
  ```bash
  python baseline_fpl_opf.py --power_grid 118 --complete_mode PQ_MS_$max_guide_iters$_$max_refine_iters$
  ```
  e.g.
    ```bash
  python baseline_fpl_opf.py --power_grid 118 --complete_mode PQ_MS_8_4
  ```

Notes:

- `--power_grid` determines which `dc3_gnn_case{case}_conf.yaml` is loaded.
- `--complete_mode` is set via environment variable `COMPLETE_PARTIAL_MODE`.
- We only need to define the max iters in the guide phase of `PQ_NR_$max_iters$`, since this method will only have one Newton-Raphson step by default.

More Examples:

```bash
python baseline_fpl_opf.py --power_grid 57 --complete_mode DeepLDE_50
python baseline_fpl_opf.py --power_grid 89 --complete_mode PQ_MS_8_8
python baseline_fpl_opf.py --power_grid 118 --complete_mode PQ_MS_8_4
```

## Configuration Files

Each case uses a YAML config file, e.g.:

- `dc3_gnn_case57_conf.yaml`
- `dc3_gnn_case89_conf.yaml`
- `dc3_gnn_case118_conf.yaml`
- `dc3_gnn_case500_conf.yaml`

Common config options:

- `batchSize`
- `lr`
- `hiddenSize`
- `outer_epoch`
- `inner_epoch`
- `warm_up_epoch`
- `init_rho`
- `init_s`
- `lambda`
- `mu`
- `n_ineq`

## Output Results

Main training scripts output to:

```text
results/case{power_grid}_{date}/{mode}/
```

or:

```text
results/case{power_grid}_{date}/primal_dual/
```

Typical output files:

- `args.dict`: experiment config
- `stats.dict`: training/testing stats
- `solver_net.dict`: model parameters

`stats.dict` typically contains:

- `train_time`
- `test_time`
- `test_loss`
- `test_obj_cost_dist_rate`
- `test_eq_max`
- `test_ineq_max`



### Large-Scale Case Experiments
Large-scale case experiments, e.g., PGLib 500-bus, can be conducted only by FPL-OPF (K-decoupling) method. Other methods will raise Out Of Memory issues.

You can run the following bash to run the large-scale case experiments:
  ```bash
  python baseline_fpl_opf.py --power_grid 500 --complete_mode PQ_MS_10_8
  ```
# Citation

```
@inproceedings{fplopf,
author = {Zhang, Jiebao and Yan, Haoyu and Sheng, Zhichao and Yu, Hongwen and Ye, Shuang and Wang, Haoyu and Shi, Ye},
title = {Unsupervised Learning for AC Optimal Power Flow with Fast Physics-Aware Layer},
year = {2026},
url = {https://doi.org/10.1145/3744255.3811718},
doi = {10.1145/3744255.3811718},
booktitle = {Proceedings of the 17th ACM International Conference on Future and Sustainable Energy Systems},
pages = {504–520},
numpages = {17},
series = {E-Energy '26}
}
```









