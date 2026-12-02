# T-REX GNNs

This was a project to investigate the expressivity of different graph neural network architectures for the prediction of properties of transition metal complexes (HOMO, LUMO, HOMO–LUMO gap and dipole moment). Molecules are encoded as T-REX graphs, and a ladder of increasingly expressive architectures is compared on three questions: can they distinguish cis/trans coordination isomers (expressivity), how does their inductive bias affect accuracy and sample efficiency, and how does information propagate with network depth.

## Install

GPU used with CUDA 12.4

```bash
micromamba create -f environment.yml  # or:  conda env create -f environment.yml
micromamba activate lfgnn
```

## Dataset

```bash
splits/<target>/{train,val,test}.jsonl    # target: dipole, gap, homo, lumo
splits/isomer_sets_COORDINATION_ISOMER.csv # cis/trans isomer pairs (used by notebook 1)
```

## Notebooks

| notebook | what it shows |
|----------|---------------|
| `0_architectures_trex_notation.ipynb` | T-REX graph for each architecture rung |
| `1_expressivity.ipynb` | can each rung separate cis/trans isomers? |
| `2_1_inductive_bias_tests.ipynb` | trains the ladder + sample-efficiency sweep  |
| `2_2_inductive_bias_analysis.ipynb` | analysis of the full inductive-bias run |
| `3_1_information_propagation.ipynb` | depth vs. signal propagation  |
| `3_2_information_propagation_analysis.ipynb` | analysis of the full propagation run |


```bash
python 2_1_inductive_bias_train.py            # generates runs/exp2/results.pkl
python 3_1_information_propagation_train.py   # generates runs/exp3/results.pkl
```
