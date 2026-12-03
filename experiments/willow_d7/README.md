# Fitting the Willow distance-7 experimental DEM

The X and Z experiments each use 50,000 complete `r=10` syndrome records from
Willow at `d7_at_q6_7`. Five overlapping distance-5 patches share temporally
tied DEM parameters. The historical masked update propagates the gradient of a
mechanism through its fully contained patch occurrences. Initialization uses the
mean SI1000 probability across each group of translated mechanisms. The fitted
probabilities are exported on the corresponding correlated-matching SI1000
template, preserving detector numbering, logical targets and `^` separators.

## Install and locate the data

Run from the repository root. On the reference Linux GPU environment with
Python 3.11 and CUDA 13.0, install the fitting dependencies with

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install stim==1.15.0 numpy==2.2.6 scipy==1.17.0 networkx==3.6.1 ldpc==2.4.1 pymatching==2.3.1 opt_einsum==3.4.0
```

Extract the Willow surface-code dataset and point the variable at the directory
containing `d7_at_q6_7`. The five contraction trees for each basis ship in this
repository. [Willow dataset on Zenodo](https://doi.org/10.5281/zenodo.13273331)

```bash
export PATCHDMLE_WILLOW_DATA=/absolute/path/to/google_105Q_surface_code_d3_d5_d7
```

For each of `d7_at_q6_7/{X,Z}/r10/` the fit reads `detection_events.b8`,
`circuit_ideal.stim`, `circuit_noisy_si1000.stim` and
`decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem`.
The verification command also reads `obs_flips_actual.b8`. Input and tree
SHA-256 checks are part of the entry point. [Configuration and checksums](reference.json)

## Check the archived priors on CPU

```bash
python script/train_willow_d7_dem.py --basis X --verify-reference
python script/train_willow_d7_dem.py --basis Z --verify-reference
```

| Basis | Full DEM mechanisms | Shared probabilities | Correlated matching errors on the 50,000 calibration shots |
|---|---:|---:|---:|
| [X](X.dem) | 8,137 | 2,809 | 942 |
| [Z](Z.dem) | 8,135 | 2,807 | 749 |

These counts check the `r=10` export on the calibration data. Fig. 3(c) uses
separate long-round experimental records to estimate the per-round logical error rate.

## Refit from experimental syndromes

The historical jobs were configured for 100 epochs. The reproduction command
replays the fit up to the checkpoint corresponding to each archived prior.
The configuration records its provenance separately for X and Z.

The reference runs used five H200 GPUs, float64, Adam with learning rate 0.03
over the reported fit, and batches of 1,024. Each pass uses all 50,000 shots.
The last optimizer update in each pass uses the remaining 848 shots.

```bash
python script/train_willow_d7_dem.py --basis X --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4
python script/train_willow_d7_dem.py --basis Z --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4
```

On one GPU, omit `--devices`. Start with `--smoke` to run one complete masked
Adam update on a real shot. Adjust `--microbatch` to control memory per
contraction. GPU scheduling and microbatch size can change floating-point
accumulation order. Compare a new fit using the commands below.

```bash
python script/train_willow_d7_dem.py --basis X --verify-dem results/willow_d7/X/fitted.dem
python script/train_willow_d7_dem.py --basis Z --verify-dem results/willow_d7/Z/fitted.dem
```

The comparison reports probability RMSE against the archived prior and the
error count on the same shots. To continue an interrupted fit, repeat its
original command with `--resume`. The checkpoint preserves the logits, Adam
state and shuffle-generator state after each completed pass.
