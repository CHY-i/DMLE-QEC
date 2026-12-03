# Overview

This repository implements differentiable maximum likelihood estimation (dMLE) of noise parameters from quantum error correction syndromes.

For the Willow distance-7 experiment in Fig. 3(c), the [reproduction guide](experiments/willow_d7/README.md) lists the experimental data, the X- and Z-basis fitting commands, and the trained detector error models.

# Quick Start: PlanarNet Optimization

## 1.Initialization

```python
import stim
from src import rep_cir, PlanarNet, get_error_rates
from torch.utils.data import dataset

d=3
r=3
error_prob=0.001
dtype=torch.float64

# Define simulation circuit
circuit = stim.Circuit.generated(code_task="repetition_code:memory",
                                            distance=d,
                                            rounds=r,
                                            after_clifford_depolarization=error_prob,
                                            before_measure_flip_probability=error_prob,
                                            after_reset_flip_probability=error_prob,
                                            )
dem = circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
# Define computational tools
rep = rep_cir(d, r)
rep.reorder(dem)
# Loading error rates from DEM
er = torch.from_numpy(get_error_rates(dem)).to(dtype)
# Draw samples
sampler = dem.compile_sampler(seed=75328)
dets, _, _ = sampler.sample(shots=num_shots)
dataset = TensorDataset(dets)
# Random pertubation
pertub = torch.rand_like(er)
init_er = (er + (2*torch.bernoulli(torch.ones(len(er)).to(torch.float64)/2)-1.)*er*pertub) 

```

## 2.Optimization


```python
import torch
from torch.utils.data import DataLoader

def pl_optimizing(init_er, rep, dataset, dev='cuda:0', 
                           epochs=100, batch_size=100000, mini_batch=10000, lr=0.001):
    
    # Initialize the Planar Network
    planar = PlanarNet(abstract_code=rep, init_priors=init_er, dev=dev)
    planar.to(dev)
    
    # Setup Optimizer and standard DataLoader
    optim = torch.optim.AdamW(planar.parameters(), lr=lr, weight_decay=0.01)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    dtype = init_er.dtype
    nb = int(batch_size / mini_batch)
    
    print(f"Starting optimization on {dev}...")
    
    for epoch in range(1, epochs + 1):
        loss_list = []
        
        for det, in dataloader:
            # Reshape into mini-batches
            det = det.reshape(nb, mini_batch, -1)
            
            optim.zero_grad()
            loss_item = 0
            
            # Process mini-batches to manage memory
            for i in range(nb):
                x = det[i].to(dev).to(dtype)
                
                loss = planar(x) / nb 
                loss.backward()
                
                loss_item += loss.detach().cpu().item()
            
            optim.step()
            loss_list.append(loss_item)
            
        if epoch % 20 == 0:
            import numpy as np
            print(f'Epoch: {epoch} | NLL Loss: {np.mean(loss_list):.4f}')
            
    # Extract final optimized error rates
    opt_er = torch.sigmoid(planar.para)
    print("\nOptimization Complete.")
    
    return opt_er

# Run the optimization
optimized_error_rates = pl_optimizing(
    init_er=init_er, 
    rep=rep, 
    dataset=dataset, 
    epochs=100
)

```

# Quick Start: TensorNetwork Optimization

## 1.Initialization

```python
import stim
from src import TensorNetwork, get_error_rates, PCM
from torch.utils.data import dataset

d=3
r=3
error_prob=0.001

# Define simulation circuit
circuit = stim.Circuit.generated(code_task="surface_code:rotated_memory_z",
                                            distance=d,
                                            rounds=r,
                                            after_clifford_depolarization=error_prob,
                                            before_measure_flip_probability=error_prob,
                                            after_reset_flip_probability=error_prob,
                                            )
dem = circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
# Define computational tools
pcm, l= PCM(dem)
# Loading error rates from DEM
er = torch.from_numpy(get_error_rates(dem)).to(dtype)
# Draw samples
sampler = dem.compile_sampler(seed=75328)
dets, _, _ = sampler.sample(shots=num_shots)
dataset = TensorDataset(dets)
# Random pertubation
pertub = torch.rand_like(er)
init_er = (er + (2*torch.bernoulli(torch.ones(len(er)).to(torch.float64)/2)-1.)*er*pertub) 

```

## 2. Optimization

```python
import torch
from torch.utils.data import DataLoader

def tn_optimizing(dataset, pcm, init_er,
               epochs=100, lr=0.01, batch_size=10000, dev='cuda:0', dtype=torch.float64, nprint=20):

    
    priors_logits = torch.logit(init_er)
    # Define optimizer
    tn = TensorNetwork(pcm=pcm, priors_logits=priors_logits, dtype=dtype, dev=dev)
    tn_contract_path_file = f'path/simulation/d{d}r{r}.pkl'

    # If contraction path not exists
    import os
    if not os.path.exists(tn_contract_path_file):
        path = tn.find_contraction_path(batch_size=10, max_time=120)
        tn.save_path(path, filename=tn_contract_path_file)

    tn.load_path(filename=tn_contract_path_file)

    # Setup Optimizer and standard DataLoader
    optimizer = torch.optim.Adam(tn.parameters(), lr=lr)
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)


    # Training
    for epoch in range(1, epochs+1):
        losses = []
        for j, syndrome_data in enumerate(dataloader):
   
            loss = tn.forward(syndrome_data[0])

            optimizer.zero_grad()
            loss.backward()      
            optimizer.step()

            losses.append(loss.detach().cpu().item())

        if epoch % nprint == 0 or epoch <=20:
            oer = torch.sigmoid(tn.priors_logits.detach().cpu())
            
            print('epoch:', epoch)
            print('loss :', np.array(losses).mean(), 'mre :' {(abs(oer-er)/er).mean()})

    oer = torch.sigmoid(tn.priors_logits.detach().cpu())

    return oer

# Run the optimization
optimized_error_rates = tn_optimizing(
    dataset=dataset, 
    pcm=pcm,
    init_er=init_er,
    epochs=100
)
```

## 3. Contraction order with artensor

The contraction order can also be searched with [artensor](https://github.com/Fanerst/artensor) (greedy start followed by simulated annealing on the contraction tree). artensor is not on PyPI:

```
pip install git+https://github.com/Fanerst/artensor.git
```

Replace the contraction path block in `tn_optimizing` by

```python
    tn_contract_tree_file = f'path/simulation/d{d}r{r}.json'

    # If contraction tree not exists
    import os
    if not os.path.exists(tn_contract_tree_file):
        tree = tn.find_contraction_tree(batch_size=batch_size, trials=8, iters=50)
        tn.save_tree(tree, filename=tn_contract_tree_file)

    tn.load_tree(tn_contract_tree_file)
```

`batch_size` is the number of syndromes per `forward` call; it only enters the cost of the tree, which stays valid for any batch size. The annealing penalizes trees whose largest tensor exceeds `2**sc_target` elements (default `sc_target=30`, batch included), and `find_contraction_tree` returns `None` if the best tree found is still above it; use a smaller batch or a longer search (`trials`, `iters`) in that case. The tree is saved in the same json format as the trees in `path/sycamore`.

The default `iters=50` is enough for distance 3 (a few seconds). Distance 5 needs a longer search: on the network of `path/sycamore/d5_r05.json`, `tn.find_contraction_tree(batch_size=50, iters=600)` takes about 9 minutes on a laptop and reaches the space complexity of the tree stored there.

A test on the distance-3 rotated surface code (exact syndrome probabilities, agreement with the default opt_einsum contraction, and a short optimization):

```
python script/test_tn_order_artensor.py
```

# Patchwise estimation at distance 7

Beyond distance 5 the exact likelihood of the whole code is out of reach. The code below splits a
distance-7 surface code into five overlapping distance-5 patches that share one parameter vector
(`GroupTN` in `src/model.py`), evaluates each patch likelihood exactly, and updates the shared
parameters from the patch gradients. Run all commands below from the repository root.

For the experimental Willow DEMs in Fig. 3(c), start with [the full-round fit below](#fit-the-experimental-willow-d7-dems).

## Layout

- `src/`: tensor-network likelihoods (`TensorNetwork`, and `GroupTN` for the patchwise objective), DEM utilities, and decoders.
- `script/train_d7_*.py`, `script/train_d3_google_dmle.py`, `script/generate_d7_subsample_trees.py`, `script/prepare_google_broadcast_source_round.py`: DEM alignment, temporal processing, and contraction-tree entry points.
- [Willow distance-7 experiment](experiments/willow_d7/README.md) with the fitted [X-basis DEM](experiments/willow_d7/X.dem) and [Z-basis DEM](experiments/willow_d7/Z.dem).
- `path/d7*/`: contraction trees for the five distance-5 patches (see `path/README.md`).
- `tn_eqns/`: tensor equations corresponding to those contraction trees.
- `tools/`: patch-coverage and checkpoint analysis.

Raw experimental data, generated samples, results, logs, and training
checkpoints are not stored in Git.

## Environment

Python 3.11 is recommended. The reference environment uses PyTorch 2.9.1 with
CUDA 13.0. On a compatible Linux GPU machine, install PyTorch from its CUDA
wheel index and then install the remaining dependencies:

```bash
python -m pip install torch==2.9.1+cu130 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Use the corresponding official PyTorch wheel index if the target machine uses
a different CUDA version, and adjust the PyTorch pin in
`requirements.txt` accordingly.

Generating new contraction trees additionally requires Julia and
`OMEinsumContractionOrders.jl`. The production trees needed for the reported
experiments are already included in `path/`.

## Alignment scripts

| File | Purpose |
| --- | --- |
| `generate_d7_subsample_trees.py` | Export five patch equations and optimize their contraction trees. |
| `run_tn.jl` | Julia/TreeSA helper called by the tree generator. |
| `train_willow_d7_dem.py` | Fit the Willow X/Z experimental DEMs on the full `r=10` detector records. |
| `prepare_google_broadcast_source_round.py` | Construct the legacy reduced `r=4` instance. |
| `train_d3_google_dmle.py` | Full-likelihood alignment for the distance-3 Sycamore data. |
| `train_d7_google_subsample.py` | Shared Google-data loader and direct patchwise alignment routine. |
| `train_d7_google_broadcast_tesseract.py` | Legacy reduced-instance alignment, broadcast, and Tesseract evaluation. |
| `train_d7_subsample.py` | Base simulated five-patch alignment routine. |
| `train_d7_fixed_pool_sampling.py` | Fixed-data experiments used to study training-data volume. |
| `train_d7_online_sampling.py` | Online-sampling recovery from a perturbed known DEM. |
| `train_d7r10_tied_fixed_pool.py` | Full-`r=10` temporal-tying validation with a fixed sample pool. |
| `export_dmle_checkpoint_dem.py` | Export fitted probabilities from a full-likelihood checkpoint onto its base DEM. |
| `export_patchdmle_checkpoint_dem.py` | Export a patchwise checkpoint and optionally extend its DEM to more rounds. |

Run a lightweight source check with:

```bash
python -m compileall -q src script
```

## Experimental data

The public datasets are not duplicated in this repository:

- Sycamore surface-code data: [Zenodo 11403595](https://doi.org/10.5281/zenodo.11403595).
- Willow surface-code data: [Zenodo 13273331](https://doi.org/10.5281/zenodo.13273331).
- Willow color-code data: [Zenodo 14238944](https://doi.org/10.5281/zenodo.14238944).

Place the extracted files under `dataset/` or pass their locations explicitly.
The main scripts also recognize:

- `PATCHDMLE_SYCAMORE_DATA`: root of the Sycamore distance-3/5 datasets.
- `PATCHDMLE_WILLOW_DATA`: root containing `d7_at_q6_7/X/r10`.
- `PATCHDMLE_COLOR_DATA`: root containing the color-code `d3X` and `d5X` data.

## Fit the experimental Willow d=7 DEMs

Fig. 3(c) uses separate X- and Z-basis priors fitted to 50,000 experimental
shots per basis at `d7_at_q6_7`, `r=10`. The masked patchwise update contracts
five overlapping distance-5 patches on the full detector records. Bulk error
mechanisms related by a time translation share a parameter.

From the repository root, set the dataset location and run the two fits.

```bash
export PATCHDMLE_WILLOW_DATA=/absolute/path/to/google_105Q_surface_code_d3_d5_d7
python script/train_willow_d7_dem.py --basis X
python script/train_willow_d7_dem.py --basis Z
```

Each command writes `results/willow_d7/<basis>/fitted.dem`.
The [reproduction guide](experiments/willow_d7/README.md) includes the minimal
environment, CPU checks, multi-GPU settings, reference priors and restart commands.

### Reduced-instance example: fit at `r=4`, evaluate at `r=10`

The earlier quickstart demonstrated a reduced X-basis fit. It takes detector
layers 0, 1, 2, 9 and 10 from the `r=10` records, fits a four-round DEM, and
extends its fitted parameters to ten rounds for decoding. The [archived DEM
from this example](experiments/willow_d7/legacy/X_r4_broadcast_r10.dem)
contains that ten-round export. For the X and Z results in Fig. 3(c), we
trained on the complete ten-round detector records using the
[full-round fitting procedure](experiments/willow_d7/README.md).

First point the repository to the extracted Willow dataset and verify the
expected layout:

```bash
export PATCHDMLE_WILLOW_DATA=/absolute/path/to/google_willow
test -f "$PATCHDMLE_WILLOW_DATA/d7_at_q6_7/X/r10/detection_events.b8"
```

Construct the representative instance from the `r=10` records:

```bash
python script/prepare_google_broadcast_source_round.py \
  --data_root="$PATCHDMLE_WILLOW_DATA/d7_at_q6_7" \
  --basis=X \
  --source_round_tag=r10 \
  --target_round_tag=r04 \
  --bulk_layer=2
```

Then optimize the mean five-patch likelihood and broadcast the fitted DEM back
to `r=10`:

```bash
python script/train_d7_google_broadcast_tesseract.py \
  --train_round_root dataset/google_broadcast_source/d7_at_q6_7_bulk2/X/r04 \
  --eval_round_root "$PATCHDMLE_WILLOW_DATA/d7_at_q6_7/X/r10" \
  --path_dir path/d7r4_googleX_subsample \
  --dev cuda:0 \
  --epochs 250 \
  --batch_size 1024 \
  --mini_batch 256 \
  --decode_interval 10
```

Reduce `--mini_batch` if the contraction exceeds available GPU memory; this
does not change the optimizer batch size. The run is written under
`data/google/d7r4_googleX_broadcast_tesseract/<timestamp>/`. The final
`*_final_epoch*.pt` file contains the optimized DEM parameters and complete
training state.

The five required contraction trees are already provided in
`path/d7r4_googleX_subsample/`. No Julia installation is needed unless they are
regenerated.

### Alternative full-round experiment with independent parameters

To fit independent probabilities on the full `r=10` graph, run

```bash
python script/train_d7_google_subsample.py \
  --data_root="$PATCHDMLE_WILLOW_DATA/d7_at_q6_7" \
  --basis=X \
  --round_tag=r10 \
  --path_dir=path/d7r10_googleX_subsample \
  --dev=cuda:0
```

This path uses the five contraction trees in
`path/d7r10_googleX_subsample/` and has higher memory and computation costs
than the representative-`r=4` workflow.

### Temporal parameter tying

In `train_d7r10_tied_fixed_pool.py`, `tied` means that error mechanisms
related by translation across repeated bulk rounds share one trainable
parameter. The five-patch objective is still evaluated on the complete `r=10`
detector sequence, but its 8,137 error probabilities are gathered from the
2,809 parameters of the representative `r=4` DEM. Boundary parameters remain
distinct.

Thus, the three distance-7 configurations differ as follows:

- **Representative `r=4` and broadcast:** optimize the reduced `r=4`
  likelihood, then broadcast the fitted bulk parameters to `r=10`.
- **Direct full `r=10`:** optimize the full-length five-patch objective with
  independently trainable full-DEM parameters.
- **Tied full `r=10`:** optimize the same full-length objective while sharing
  parameters among time-translated bulk mechanisms.

The separate `train_d7r10_tied_fixed_pool.py` script performs this validation on a fixed synthetic sample
pool; `fixed_pool` refers to reuse of that finite training dataset and is
independent of parameter tying.

The fixed-pool and online-sampling recovery experiments are implemented in
`script/train_d7_fixed_pool_sampling.py` and
`script/train_d7_online_sampling.py`.
