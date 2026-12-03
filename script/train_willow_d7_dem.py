"""Fit the Willow d=7 prior to full r=10 experimental detector records."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import stim
import torch
from pymatching import Matching
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.train_d7_google_broadcast_tesseract import error_instructions, error_support_key
from script.train_d7r10_tied_fixed_pool import (
    DTYPE, TiedGroupTN, build_tied_parameterization, train_data_parallel_batch,
)
from src import get_error_rates, subsample_d5_pcms_from_circuit, update_dem

REFERENCE = ROOT / "experiments/willow_d7"
SI1000 = "decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem"


def check_file(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def setup(root, basis, record):
    round_dir = root / "d7_at_q6_7" / basis / "r10"
    for name, digest in record["input_sha256"].items():
        if name != "obs_flips_actual.b8":
            check_file(round_dir / name, digest)
    tree_dir = ROOT / record["tree_dir"]
    for name, digest in record["tree_sha256"].items():
        check_file(tree_dir / name, digest)
    ideal = stim.Circuit.from_file(round_dir / "circuit_ideal.stim")
    noisy = stim.Circuit.from_file(round_dir / "circuit_noisy_si1000.stim")
    full = noisy.detector_error_model(decompose_errors=False, flatten_loops=True)
    template = stim.DetectorErrorModel.from_file(round_dir / SI1000)
    groups = build_tied_parameterization(full)["full_to_group"]
    # The TN uses a non-decomposed DEM. Keep the archived decoder's '^'
    # separators and row order when gathering the fitted probabilities.
    full_keys = [error_support_key(row) for row in error_instructions(full)]
    decoder_keys = [error_support_key(row) for row in error_instructions(template)]
    support = set(full_keys)
    if (len(full_keys) != len(support) or len(support) != record["mechanisms"]
            or len(decoder_keys) != len(support) or set(decoder_keys) != support):
        raise ValueError("Training and decoder DEM supports do not match one to one")
    by_support = dict(zip(full_keys, groups))
    decoder_groups = np.array([by_support[key] for key in decoder_keys])
    counts = np.bincount(decoder_groups)
    if len(counts) != record["groups"] or not np.all(np.isin(counts, [1, 7])):
        raise ValueError(f"Unexpected {basis} parameter map")
    initial = np.bincount(decoder_groups, weights=get_error_rates(template)) / counts
    shots = stim.read_shot_data_file(path=round_dir / "detection_events.b8",
                                     format="b8", num_detectors=full.num_detectors)
    if shots.shape != (50_000, 480):
        raise ValueError(f"Unexpected {basis} detector record shape {shots.shape}")
    return round_dir, ideal, full, template, groups, decoder_groups, initial, shots


def verify_dem(dem, template, round_dir, shots, record):
    # Compare DEM structure in decoder order, including separators and L0.
    reference = stim.DetectorErrorModel.from_file(REFERENCE / record["reference"])
    probs = get_error_rates(dem)
    if dem != update_dem(template, probs):
        raise ValueError("DEM does not preserve the SI1000 decoder template")
    labels = round_dir / "obs_flips_actual.b8"
    check_file(labels, record["input_sha256"][labels.name])
    actual = stim.read_shot_data_file(path=labels, format="b8", num_observables=1)
    matcher = Matching.from_detector_error_model(dem, enable_correlations=True)
    predicted = matcher.decode_batch(shots, enable_correlations=True)
    wrong = np.count_nonzero(predicted != actual)
    delta = probs - get_error_rates(reference)
    print(f"r10 correlated matching: {wrong}/{len(actual)} wrong "
          f"(reference {record['correlated_matching_wrong']}/{len(actual)}); "
          f"probability RMSE vs reference: {np.sqrt(np.mean(delta ** 2)):.8g}")
    return wrong


def fit(args, output, record, ideal, full, template, groups, decoder_groups, initial, shots):
    devices = [item.strip() for item in args.devices.split(",")]
    if not all(devices) or len(set(devices)) != len(devices):
        raise ValueError("Specify distinct GPU devices")
    torch.manual_seed(75328)
    np.random.seed(75328)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    pcms, dets, errors, masks = subsample_d5_pcms_from_circuit(
        ideal, full, return_edge_masks=True)
    models = [TiedGroupTN(
        d=7, r=10, sub_pcms=pcms, sub_dets=dets, sub_errors=errors,
        init_priors=torch.from_numpy(initial), full_to_group=groups, dtype=DTYPE,
        dev=device, devices=[device], path_dir=str(ROOT / record["tree_dir"]),
        parallel_subs=False, manual_sync_grads=False, sub_full_masks=masks,
        stop_grad_partial=True, partial_only_grad=False,
    ) for device in devices]
    # The historical cosine schedule holds 0.03 through epoch 20; both
    # reported endpoints fall within this constant phase.
    master = models[0]
    optimizer = torch.optim.Adam([master.priors_logits], lr=0.03)
    generator = torch.Generator().manual_seed(75332)
    loader = DataLoader(TensorDataset(torch.from_numpy(shots)), shuffle=True,
                        generator=generator, batch_size=1 if args.smoke else 1024)
    checkpoint = output / "last.pt"
    start = 0
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["basis"] != args.basis or args.smoke:
            raise ValueError("Resume requires a full-epoch checkpoint for this basis")
        start = state["epoch"]
        if not 0 <= start <= record["reference_epoch"]:
            raise ValueError(f"Unexpected checkpoint epoch {start}")
        for model in models:
            with torch.no_grad():
                model.priors_logits.copy_(state["logits"])
        optimizer.load_state_dict(state["adam"])
        generator.set_state(state["shuffle_state"])
    elif checkpoint.exists():
        raise FileExistsError(f"{checkpoint} exists; use --resume or a fresh --output")

    for epoch in range(start + 1, record["reference_epoch"] + 1):
        # Five H200 replicas used dynamic chunk assignment in the original runs.
        if args.microbatch is not None:
            micro = [args.microbatch] * len(devices)
        elif len(devices) == 5 and args.basis == "X":
            micro = [18, 20, 13, 20, 20] if epoch <= 2 else [18, 21, 21, 21, 21]
        elif len(devices) == 5:
            micro = [32] * 5
        else:
            micro = [1] * len(devices)
        total_loss = 0.0
        for step, (batch,) in enumerate(loader, 1):
            loss, _ = train_data_parallel_batch(models, optimizer, batch, micro, "dynamic")
            if not np.isfinite(loss) or not torch.isfinite(master.priors_logits).all():
                raise FloatingPointError(f"Non-finite fit at epoch {epoch}, update {step}")
            total_loss += len(batch) * loss
            print(f"epoch {epoch} update {step}/{len(loader)} loss {loss:.9f}", flush=True)
            if args.smoke:
                smoke_dem = output / "one_update.dem"
                update_dem(template, master.shared_probabilities()[decoder_groups]).to_file(smoke_dem)
                print(f"Wrote {smoke_dem}")
                return
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(epoch=epoch, basis=args.basis, logits=master.priors_logits.detach().cpu(),
                        adam=optimizer.state_dict(), shuffle_state=generator.get_state()), tmp)
        tmp.replace(checkpoint)
        print(f"epoch {epoch}: mean patch loss {total_loss / len(shots):.9f}", flush=True)
    dem_path = output / "fitted.dem"
    temp_dem = dem_path.with_suffix(".tmp")
    update_dem(template, master.shared_probabilities()[decoder_groups]).to_file(temp_dem)
    temp_dem.replace(dem_path)
    print(f"Wrote {dem_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", required=True, choices=("X", "Z"))
    parser.add_argument("--data-root", type=Path, default=os.environ.get("PATCHDMLE_WILLOW_DATA"),
                        help="Extracted Willow directory containing d7_at_q6_7")
    parser.add_argument("--devices", default="cuda:0", help="Comma-separated GPU devices")
    parser.add_argument("--microbatch", type=int, help="Shots per replica contraction")
    parser.add_argument("--output", type=Path, help="Directory for fitted.dem and restart state")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-reference", action="store_true", help="Check the archived DEM on CPU")
    mode.add_argument("--verify-dem", type=Path, help="Compare a fitted DEM with the archived result")
    mode.add_argument("--smoke", action="store_true", help="Fit one shuffled shot on one device")
    mode.add_argument("--resume", action="store_true", help="Continue from the last completed epoch")
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("set PATCHDMLE_WILLOW_DATA or pass --data-root")
    if args.microbatch is not None and args.microbatch <= 0:
        parser.error("--microbatch must be positive")
    if args.smoke and "," in args.devices:
        parser.error("--smoke uses a single device")
    record = json.loads((REFERENCE / "reference.json").read_text())[args.basis]
    round_dir, ideal, full, template, groups, decoder_groups, initial, shots = setup(
        args.data_root, args.basis, record)
    if args.verify_reference or args.verify_dem:
        original = REFERENCE / record["reference"]
        check_file(original, record["reference_sha256"])
        dem = stim.DetectorErrorModel.from_file(args.verify_dem or original)
        wrong = verify_dem(dem, template, round_dir, shots, record)
        if args.verify_reference and wrong != record["correlated_matching_wrong"]:
            raise ValueError("Historical correlated-matching error count differs")
    else:
        output = args.output or ROOT / "results/willow_d7" / args.basis
        if args.smoke:
            output = output / "smoke"
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".fit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(args, output, record, ideal, full, template, groups, decoder_groups, initial, shots)


if __name__ == "__main__":
    main()
