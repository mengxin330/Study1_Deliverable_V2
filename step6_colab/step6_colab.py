"""Study 2, Step 6 — run this on Colab (GPU), not on a CPU-only box.

Why Colab
---------
The checkpoint's recorded accuracy (84.30 %) was produced on GPU, and the local
CPU environment reproduces everything in the pipeline except the number: model
signature (239,124 params, layer-by-layer match), config, sigma replay, weights,
loader and collate all check out, yet `trainer.test` returns ~38 %.  SNNs emit on
a threshold crossing, so a different floating-point accumulation order cascades
into a different spike pattern.  Run where the checkpoint was trained.

What it measures
----------------
    pass 1   the checkpoint's own delays           -> must reproduce final_test.json
    pass 2   Study 2's realised delays             -> the accuracy cost of the shift

Only 36 connections change in pass 2: those are the `r == 2` ones the placement
matched, whose delay becomes 3*H = d + 1 (one time step late, no buffer needed).
The other 4,126 absorbed connections keep d unchanged, because 3*H == d for them.

Usage (after the environment setup in the notebook)
    %cd /content/DelRec
    python /content/Study1_Deliverable_V2/step6_colab/step6_colab.py
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

K = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/content/DelRec")
    ap.add_argument("--deliverable", default="/content/Study1_Deliverable_V2")
    ap.add_argument("--run", default="delay_T100",
                    choices=["delay_T50", "delay_T100", "delay_T140"])
    ap.add_argument("--ckpt", default="best.pth")
    ap.add_argument("--placement",
                    default="placement_k3_absorb_mix_cap16",
                    help="npz stem inside step6_colab/results/")
    ap.add_argument("--sigma", type=float, default=None,
                    help="override sigma; default replays the training schedule")
    ap.add_argument("--round", action="store_true",
                    help="round recurrent_delays to integers before measuring")
    ap.add_argument("--skip-orig", action="store_true")
    a = ap.parse_args()

    repo = Path(a.repo)
    deliv = Path(a.deliverable)
    run_dir = deliv / "checkpoints" / a.run
    res_dir = deliv / "step6_colab" / "results"

    if not (repo / "src" / "delrec").is_dir():
        sys.exit(f"not a DelRec checkout: {repo}")
    if not (run_dir / a.ckpt).is_file():
        sys.exit(f"checkpoint missing: {run_dir / a.ckpt}")

    sys.path[:0] = [str(repo), str(repo / "src")]

    import numpy as np
    import torch
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything

    cfg_mod = importlib.import_module("configs.perf_SHD")
    trainer = importlib.import_module("delrec.training.shd")
    zoo = importlib.import_module("delrec.networks_shd")

    config = cfg_mod.Config()
    config.seed = 1111
    config.results_dir = str(run_dir)
    seed_everything(seed=config.seed, is_cuda=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 6  run={a.run}  device={device} ===")
    if device.type != "cuda":
        print("!! WARNING: no GPU detected. The recorded accuracy was produced on GPU;")
        print("!! on CPU this script has been observed to return ~38 % instead of 84 %.")
    print(f"  time_step={config.time_step}  left_pad={config.left_padding}  "
          f"right_pad={config.right_padding}")
    print(f"  batch_size={config.batch_size}  hidden={config.hidden_layers}  "
          f"tau={config.tau}  bn={config.use_batch_norm}")
    print(f"  fixed_T={getattr(config, 'fixed_T', 'MISSING')}")

    # ---- data ------------------------------------------------------------
    _, _, test_loader = load_dataset(config)
    print(f"  test batches: {len(test_loader)}")

    # ---- model -----------------------------------------------------------
    model = zoo.SNN_synaptic_recurrent_delays(config).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params: {n_par:,}   (the training log says 239,124)")

    ckpt = torch.load(run_dir / a.ckpt, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(f"  !! missing={incompatible.missing_keys}")
        print(f"  !! unexpected={incompatible.unexpected_keys}")
    print(f"  loaded {a.ckpt}: epoch={ckpt.get('epoch')}  val_acc={ckpt.get('acc'):.4f}")

    # ---- sigma replay (train.py L186-188, one call per epoch) ------------
    n_epochs = config.epochs
    tr = run_dir / "train_res.csv"
    if tr.is_file():
        header = tr.read_text(encoding="utf-8").splitlines()[0]
        n_epochs = max(1, len([c for c in header.split(",")[1:] if c.strip()]))
    config.epochs = n_epochs
    for e in range(n_epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)
    sig = [round(float(m.sigma), 6) for m in model.modules()
           if isinstance(m, axonal_recdel)]
    print(f"  sigma replayed over {n_epochs} epochs -> {sig}")

    if a.sigma is not None:
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.sigma = float(a.sigma)
                m.use_sig_p = False
        print(f"  sigma OVERRIDDEN to {a.sigma}")

    if a.round:
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    fr = (m.recurrent_delays - m.recurrent_delays.round()).abs()
                    m.recurrent_delays.copy_(m.recurrent_delays.round())
                    print(f"  rounded delays (max fractional part {float(fr.max()):.4f})")

    # ---- pass 1: the checkpoint's own delays ------------------------------
    recorded = None
    ft = run_dir / "final_test.json"
    if ft.is_file():
        recorded = json.loads(ft.read_text(encoding="utf-8")).get("acc")

    out = {"run": a.run, "ckpt": a.ckpt, "device": str(device),
           "sigma": sig, "n_epochs": n_epochs, "params": int(n_par),
           "recorded_acc": recorded}

    if a.skip_orig:
        acc_orig = None
        print("\n  [pass 1 skipped]")
    else:
        model.eval()
        acc_orig, loss_orig = trainer.test(test_loader, model,
                                           int(ckpt.get("epoch", 0)), device, config)
        print()
        print("=" * 64)
        print(f"PASS 1  checkpoint delays      acc={acc_orig:.4f}   loss={loss_orig:.4f}")
        if recorded is not None:
            print(f"        final_test.json        acc={recorded:.4f}")
            print(f"        delta                  {acc_orig - recorded:+.4f}")
        print("=" * 64)
        out.update({"acc_orig": float(acc_orig), "loss_orig": float(loss_orig)})
        if recorded is not None:
            out["delta_vs_recorded"] = float(acc_orig - recorded)

    # ---- pass 2: realised delays -----------------------------------------
    nzp = res_dir / f"{a.placement}.npz"
    if not nzp.is_file():
        sys.exit(f"placement missing: {nzp}")

    z = np.load(nzp)
    hs, absorbed = z["hstar"], z["absorbed"]
    picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
    touch = absorbed & picked

    layer = None
    for m in model.modules():
        if isinstance(m, axonal_recdel):
            layer = m
    if layer is None:
        sys.exit("no recurrent-delay layer")

    base = layer.recurrent_delays.detach().clone()
    d_new = base.clone()
    idx = torch.as_tensor(touch, device=base.device)
    tgt = torch.as_tensor(K * hs, dtype=base.dtype, device=base.device)
    d_new[idx] = tgt[idx]

    print(f"\n  placement {a.placement}")
    print(f"    absorbed connections : {int(absorbed.sum()):,}")
    print(f"    of which shifted +1  : {int(touch.sum()):,}  (r=2, 3H = d+1)")
    print(f"    unchanged absorbed   : {int((absorbed & ~picked).sum()):,}  (r=0, 3H = d)")
    print(f"    base max delay {float(base.max()):.2f} -> realised {float(d_new.max()):.2f}")

    with torch.no_grad():
        layer.recurrent_delays.copy_(d_new)

    model.eval()
    acc_new, loss_new = trainer.test(test_loader, model,
                                     int(ckpt.get("epoch", 0)), device, config)
    print()
    print("=" * 64)
    print(f"PASS 2  realised delays        acc={acc_new:.4f}   loss={loss_new:.4f}")
    if acc_orig is not None:
        print(f"        change vs pass 1       {acc_new - acc_orig:+.4f} points")
        print(f"        tolerance              {1.0:.1f} point -> "
              f"{'PASS' if abs(acc_new - acc_orig) <= 1.0 else 'FAIL'}")
    if recorded is not None:
        print(f"        change vs recorded     {acc_new - recorded:+.4f} points")
    print("=" * 64)

    out.update({"acc_realised": float(acc_new), "loss_realised": float(loss_new),
                "n_absorbed": int(absorbed.sum()), "n_shifted": int(touch.sum()),
                "placement": a.placement})
    if acc_orig is not None:
        out["delta_vs_orig"] = float(acc_new - acc_orig)
        out["within_tolerance"] = bool(abs(acc_new - acc_orig) <= 1.0)

    dst = deliv / "step6_colab" / f"step6_result_{a.run}.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
