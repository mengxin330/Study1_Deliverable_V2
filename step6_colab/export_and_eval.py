"""Export the delays from a freshly trained run, and measure accuracy with them.

Two jobs, one script:

  export  pull `layers.7.recurrent_delays` out of best.pth into final_delays.npz
          (same format `experiments/train.py` writes: one key per recurrent layer,
          named `layer0`, or `layer7` etc. depending on how many there are)
  eval    rebuild the model, load best.pth, replay sigma exactly as train.py
          does, and run the SHD test split

Nothing is re-implemented: `load_dataset`, `trainer.test` and the sigma replay are
the same calls `experiments/train.py::run_seed` makes at the end of a run.

Usage on Colab, from /content/DelRec:

    python /content/Study1_Deliverable_V2/step6_colab/export_and_eval.py \
        --run /content/exp_full

    # skip the export if final_delays.npz is already there
    python .../export_and_eval.py --run /content/exp_full --skip-export

    # also measure with a placement's realised delays
    python .../export_and_eval.py --run /content/exp_full \
        --placement /content/Study1_Deliverable_V2/step6_colab/results/placement_k3_absorb_mix_cap16.npz
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

K_DEFAULT = 3


def build_argparser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="/content/DelRec")
    p.add_argument("--run", required=True, help="the run directory holding best.pth")
    p.add_argument("--ckpt", default="best.pth")
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--placement", default=None,
                   help="npz with assign/absorbed/hstar/picked; if given, a second "
                        "accuracy is measured with those realised delays")
    p.add_argument("--k", type=int, default=K_DEFAULT)
    p.add_argument("--sigma", type=float, default=None,
                   help="override sigma instead of replaying the schedule")
    return p


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def export_delays(run_dir: Path, ckpt_name: str) -> dict:
    """Write final_delays.npz next to the checkpoint, in train.py's own format."""
    import numpy as np
    import torch

    ckpt_path = run_dir / ckpt_name
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

    snap = {}
    for key, val in sd.items():
        if key.endswith(".recurrent_delays"):
            layer_idx = key.split(".")[1]
            snap[f"layer{layer_idx}"] = val.numpy()

    if not snap:
        raise SystemExit(f"no *recurrent_delays in {ckpt_path}")

    dst = run_dir / "final_delays.npz"
    np.savez(dst, **snap)
    for k, v in snap.items():
        print(f"  exported {k}: shape {v.shape}  min {v.min():.4f}  "
              f"max {v.max():.4f}  mean {v.mean():.4f}")
    print(f"  wrote {dst}")
    return snap


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #
def main() -> int:
    args = build_argparser().parse_args()

    repo = Path(args.repo)
    run_dir = Path(args.run)
    if not (repo / "src" / "delrec").is_dir():
        sys.exit(f"not a DelRec checkout: {repo}")
    if not (run_dir / args.ckpt).is_file():
        sys.exit(f"checkpoint missing: {run_dir / args.ckpt}")

    sys.path[:0] = [str(repo), str(repo / "src")]

    import numpy as np
    import torch
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything

    cfg_mod = importlib.import_module("configs.perf_SHD")
    trainer = importlib.import_module("delrec.training.shd")
    zoo = importlib.import_module("delrec.networks_shd")

    print(f"=== run: {run_dir} ===")

    # ---- export ---------------------------------------------------------
    if args.skip_export:
        print("  [export skipped]")
    else:
        print("  exporting delays ...")
        export_delays(run_dir, args.ckpt)

    # ---- config ---------------------------------------------------------
    config = cfg_mod.Config()
    config.seed = args.seed
    config.results_dir = str(run_dir)
    seed_everything(seed=config.seed, is_cuda=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device={device}  time_step={config.time_step} "
          f"left_pad={config.left_padding} batch={config.batch_size} "
          f"fixed_T={getattr(config, 'fixed_T', 'MISSING')}")

    _, _, test_loader = load_dataset(config)
    print(f"  test batches: {len(test_loader)}")

    # ---- model ----------------------------------------------------------
    model = zoo.SNN_synaptic_recurrent_delays(config).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ck = torch.load(run_dir / args.ckpt, map_location=device, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    inc = model.load_state_dict(state, strict=False)
    if inc.missing_keys or inc.unexpected_keys:
        print(f"  !! missing={inc.missing_keys} unexpected={inc.unexpected_keys}")
    print(f"  params={n_par:,}  loaded {args.ckpt} epoch={ck.get('epoch')} "
          f"val_acc={ck.get('acc'):.4f}")

    layer = None
    for m in model.modules():
        if isinstance(m, axonal_recdel):
            layer = m
    if layer is None:
        sys.exit("no recurrent-delay layer")

    # ---- sigma ----------------------------------------------------------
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

    if args.sigma is not None:
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.sigma = float(args.sigma)
                m.use_sig_p = False
        print(f"  sigma OVERRIDDEN to {args.sigma}")

    # ---- accuracy with the checkpoint's own delays ----------------------
    base_d = layer.recurrent_delays.detach().clone()
    print(f"  delays: min {float(base_d.min()):.4f} max {float(base_d.max()):.4f} "
          f"mean {float(base_d.mean()):.4f}  "
          f"distinct rounded {len(torch.unique(base_d.round()))}")

    model.eval()
    acc0, loss0 = trainer.test(test_loader, model, int(ck.get("epoch", 0)),
                               device, config)
    print()
    print("=" * 66)
    print(f"ACCURACY (checkpoint delays)  acc={acc0:.4f}%  loss={loss0:.4f}")
    if tr.is_file():
        import pandas as pd
        v = pd.read_csv(run_dir / "val_res.csv", index_col=0)
        last_val = float(v.iloc[0, -1])
        print(f"           last val_res.csv   acc={last_val:.4f}%  "
              f"(delta {acc0 - last_val:+.4f})")
    print("=" * 66)

    out = {"run": str(run_dir), "ckpt": args.ckpt, "device": str(device),
           "params": int(n_par), "sigma": sig, "n_epochs": n_epochs,
           "acc_checkpoint": float(acc0), "loss_checkpoint": float(loss0)}

    # ---- optional: realised delays --------------------------------------
    if args.placement:
        z = np.load(args.placement)
        if "absorbed" not in z.files:
            sys.exit(f"{args.placement} has no 'absorbed'; not a placement file")
        absorbed = z["absorbed"]
        hs = z["hstar"]
        picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
        touch = absorbed & picked

        if "delays" in z.files:
            pl_delays = z["delays"]
            if not np.allclose(np.round(base_d.cpu().numpy(), 4),
                               np.round(pl_delays, 4)):
                print("  WARNING: this placement was computed on a different delay "
                      "matrix; the realised-delay number would not be meaningful")
                print(f"    max abs diff = "
                      f"{float(np.abs(np.round(base_d.cpu().numpy(),4) - np.round(pl_delays,4)).max())}")

        d_new = base_d.clone()
        idx = torch.as_tensor(touch, device=base_d.device)
        tgt = torch.as_tensor(args.k * hs, dtype=base_d.dtype,
                              device=base_d.device)
        d_new[idx] = tgt[idx]
        print(f"\n  placement: absorbed {int(absorbed.sum()):,}, "
              f"shifted +1 {int(touch.sum()):,}, "
              f"max delay {float(base_d.max()):.2f} -> {float(d_new.max()):.2f}")
        with torch.no_grad():
            layer.recurrent_delays.copy_(d_new)

        model.eval()
        acc1, loss1 = trainer.test(test_loader, model, int(ck.get("epoch", 0)),
                                   device, config)
        print()
        print("=" * 66)
        print(f"ACCURACY (realised delays)    acc={acc1:.4f}%  loss={loss1:.4f}")
        print(f"          change              {acc1 - acc0:+.4f} points")
        print("=" * 66)
        out.update({"placement": str(args.placement),
                    "n_absorbed": int(absorbed.sum()),
                    "n_shifted": int(touch.sum()),
                    "acc_realised": float(acc1), "loss_realised": float(loss1),
                    "delta_realised": float(acc1 - acc0)})

    dst = run_dir / "export_and_eval.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
