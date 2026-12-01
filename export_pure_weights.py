from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from lean_ckpt import (
    DIGEST_FIELD,
    KEYS_FIELD,
    adapter_keys,
    derivable_keys,
    nbytes_of,
    state_digest,
)

STATE_KEYS: Tuple[str, ...] = ("model_state_dict", "state_dict", "model")

TRAIN_FIELDS: Tuple[str, ...] = (
    "optimizer_state_dict",
    "scheduler_state_dict",
    "scaler_state_dict",
    "global_step",
    "early_stopping_counter",
)

META_SCALARS: Tuple[str, ...] = ("epoch", "best_epoch", "best_val_iou", "val_metrics")


def human(n: float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TiB"


def looks_like_state_dict(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    return all(torch.is_tensor(v) for v in obj.values())


def group_of(key: str) -> str:
    if ".prompt_learn." in key:
        return "hiera_adapter"
    if key.startswith("encoder."):
        return "hiera_encoder_frozen"
    if key.startswith("decoder."):
        return "fssa_decoder"
    return "other"


def group_report(sd: Dict[str, torch.Tensor]) -> List[Tuple[str, int, int]]:
    acc: Dict[str, List[int]] = {}
    for k, v in sd.items():
        cur = acc.setdefault(group_of(k), [0, 0])
        cur[0] += 1
        cur[1] += nbytes_of(v)
    return sorted(((g, n, b) for g, (n, b) in acc.items()), key=lambda t: -t[1])


def is_legacy_layout(keys) -> bool:
    has_adapter = any(".prompt_learn." in k for k in keys)
    has_legacy = any(
        k.startswith("encoder.blocks.") and ".block." not in k for k in keys
    )
    return (not has_adapter) and has_legacy


def json_safe(obj: Any) -> Optional[Any]:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    try:
        return json_safe(vars(obj))
    except TypeError:
        return None


def load_checkpoint(path: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], str]:
    size = os.path.getsize(path)
    print(f"[load] {path}")
    print(f"       {human(size)}" + ("   <-- large file, needs several GiB of RAM" if size > 2 ** 31 else ""))

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")

    if looks_like_state_dict(obj):
        print("       wrapper: bare state_dict (no outer fields)")
        return obj, {}, "<bare>"

    if not isinstance(obj, dict):
        raise TypeError(f"Unrecognized checkpoint type: {type(obj).__name__}")

    for key in STATE_KEYS:
        sd = obj.get(key)
        if looks_like_state_dict(sd):
            rest = {k: v for k, v in obj.items() if k != key}
            print(f"       wrapper: weights under '{key}'; other outer fields = {sorted(rest)}")
            return sd, rest, key

    raise KeyError(
        f"No weight field found in {path} (tried {STATE_KEYS}); "
        f"actual top-level keys = {sorted(obj.keys())[:12]}"
    )


def build_output(
    src_path: str,
    src_sd: Dict[str, torch.Tensor],
    src_meta: Dict[str, Any],
    keep_encoder: bool,
    dtype: str,
    keep_digest: bool,
    keep_optimizer: bool,
    keep_config: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    trainable = adapter_keys(src_sd.keys())
    droppable = sorted(derivable_keys(src_sd.keys(), trainable))
    legacy = is_legacy_layout(src_sd.keys())

    if keep_encoder:
        out_sd = dict(src_sd)
        dropped: List[str] = []
    else:
        dropped = droppable
        dropped_set = set(dropped)
        out_sd = {k: v for k, v in src_sd.items() if k not in dropped_set}

    if dtype == "fp16":
        out_sd = {
            k: (v.half() if v.is_floating_point() else v) for k, v in out_sd.items()
        }

    digest: Optional[str] = None
    digest_note = ""
    if not keep_digest:
        digest_note = "omitted as requested by --no-digest"
    elif src_meta.get(DIGEST_FIELD):
        digest = src_meta[DIGEST_FIELD]
        digest_note = "reused the digest recorded in the source file"
    elif legacy:
        digest_note = "legacy layout without Adapter keys; the digest cannot match a freshly built model, so it is omitted"
    elif droppable:
        digest = state_digest({k: src_sd[k] for k in droppable})
        digest_note = "recomputed from the frozen encoder weights in the source file"
    else:
        digest_note = "the source file is already stripped and has no digest, nothing to recompute from"

    payload: Dict[str, Any] = {"model_state_dict": out_sd}
    if digest:
        payload[DIGEST_FIELD] = digest
        payload[KEYS_FIELD] = len(dropped) if dropped else int(src_meta.get(KEYS_FIELD) or 0)

    meta: Dict[str, Any] = {}
    for k in META_SCALARS:
        if k in src_meta:
            safe = json_safe(src_meta[k])
            if safe is not None:
                meta[k] = safe
    if keep_config and "config" in src_meta:
        cfg = json_safe(src_meta["config"])
        if cfg is None:
            print("       [warn] config could not be converted to plain types, dropped")
        else:
            meta["config"] = cfg
    if meta:
        payload["export_meta"] = meta

    if keep_optimizer:
        for k in TRAIN_FIELDS:
            if k in src_meta:
                payload[k] = src_meta[k]

    payload["export_source"] = os.path.abspath(src_path)
    payload["export_dtype"] = dtype
    payload["export_layout"] = "legacy-no-adapter" if legacy else "adapter"

    stats = {
        "dropped": len(dropped),
        "dropped_bytes": sum(nbytes_of(src_sd[k]) for k in dropped),
        "src_bytes": os.path.getsize(src_path),
        "digest": digest,
        "digest_note": digest_note,
        "legacy": legacy,
        "train_fields_dropped": [] if keep_optimizer else [k for k in TRAIN_FIELDS if k in src_meta],
    }
    return payload, stats


def extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    if looks_like_state_dict(obj):
        return obj
    if isinstance(obj, dict):
        for key in STATE_KEYS:
            if looks_like_state_dict(obj.get(key)):
                return obj[key]
    raise KeyError("weight field not found on read-back")


def verify_roundtrip(out_path: str, expected: Dict[str, torch.Tensor], fp16: bool) -> None:
    back = torch.load(out_path, map_location="cpu", weights_only=False)
    sd = extract_state_dict(back)

    if set(sd) != set(expected):
        miss = sorted(set(expected) - set(sd))[:5]
        extra = sorted(set(sd) - set(expected))[:5]
        raise RuntimeError(f"Read-back key set mismatch: missing {miss} / extra {extra}")

    bad: List[str] = []
    for k, a in expected.items():
        b = sd[k]
        if tuple(a.shape) != tuple(b.shape):
            raise RuntimeError(f"Shape mismatch: {k} {tuple(a.shape)} vs {tuple(b.shape)}")
        ok = torch.equal(a.float(), b.float()) if fp16 else torch.equal(a, b)
        if not ok:
            bad.append(k)
    if bad:
        raise RuntimeError(f"{len(bad)} key(s) differ in value, first few: {bad[:5]}")

    digest = back.get(DIGEST_FIELD) if isinstance(back, dict) else None
    print(f"[verify] read-back OK: {len(sd)} keys identical bit for bit"
          + (f", digest {digest[:16]}..." if digest else ", no digest"))


def check_with_model(out_path: str, hiera_path: str, model_cfg: str, use_adapter: bool) -> None:
    print("[model] building FSSAUNet for a load check (needs the sam2 environment)")
    from fssa_unet import FSSAUNet

    model = FSSAUNet(
        checkpoint_path=hiera_path,
        model_cfg=model_cfg,
        use_adapter=use_adapter,
    )

    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    sd = extract_state_dict(ckpt)

    current = model.state_dict()
    missing = set(current) - set(sd)
    unexpected = set(sd) - set(current)
    derivable = model.derivable_keys()
    bad_missing = missing - derivable

    print(f"        missing keys {len(missing)} (reproducible frozen encoder among them: {len(missing) - len(bad_missing)})")
    print(f"        unexpected keys {len(unexpected)}")
    if unexpected:
        print(f"        [warn] sample unexpected keys: {sorted(unexpected)[:6]}")
    if bad_missing:
        raise RuntimeError(f"Missing non-reproducible keys, cannot load: {sorted(bad_missing)[:6]}")

    model.load_state_dict(sd)

    digest = ckpt.get(DIGEST_FIELD) if isinstance(ckpt, dict) else None
    if digest:
        model.verify_derivable(digest, where=os.path.basename(out_path))
        print("        digest check passed: frozen encoder matches the SAM2 pretrained weights")
    else:
        print("        [note] no digest, skipping the pretrained weight consistency check")

    n_tr = sum(p.numel() for p in model.get_trainable_params())
    print(f"[model] loaded successfully; trainable parameters {n_tr:,} ({n_tr / 1e6:.1f} M)")


def export_one(args, src: str, out_path: str) -> None:
    print("\n" + "=" * 72)
    print(f"source : {src}")
    print(f"target : {out_path}")
    print("=" * 72)

    src_sd, src_meta, _ = load_checkpoint(src)

    print("       source weight composition:")
    for g, n, b in group_report(src_sd):
        print(f"         {g:22s} {n:5d} keys  {human(b):>10s}")

    payload, st = build_output(
        src_path=src,
        src_sd=src_sd,
        src_meta=src_meta,
        keep_encoder=args.keep_encoder,
        dtype=args.dtype,
        keep_digest=not args.no_digest,
        keep_optimizer=args.keep_optimizer,
        keep_config=args.keep_config,
    )

    print("       output composition:")
    for g, n, b in group_report(payload["model_state_dict"]):
        print(f"         {g:22s} {n:5d} keys  {human(b):>10s}")
    print(f"       dropped frozen encoder {st['dropped']} keys / {human(st['dropped_bytes'])}")
    if st["train_fields_dropped"]:
        print(f"       dropped training state {st['train_fields_dropped']}")
    print(f"       digest         {'-' if not st['digest'] else st['digest'][:16] + '...'}"
          f" ({st['digest_note']})")
    if st["legacy"]:
        print("       [warn] legacy layout without Adapter keys: the loader falls back to a model without Adapter")
    if args.dtype == "fp16":
        print("       [warn] fp16: about half the size but loses numeric precision, recommended only for release snapshots")

    if args.dry_run:
        print("\n[dry-run] nothing written to disk.\n")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(out_path) and not args.overwrite:
        raise FileExistsError(f"{out_path} already exists; pass --overwrite to replace it")

    tmp = out_path + ".tmp"
    try:
        torch.save(payload, tmp)
        verify_roundtrip(tmp, payload["model_state_dict"], fp16=(args.dtype == "fp16"))
        os.replace(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    out_size = os.path.getsize(out_path)
    ratio = out_size / st["src_bytes"] * 100 if st["src_bytes"] else 0.0
    print(f"[done] {out_path}")
    print(f"       {human(out_size)} (source {human(st['src_bytes'])}, {ratio:.1f}%)")

    if args.check_model:
        check_with_model(
            out_path=out_path,
            hiera_path=args.hiera_path,
            model_cfg=args.model_cfg,
            use_adapter=not args.no_adapter,
        )

    print("\n       usable directly like this:")
    print(
        "         python predict_fssa.py "
        f"--sam2_checkpoint {args.hiera_path or 'checkpoints/sam2_hiera_large.pt'} "
        f"--fssa_checkpoint {out_path} "
        "--image_dir data/Polyp/test/images --gt_dir data/Polyp/test/masks "
        "--output_dir data/test_predictions --no_images --summary_only"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export FSSA-UNet pure weights (ready for direct inference calls)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("inputs", nargs="+",
                    help="Input checkpoint (wildcards allowed, expanded inside the script)")
    ap.add_argument("-o", "--output", help="Output file path when there is a single input")
    ap.add_argument("--out-dir", help="Output directory when there are multiple inputs (file names reuse the source stem)")
    ap.add_argument("--keep-encoder", action="store_true",
                    help="Keep the frozen Hiera encoder weights (self-contained large file, for offline delivery only)")
    ap.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32",
                    help="Weight precision (fp16 roughly halves the size; converted back to fp32 on load); default fp32")
    ap.add_argument("--no-digest", action="store_true",
                    help="Do not write stripped_trunk_digest (downstream then skips the pretrained weight check)")
    ap.add_argument("--keep-optimizer", action="store_true",
                    help="Keep optimizer/scheduler/scaler (resumable, but no longer pure weights)")
    ap.add_argument("--keep-config", action="store_true",
                    help="Embed the training config as a plain dict (negligible size)")
    ap.add_argument("--check-model", action="store_true",
                    help="Build FSSAUNet and actually load the export afterwards (needs the sam2 environment)")
    ap.add_argument("--hiera_path", default=None, help="SAM2 pretrained weights (used by --check-model)")
    ap.add_argument("--model_cfg", default="sam2_hiera_l.yaml")
    ap.add_argument("--no-adapter", action="store_true",
                    help="Disable the Hiera Adapter during --check-model")
    ap.add_argument("--dry-run", action="store_true", help="Analyze only, write nothing to disk")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite an existing output")
    args = ap.parse_args()

    inputs: List[str] = []
    for p in args.inputs:
        hits = sorted(glob.glob(p))
        inputs.extend(hits if hits else [p])
    for p in inputs:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Input does not exist: {p}")

    if len(inputs) == 1:
        out_path = args.output or (
            os.path.join(args.out_dir, os.path.basename(inputs[0])) if args.out_dir else None
        )
        if not out_path:
            if args.dry_run:
                out_path = os.path.join("release", os.path.basename(inputs[0]))
            else:
                raise SystemExit("A single input needs -o/--output or --out-dir")
        if args.check_model and not args.hiera_path:
            raise SystemExit("--check-model needs --hiera_path")
        export_one(args, inputs[0], out_path)
    else:
        if not args.out_dir:
            raise SystemExit(f"Multiple inputs ({len(inputs)}) need --out-dir")
        if args.output:
            raise SystemExit("Do not use -o with multiple inputs, use --out-dir")
        if args.check_model:
            print("[warn] batch mode skips --check-model (only meaningful for a single file)")
            args.check_model = False
        for p in inputs:
            export_one(args, p, os.path.join(args.out_dir, os.path.basename(p)))

    print("\nAll done.")

if __name__ == "__main__":
    main()
