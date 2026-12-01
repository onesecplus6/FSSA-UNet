# FSSA-UNet — Release Package

Code and pretrained weights accompanying the manuscript
**“FSSA-UNet: A Frequency–Spatial Synergistic Adapter for Robust Medical Image Segmentation under Imaging-Sensor Noise”**.

FSSA-UNet keeps a **frozen SAM 2 / Hiera-L encoder** (214 M parameters, with lightweight
adapters injected before every MultiScaleBlock) and replaces the receptive-field block of
every decoder level with the **Frequency–Spatial Synergistic Adapter (FSSA)**. Only
**23.6 M parameters** are trainable (10.0% of the network).

Every released weight contains **only those 23.6 M trainable parameters** (90.3 MB,
374 tensors). The frozen encoder is rebuilt at construction time from the official SAM 2
checkpoint and verified against a SHA-256 fingerprint stored inside each file, so a wrong
`--sam2_checkpoint` fails loudly instead of silently producing wrong predictions.

---

## 1. Contents

```
release/
├── fssa_unet.py           # full model: frozen Hiera + adapters + FSSA decoder
├── decoder.py             # FSSA decoder
├── fssa_module.py         # Frequency–Spatial Synergistic Adapter
├── losses.py              # IoU / BCE / Dice / clDice / Boundary
├── config.py              # Config dataclass + argument builder
├── lean_ckpt.py           # rules for excluding the frozen encoder from checkpoints
├── train_fssa.py          # training entry point
├── predict_fssa.py        # batch inference / evaluation entry point
├── export_pure_weights.py # checkpoint → release-weight exporter
├── sam2/                  # vendored SAM 2 sources (Apache-2.0, Meta) — 29 files, 625 KiB
├── sam2_configs/          # SAM 2 hydra configs — 5 files, 15 KiB
├── requirements.txt
├── LICENSE                # Apache-2.0
├── README.md
└── checkpoints/           # 4 released weights, 90.3 MB each
```

**Why `sam2/` and `sam2_configs/` are bundled.** `sam2/__init__.py` calls
`hydra.initialize_config_module("sam2_configs", version_base="1.2")`, and `build_sam2()`
resolves the architecture through `hydra.compose(config_name="sam2_hiera_l.yaml")`.
Without both directories importable, the model cannot be constructed. They are Meta's
upstream Apache-2.0 sources, **unmodified**.

**Not included:** `sam2_hiera_large.pt` (≈900 MB, official SAM 2 release), datasets,
training logs, and full training checkpoints (which embed optimizer state).

## 2. Environment

Python ≥ 3.9 (tested on 3.11), PyTorch ≥ 2.4, CUDA build matching your driver.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Dependencies were resolved from the actual import graph of this release:
`torch`, `torchvision`, `numpy`, `Pillow`, `hydra-core`, `omegaconf`, `tqdm`.
`wandb` is optional. `opencv-python` / `pycocotools` are needed only by SAM 2 modules that
FSSA-UNet never calls.

## 3. Released weights

| File | Task | Training | Reported result |
|---|---|---|---|
| `fssa_unet_polyp_clean_v1.pth` | polyp (5 datasets) | clean | Kvasir-SEG mDice **0.947** / mIoU **0.905** |
| `fssa_unet_polyp_noise_v1.pth` | polyp (5 datasets) | sensor noise σ~U(0,20) | CVC-300 Dice **0.905** / IoU **0.841** |
| `fssa_unet_drive_v1.pth` | retinal vessels | clean (clDice w=0.4) | DRIVE Dice **0.831** |
| `fssa_unet_isic2018_v1.pth` | skin lesion | clean | ISIC2018 Dice **0.910** / IoU **0.835** |

SHA-256 of the released files:

```
89028dfc30795f41041fa53965382f4b56e62a241884d7a98a0fa715319548bb  fssa_unet_drive_v1.pth
c75cb39a8d0d5402c9655b3bd0f5d258cf0753b82b7b95ba05e71c183f564b12  fssa_unet_isic2018_v1.pth
5bf1a471f5afc4681c38c9f9ffbbee0f4a902cc232933a48ca7aaf9b8ef6e290  fssa_unet_polyp_clean_v1.pth
a69abd652badb9fb02f9fde27c87bbbc5b3d79e488730e48a65233030c94152d  fssa_unet_polyp_noise_v1.pth
```

All four share `stripped_trunk_digest = 83879da0c39f207b…`, i.e. they were all trained
against the same `sam2_hiera_large.pt`.

## 4. Inference and evaluation

### 4.1 Polyp benchmarks

```bash
python predict_fssa.py \
  --sam2_checkpoint /path/to/sam2_hiera_large.pt \
  --fssa_checkpoint checkpoints/fssa_unet_polyp_clean_v1.pth \
  --image_dir /path/to/images --gt_dir /path/to/masks \
  --output_dir out --no_images --summary_only
```

Applies to Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, CVC-300 and ETIS-LaribPolypDB with the
default `--image_size 352`.

### 4.2 DRIVE — the two flags are mandatory

```bash
python predict_fssa.py \
  --sam2_checkpoint /path/to/sam2_hiera_large.pt \
  --fssa_checkpoint checkpoints/fssa_unet_drive_v1.pth \
  --image_dir /path/to/DRIVE/test/images \
  --gt_dir /path/to/DRIVE/test/1st_manual \
  --output_dir out --image_size 608 --no_resize --no_images --summary_only
```

> With the default `--image_size 352` the same weight yields Dice **0.692** instead of
> **0.831**. The model was trained at 608 with padding, not resizing.

### 4.3 ISIC2018

Use the `--image_size 512` the model was trained with.

### 4.4 Sensor-noise robustness sweep

```bash
for S in 0 5 10 15 20 25 30; do
  python predict_fssa.py \
    --sam2_checkpoint /path/to/sam2_hiera_large.pt \
    --fssa_checkpoint checkpoints/fssa_unet_polyp_noise_v1.pth \
    --image_dir /path/to/images --gt_dir /path/to/masks \
    --output_dir out_s$S --no_images --summary_only \
    -add_noise -noise_sigma $S
  mv out_s$S/comparison_losses.tsv result_s$S.tsv   # σ = 0: omit -add_noise
 done
```

`-noise_sigma` uses the **0–255 pixel scale** (`noise = randn * σ / 255`, clipped to
[0,1]). σ = 20 therefore means a peak SNR of about 22.1 dB. `-noise_seed` (default 0)
seeds each image with `seed + index`, so repeated runs are reproducible; pass a negative
value for fresh noise every run.

## 5. Training

```bash
# clean
python train_fssa.py \
  --hiera_path /path/to/sam2_hiera_large.pt \
  --train_image_path /path/to/train/images/ --train_mask_path /path/to/train/masks/ \
  --val_image_path /path/to/val/images/   --val_mask_path /path/to/val/masks/ \
  --save_path runs/clean --num_epochs 50 --batch_size 4 --lr 1e-4 --image_ratio 0.7

# sensor-noise-aware: training set only, sigma ~ U(0, 20), resampled every epoch
python train_fssa.py <same args> --save_path runs/noise -add_noise -noise_sigma 20
```

Useful switches:

| Flag | Meaning |
|---|---|
| `-add_noise` | enable additive Gaussian noise on the **training** set only |
| `-noise_sigma N` | upper bound of the per-sample σ (0–255 scale) |
| `-noise_fixed_sigma` | use σ = N for every sample (needed for “train σ=N / test σ=N”) |
| `-noise_on_val` | also corrupt the validation set (metrics no longer comparable to clean runs) |
| `--image_size` / `--no_resize` | resize, or pad/crop to a fixed size |
| `--image_ratio` / `--subset_mode` | fraction of the training set drawn per epoch |

### Resuming: pure weights vs. full checkpoints

Released weights carry **no optimizer state**. Passing one to `--resume_checkpoint` restores
the model only — optimizer, scheduler and AMP scaler restart and the epoch counter resets:

```
python train_fssa.py ... --resume_checkpoint checkpoints/fssa_unet_polyp_noise_v1.pth
→ Checkpoint has no optimizer_state_dict (pure weights): model restored, optimizer fresh
```

## 6. Exporting your own weights

```bash
# inspect only — prints key composition and sizes without writing
python export_pure_weights.py runs/clean/best_model.pth --dry-run

# export: strips the frozen encoder and optimizer state, verifies the round-trip
python export_pure_weights.py runs/clean/best_model.pth -o my_release.pth \
  --check-model --hiera_path /path/to/sam2_hiera_large.pt

# keep optimizer state so the file stays resumable (≈280 MB instead of 90 MB)
python export_pure_weights.py runs/clean/best_model.pth -o resumable.pth --keep-optimizer
```

The exporter accepts mid-training checkpoints, `best_model.pth`, and legacy multi-GB
checkpoints that still embed the 809 MiB Hiera weights; it recomputes
`stripped_trunk_digest` from the discarded encoder tensors so verification keeps working.

## 7. Known pitfalls

1. **DRIVE needs `--image_size 608 --no_resize`.** Default 352 → Dice 0.692.
2. **Released files contain no pickled `Config` object**, so they can be loaded outside
   this repository (`torch.load` needs no local imports).

## 8. License and attribution

- `sam2/` and `sam2_configs/` — Meta Platforms' SAM 2 sources, Apache-2.0, **unmodified**.
- `fssa_unet.py`, `decoder.py`, `fssa_module.py` and the released decoder weights are
  derived from **SAM2-UNet** (Apache-2.0). **The decoder has been substantially modified:**
  the Receptive Field Block at every decoder level is replaced by the proposed
  Frequency–Spatial Synergistic Adapter (FSSA).
- Keep `LICENSE` and the original copyright notices intact when redistributing.

## 9. 中文速览

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 息肉（Kvasir/CVC-300/ETIS/ClinicDB/ColonDB）
python predict_fssa.py --sam2_checkpoint /path/to/sam2_hiera_large.pt \
  --fssa_checkpoint checkpoints/fssa_unet_polyp_clean_v1.pth \
  --image_dir /path/to/images --gt_dir /path/to/masks \
  --output_dir out --no_images --summary_only

# DRIVE（必须带 608 与 no_resize）
python predict_fssa.py --sam2_checkpoint /path/to/sam2_hiera_large.pt \
  --fssa_checkpoint checkpoints/fssa_unet_drive_v1.pth \
  --image_dir /path/to/DRIVE/test/images --gt_dir /path/to/DRIVE/test/1st_manual \
  --output_dir out --image_size 608 --no_resize --no_images --summary_only
```

- `sam2_hiera_large.pt` 需自行从 SAM 2 官方仓库下载，本包不附带；
- 四份权重各 90.3 MB，仅含 23.6M 可训练参数（冻结的 Hiera 编码器由构建时从官方权重重建并校验指纹）；
- 发行权重不含优化器状态，`--resume_checkpoint` 加载时只恢复模型，优化器重新开始；
- 噪声强度 σ 以 0–255 像素尺度计，σ=20 约对应 22.1 dB 峰值信噪比。
