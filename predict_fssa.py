import argparse
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

from fssa_unet import FSSAUNet


def pad_or_crop_image(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w == size and h == size:
        return img

    right = min(w, size)
    bottom = min(h, size)
    if w > size or h > size:
        img = img.crop((0, 0, right, bottom))

    if img.width < size or img.height < size:
        if img.mode == "RGB":
            fill = (0, 0, 0)
        else:
            fill = 0
        canvas = Image.new(img.mode, (size, size), fill)
        canvas.paste(img, (0, 0))
        img = canvas

    return img


def add_gaussian_noise(x: torch.Tensor, sigma: float,
                       generator: torch.Generator = None) -> torch.Tensor:
    if sigma is None or sigma <= 0:
        return x
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype) * (sigma / 255.0)
    return torch.clamp(x + noise, 0.0, 1.0)


def denormalize_to_uint8(x: torch.Tensor, mean, std) -> np.ndarray:
    mean_t = torch.as_tensor(mean, dtype=x.dtype).view(-1, 1, 1)
    std_t = torch.as_tensor(std, dtype=x.dtype).view(-1, 1, 1)
    img = (x.detach().cpu() * std_t + mean_t).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


class InferenceDataset(Dataset):
    def __init__(self, image_dir: str, size: int, extensions: list,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 no_resize: bool = False,
                 add_noise: bool = False, noise_sigma: float = 10.0,
                 noise_seed: int = 0):
        self.size = size
        self.mean = mean
        self.std = std
        self.no_resize = no_resize
        self.add_noise = add_noise
        self.noise_sigma = noise_sigma
        self.noise_seed = noise_seed

        valid_exts = tuple("." + e for e in extensions)
        self.images = []
        for f in sorted(os.listdir(image_dir)):
            if f.lower().endswith(valid_exts):
                self.images.append(os.path.join(image_dir, f))

        if len(self.images) == 0:
            raise FileNotFoundError(
                f"No images found in {image_dir} with extensions {extensions}"
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        if self.no_resize:
            image = pad_or_crop_image(image, self.size)
        else:
            image = image.resize(
                (self.size, self.size), Image.Resampling.BILINEAR
            )
        x = TF.to_tensor(image)
        if self.add_noise:
            if self.noise_seed is not None and self.noise_seed >= 0:
                generator = torch.Generator()
                generator.manual_seed(int(self.noise_seed) + int(idx))
            else:
                generator = None
            x = add_gaussian_noise(x, self.noise_sigma, generator=generator)
        x = TF.normalize(x, mean=self.mean, std=self.std)
        return x


def parse_extensions(s: str):
    exts = [e.strip().lstrip('.').lower() for e in s.replace(' ', ',').split(',')]
    exts = [e for e in exts if e]
    if not exts:
        raise ValueError(f"Invalid extensions: {s}")
    return exts


def resolve_device(device_arg: str):
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but no CUDA GPU is available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_fssa_unet(sam2_checkpoint: str, fssa_checkpoint: str,
                   model_cfg: str, device: torch.device,
                   use_adapter: bool = True):
    print(f"[1/3] Loading FSSA-UNet checkpoint metadata: {fssa_checkpoint}")
    ckpt = torch.load(fssa_checkpoint, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    if use_adapter and not any("prompt_learn" in k for k in state_dict):
        print("[WARNING] Checkpoint has no Hiera Adapter keys; "
              "loading without adapters (--use_adapter will be ignored).")
        use_adapter = False

    print(f"[2/3] Building FSSA-UNet with SAM2 checkpoint: {sam2_checkpoint} "
          f"(use_adapter={use_adapter})")
    model = FSSAUNet(
        checkpoint_path=sam2_checkpoint,
        model_cfg=model_cfg,
        use_adapter=use_adapter,
    )

    print(f"[3/3] Loading FSSA-UNet weights...")
    model.load_state_dict(state_dict, strict=True)

    trunk_digest = ckpt.get("stripped_trunk_digest") if isinstance(ckpt, dict) else None
    if trunk_digest:
        model.verify_derivable(trunk_digest, where=fssa_checkpoint)
        print(f"     Frozen Hiera encoder verified against SAM2 pretrained "
              f"(digest {trunk_digest[:16]}...)")
    else:
        print("     [note] checkpoint has no stripped_trunk_digest recorded, "
              "skipping pretrained weight consistency check")

    model.to(device)
    model.eval()
    print(f"     Model loaded on {device}")
    return model


def find_gt_map(gt_dir: str, extensions: list):
    valid_exts = tuple("." + e for e in extensions)
    gt_map = {}
    for f in sorted(os.listdir(gt_dir)):
        if f.lower().endswith(valid_exts):
            stem = os.path.splitext(f)[0]
            gt_map[stem] = os.path.join(gt_dir, f)
    return gt_map


def binary_cross_entropy(prob: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    prob = np.clip(prob, eps, 1.0 - eps)
    bce = -np.mean(
        target * np.log(prob) + (1.0 - target) * np.log(1.0 - prob)
    )
    return float(bce)


def main():
    parser = argparse.ArgumentParser(
        description="FSSA-UNet batch inference for binary segmentation"
    )

    parser.add_argument("--sam2_checkpoint", "--hiera_path", dest="sam2_checkpoint",
                        required=True,
                        help="Path to the SAM2 pretrained weights, e.g. checkpoints/sam2_hiera_large.pt")
    parser.add_argument("--fssa_checkpoint", "--checkpoint", dest="fssa_checkpoint",
                        required=True,
                        help="Path to the trained FSSA-UNet weights, e.g. checkpoints/fssa_unet/best_model.pth")
    parser.add_argument("--model_cfg", type=str, default="sam2_hiera_l.yaml",
                        help="SAM2 model config file name, default sam2_hiera_l.yaml")
    parser.add_argument("--use_adapter", action="store_true", default=True,
                        help="Enable the Hiera Adapter (PEFT) at build time; True by default for new checkpoints")
    parser.add_argument("--no_adapter", action="store_true", default=False,
                        help="Disable the Hiera Adapter, for loading legacy checkpoints that have none")

    parser.add_argument("--image_dir", type=str, required=True,
                        help="Folder of images to run inference on")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Folder to save results into")
    parser.add_argument("--extensions", type=str,
                        default=".jpg,.jpeg,.png,.bmp,.tif,.tiff",
                        help="Supported file extensions, comma separated, e.g. .jpg,.png")

    parser.add_argument("--gt_dir", type=str, default="",
                        help="Folder of ground-truth masks; passing it enables comparison mode (forces save_size=model)")
    parser.add_argument("--gt_extensions", type=str,
                        default=".png,.jpg,.jpeg,.bmp,.tif,.tiff",
                        help="Ground-truth mask extensions, comma separated, common image formats by default")

    parser.add_argument("--image_size", type=int, default=352,
                        help="Model input size, must match training, default 352")
    parser.add_argument("--no_resize", action="store_true", default=False,
                        help="No resizing; edges smaller than image_size are zero-padded on the right/bottom, larger ones are cropped from the top-left")
    parser.add_argument("--batch_size", type=int, default=20,
                        help="Batch size, default 20")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader worker count, 0 is recommended on Windows")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Inference device, default auto (GPU when available, otherwise CPU)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Binarization threshold, default 0.5")
    parser.add_argument("--save_size", type=str, default="original",
                        choices=["original", "model"],
                        help="Size of the saved masks: original=restore the source image size, model=keep the model output size")
    parser.add_argument("--save_prob", action="store_true",
                        help="Also save probability maps (8-bit grayscale PNG, 0-255)")
    parser.add_argument("--no_images", action="store_true",
                        help="Do not save predicted masks / comparison images / probability maps / noisy images; with --gt_dir only comparison_losses.tsv is written")
    parser.add_argument("--summary_only", action="store_true",
                        help="Write only the mean metrics to comparison_losses.tsv instead of per-image metrics (requires --gt_dir)")

    parser.add_argument("-add_noise", "--add_noise", dest="add_noise",
                        action="store_true", default=False,
                        help="Add Gaussian noise to the inputs before inference (default sigma=10, see -noise_sigma)")
    parser.add_argument("-noise_sigma", "--noise_sigma", dest="noise_sigma",
                        type=float, default=10.0,
                        help="Gaussian noise sigma (0-255 pixel scale), default 10; only applies with -add_noise")
    parser.add_argument("-noise_seed", "--noise_seed", dest="noise_seed",
                        type=int, default=0,
                        help="Noise RNG seed, default 0 (per image = seed + index, reproducible); negative = random every time")
    parser.add_argument("-save_noisy_image", "--save_noisy_image",
                        dest="save_noisy_image", action="store_true", default=False,
                        help="Save the noisy image actually fed to the model as <stem>_noisy.png"
                             " (model input size image_size x image_size, unaffected by --save_size; requires -add_noise)")

    args = parser.parse_args()

    if args.noise_sigma < 0:
        raise ValueError("-noise_sigma must be >= 0")
    if args.add_noise and args.noise_sigma == 0:
        print("[INFO] -add_noise set but -noise_sigma=0: no noise is actually added")
    if not args.add_noise and args.save_noisy_image:
        print("[INFO] -save_noisy_image requires -add_noise, ignored")
        args.save_noisy_image = False
    if args.no_images and args.save_noisy_image:
        print("[INFO] --no_images enabled: noisy images are not saved")
        args.save_noisy_image = False

    if not os.path.isdir(args.image_dir):
        raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
    if not os.path.isfile(args.sam2_checkpoint):
        raise FileNotFoundError(f"SAM2 checkpoint not found: {args.sam2_checkpoint}")
    if not os.path.isfile(args.fssa_checkpoint):
        raise FileNotFoundError(f"FSSA-UNet checkpoint not found: {args.fssa_checkpoint}")
    if args.threshold < 0 or args.threshold > 1:
        raise ValueError("--threshold must be in [0, 1]")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.summary_only and not args.gt_dir:
        raise ValueError("--summary_only requires --gt_dir")

    extensions = parse_extensions(args.extensions)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.gt_dir:
        if not os.path.isdir(args.gt_dir):
            raise FileNotFoundError(f"GT directory not found: {args.gt_dir}")
        if args.save_size != "model":
            print("[INFO] --gt_dir provided: force --save_size=model for comparison")
        args.save_size = "model"

    gt_map = {}
    if args.gt_dir:
        gt_extensions = parse_extensions(args.gt_extensions)
        gt_map = find_gt_map(args.gt_dir, gt_extensions)
        if not gt_map:
            raise FileNotFoundError(
                f"No GT masks found in {args.gt_dir} with extensions {gt_extensions}"
            )
        print(f"GT dir: {args.gt_dir} ({len(gt_map)} masks)")

    device = resolve_device(args.device)
    print(f"Device: {device}")

    model = load_fssa_unet(
        sam2_checkpoint=args.sam2_checkpoint,
        fssa_checkpoint=args.fssa_checkpoint,
        model_cfg=args.model_cfg,
        device=device,
        use_adapter=args.use_adapter and not args.no_adapter,
    )

    dataset = InferenceDataset(
        image_dir=args.image_dir,
        size=args.image_size,
        extensions=extensions,
        no_resize=args.no_resize,
        add_noise=args.add_noise,
        noise_sigma=args.noise_sigma,
        noise_seed=args.noise_seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(f"Image count: {len(dataset)}")
    print(f"Output dir : {args.output_dir}")
    print(f"Threshold  : {args.threshold}")
    if args.add_noise:
        seed_desc = ("random" if args.noise_seed is not None and args.noise_seed < 0
                     else str(args.noise_seed))
        print(f"Noise      : gaussian sigma={args.noise_sigma} (0-255 scale), seed={seed_desc}")
        if args.save_noisy_image:
            print("             noisy images -> <stem>_noisy.png")
    if args.gt_dir:
        print("Mode       : comparison (prediction vs GT)")

    total = len(dataset)
    done = 0
    errors = []
    missing_gt = []
    metrics_rows = []

    for batch_idx, images in enumerate(loader):
        images = images.to(device, non_blocking=True)

        with torch.no_grad():
            logits = model(images)
            probs = torch.sigmoid(logits)

        masks = (probs > args.threshold).float()

        for i in range(images.size(0)):
            global_idx = batch_idx * args.batch_size + i
            if global_idx >= total:
                break

            image_path = dataset.images[global_idx]
            stem = os.path.splitext(os.path.basename(image_path))[0]

            try:
                if args.add_noise and args.save_noisy_image:
                    noisy_np = denormalize_to_uint8(
                        images[i], dataset.mean, dataset.std
                    )
                    Image.fromarray(noisy_np, mode="RGB").save(
                        os.path.join(args.output_dir, f"{stem}_noisy.png")
                    )

                pred_bin = (masks[i].squeeze().cpu().numpy() > 0.5).astype(np.uint8)

                if args.gt_dir:
                    gt_path = gt_map.get(stem)
                    if gt_path is None:
                        missing_gt.append(image_path)
                        print(f"Missing GT: {image_path} -> skipped")
                        continue

                    gt_img = Image.open(gt_path).convert("L")
                    if args.no_resize:
                        gt_img = pad_or_crop_image(gt_img, args.image_size)
                    else:
                        gt_img = gt_img.resize(
                            (args.image_size, args.image_size),
                            Image.Resampling.NEAREST,
                        )
                    gt_np = np.array(gt_img)
                    gt_bin = (gt_np > 127.5).astype(np.uint8)

                    smooth = 1e-6
                    inter = np.logical_and(pred_bin, gt_bin).sum()
                    union = np.logical_or(pred_bin, gt_bin).sum()
                    iou = (inter + smooth) / (union + smooth)
                    dice = (2.0 * inter + smooth) / (
                        pred_bin.sum() + gt_bin.sum() + smooth
                    )
                    prob_np = probs[i].squeeze().cpu().numpy().astype(np.float64)
                    bce = binary_cross_entropy(prob_np, gt_bin.astype(np.float64))
                    metrics_rows.append((
                        os.path.basename(image_path),
                        iou,
                        dice,
                        bce,
                    ))

                    if not args.no_images:
                        h, w = pred_bin.shape
                        compare = np.zeros((h, w, 3), dtype=np.uint8)

                        compare[pred_bin == 1] = [255, 255, 255]
                        compare[(pred_bin == 1) & (gt_bin == 0)] = [255, 0, 0]
                        compare[(pred_bin == 0) & (gt_bin == 1)] = [0, 0, 255]

                        pred_gray = (pred_bin * 255).astype(np.uint8)
                        gt_gray = (gt_bin * 255).astype(np.uint8)
                        pred_rgb = np.stack([pred_gray] * 3, axis=-1)
                        gt_rgb = np.stack([gt_gray] * 3, axis=-1)

                        three_panel = np.concatenate(
                            [pred_rgb, compare, gt_rgb], axis=1
                        )

                        compare_path = os.path.join(
                            args.output_dir, f"{stem}_compare.png"
                        )
                        Image.fromarray(three_panel, mode="RGB").save(compare_path)

                        if args.save_prob:
                            prob_np = probs[i].squeeze().cpu().numpy()
                            prob_img = Image.fromarray(
                                (prob_np * 255).astype(np.uint8), mode="L"
                            )
                            prob_img.save(
                                os.path.join(args.output_dir, f"{stem}_prob.png")
                            )
                else:
                    if not args.no_images:
                        mask_uint8 = pred_bin * 255

                        if args.save_size == "original":
                            orig_w, orig_h = Image.open(image_path).size
                            mask_img = Image.fromarray(mask_uint8, mode="L").resize(
                                (orig_w, orig_h), Image.Resampling.NEAREST
                            )
                        else:
                            mask_img = Image.fromarray(mask_uint8, mode="L")

                        mask_path = os.path.join(args.output_dir, f"{stem}_mask.png")
                        mask_img.save(mask_path)

                        if args.save_prob:
                            prob_np = probs[i].squeeze().cpu().numpy()
                            prob_img = Image.fromarray(
                                (prob_np * 255).astype(np.uint8), mode="L"
                            )
                            if args.save_size == "original":
                                orig_w, orig_h = Image.open(image_path).size
                                prob_img = prob_img.resize(
                                    (orig_w, orig_h), Image.Resampling.BILINEAR
                                )
                            prob_img.save(
                                os.path.join(args.output_dir, f"{stem}_prob.png")
                            )

                done += 1
                if done % 20 == 0 or done == total:
                    print(f"Progress: {done}/{total}")
            except Exception as e:
                errors.append((image_path, str(e)))
                print(f"Failed: {image_path} -> {e}")

    print("\n" + "=" * 60)
    print(f"Done: {done}/{total} images processed")
    if args.gt_dir:
        print(f"Missing GT: {len(missing_gt)}")
        for path in missing_gt:
            print(f"  - {path}")

        metrics_path = os.path.join(args.output_dir, "comparison_losses.tsv")
        with open(metrics_path, "w", encoding="utf-8") as f:
            if metrics_rows:
                avg_iou = sum(r[1] for r in metrics_rows) / len(metrics_rows)
                avg_dice = sum(r[2] for r in metrics_rows) / len(metrics_rows)
                avg_bce = sum(r[3] for r in metrics_rows) / len(metrics_rows)
            else:
                avg_iou = avg_dice = avg_bce = float("nan")

            if args.summary_only:
                if metrics_rows:
                    f.write(f"mDice\t{avg_dice:.6f}\n")
                    f.write(f"mIoU\t{avg_iou:.6f}\n")
                    f.write(f"mBCE\t{avg_bce:.6f}\n")
            else:
                f.write("filename\tIoU\tDice\tBCE\n")
                for filename, iou, dice, bce in metrics_rows:
                    f.write(f"{filename}\t{iou:.6f}\t{dice:.6f}\t{bce:.6f}\n")
                if metrics_rows:
                    f.write(f"Average\t{avg_iou:.6f}\t{avg_dice:.6f}\t{avg_bce:.6f}\n")

            if metrics_rows:
                print(
                    "=" * 60 + "\n"
                    f"Average Dice: {avg_dice:.6f}, "
                    f"Average IoU: {avg_iou:.6f}, "
                    f"Average BCE: {avg_bce:.6f}"
                )

        print(f"Metrics saved: {metrics_path}")

    if errors:
        print(f"Errors: {len(errors)}")
        for path, msg in errors:
            print(f"  - {path}: {msg}")
    else:
        print("All images processed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
