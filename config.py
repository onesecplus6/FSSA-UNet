import os
import argparse
from dataclasses import dataclass, field
from typing import Optional


def parse_image_ratio(value: str) -> float:
    try:
        ratio = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid image_ratio value: {value!r}"
        )
    if ratio < 0.5:
        return 0.5
    if ratio > 1.0:
        return 1.0
    return ratio
@dataclass
class Config:
    hiera_path: str = ""

    train_image_path: str = ""
    train_mask_path: str = ""

    val_image_path: str = ""
    val_mask_path: str = ""

    save_path: str = "./checkpoints/fssa_unet"

    resume_checkpoint: Optional[str] = None

    model_cfg: str = "sam2_hiera_l.yaml"

    use_adapter: bool = True

    adapter_bottleneck: int = 32

    image_size: int = 352

    no_resize: bool = False

    num_epochs: int = 100

    batch_size: int = 8

    num_workers: int = 4

    image_ratio: float = 1.0

    subset_mode: str = "epoch"

    lr: float = 1e-4

    weight_decay: float = 1e-4

    betas: tuple = (0.9, 0.999)

    lr_scheduler: str = "cosine"

    lr_min: float = 1e-7

    plateau_factor: float = 0.5
    plateau_patience: int = 5

    step_size: int = 30
    step_gamma: float = 0.1

    iou_smooth: float = 1e-6

    bce_pos_weight: Optional[float] = None

    loss_type: str = "weighted"

    iou_weight: float = 1.0
    bce_weight: float = 1.0
    dice_weight: float = 0.0
    cldice_weight: float = 0.0
    boundary_weight: float = 0.0

    cldice_iterations: int = 1
    cldice_smooth: float = 1e-6

    hflip_prob: float = 0.5

    vflip_prob: float = 0.5

    add_noise: bool = False

    noise_sigma: float = 10.0

    noise_on_val: bool = False

    noise_fixed_sigma: bool = False

    log_interval: int = 20

    val_interval: int = 1

    save_interval: int = 10

    use_tensorboard: bool = True

    log_dir: str = "./logs/fssa_unet"

    use_wandb: bool = False

    wandb_project: str = "FSSA-UNet"

    wandb_run_name: Optional[str] = None

    use_amp: bool = True

    seed: int = 42

    early_stopping_patience: int = 60

    @classmethod
    def from_args(cls, parser: argparse.ArgumentParser = None):
        if parser is None:
            parser = cls._create_argparser()
        args = parser.parse_args()

        vals = dict(vars(args))
        if "no_adapter" in vals:
            vals["use_adapter"] = vals.get("use_adapter", True) and not vals["no_adapter"]
        if "no_tensorboard" in vals:
            vals["use_tensorboard"] = vals.get("use_tensorboard", True) and not vals["no_tensorboard"]
        if "no_amp" in vals:
            vals["use_amp"] = vals.get("use_amp", True) and not vals["no_amp"]

        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in vals.items() if k in fields and v is not None})

    @staticmethod
    def _create_argparser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            "FSSA-UNet Training",
            description="Train FSSA-UNet for medical image segmentation"
        )

        parser.add_argument("--hiera_path", type=str, required=True,
                            help="Path to SAM2 pretrained Hiera checkpoint")
        parser.add_argument("--train_image_path", type=str, required=True,
                            help="Path to training images directory")
        parser.add_argument("--train_mask_path", type=str, required=True,
                            help="Path to training masks directory")

        parser.add_argument("--val_image_path", type=str, default="",
                            help="Path to validation images directory")
        parser.add_argument("--val_mask_path", type=str, default="",
                            help="Path to validation masks directory")
        parser.add_argument("--save_path", type=str, default="./checkpoints/fssa_unet",
                            help="Path to save model checkpoints")
        parser.add_argument("--resume_checkpoint", type=str, default=None,
                            help="Path to checkpoint for resuming training")

        parser.add_argument("--model_cfg", type=str, default="sam2_hiera_l.yaml",
                            help="SAM2 model config")
        parser.add_argument("--use_adapter", action="store_true", default=True,
                            help="Insert trainable adapters before each Hiera block (PEFT)")
        parser.add_argument("--no_adapter", action="store_true", default=False,
                            help="Disable Hiera adapters; train decoder only")
        parser.add_argument("--adapter_bottleneck", type=int, default=32,
                            help="Adapter hidden dimension (default 32)")
        parser.add_argument("--image_size", type=int, default=352,
                            help="Training image size (square)")
        parser.add_argument("--no_resize", action="store_true", default=False,
                            help="Do not resize images; pad right/bottom with 0 if smaller, or crop from top-left if larger")

        parser.add_argument("--num_epochs", type=int, default=100,
                            help="Number of training epochs")
        parser.add_argument("--batch_size", type=int, default=8,
                            help="Batch size")
        parser.add_argument("--num_workers", type=int, default=4,
                            help="Number of data loading workers")
        parser.add_argument("--image_ratio", type=parse_image_ratio, default=1.0,
                            help="Fraction of training images used per epoch, clamped to [0.5, 1.0] (default 1.0)")
        parser.add_argument("--subset_mode", type=str, default="epoch",
                            choices=["epoch", "fixed"],
                            help="'epoch' (default): resample the training subset every epoch; "
                                 "'fixed': draw once at dataset init and freeze (legacy behavior)")

        parser.add_argument("-add_noise", "--add_noise", dest="add_noise",
                            action="store_true", default=False,
                            help="Add Gaussian noise to training images (default sigma cap 10)")
        parser.add_argument("-noise_sigma", "--noise_sigma", dest="noise_sigma",
                            type=float, default=10.0,
                            help="Gaussian noise sigma in 0-255 scale; per-sample sigma ~ U(0, sigma) "
                                 "unless -noise_fixed_sigma is set")
        parser.add_argument("-noise_on_val", "--noise_on_val", dest="noise_on_val",
                            action="store_true", default=False,
                            help="Also apply noise to the validation set (off by default)")
        parser.add_argument("-noise_fixed_sigma", "--noise_fixed_sigma",
                            dest="noise_fixed_sigma", action="store_true", default=False,
                            help="Use a fixed sigma=noise_sigma for every sample instead of U(0, sigma)")

        parser.add_argument("--lr", type=float, default=1e-4,
                            help="Learning rate")
        parser.add_argument("--weight_decay", type=float, default=1e-4,
                            help="Weight decay for AdamW")

        parser.add_argument("--lr_scheduler", type=str, default="cosine",
                            choices=["cosine", "plateau", "step", "none"],
                            help="Learning rate scheduler type")
        parser.add_argument("--lr_min", type=float, default=1e-7,
                            help="Minimum learning rate for CosineAnnealingLR")

        parser.add_argument("--loss_type", type=str, default="weighted",
                            choices=["weighted", "combined", "iou", "bce", "dice", "cldice", "boundary"],
                            help="Loss type (default: weighted = IoU + BCE with adjustable weights)")
        parser.add_argument("--iou_smooth", type=float, default=1e-6,
                            help="Smooth factor for IoU/Dice loss")
        parser.add_argument("--bce_pos_weight", type=float, default=None,
                            help="Positive class weight for BCE loss")
        parser.add_argument("--iou_weight", type=float, default=1.0,
                            help="IoU loss weight (used when --loss_type=weighted)")
        parser.add_argument("--bce_weight", type=float, default=1.0,
                            help="BCE loss weight (used when --loss_type=weighted)")
        parser.add_argument("--dice_weight", type=float, default=0.0,
                            help="Dice loss weight (used when --loss_type=weighted)")
        parser.add_argument("--cldice_weight", type=float, default=0.0,
                            help="clDice loss weight (used when --loss_type=weighted)")
        parser.add_argument("--cldice_iterations", type=int, default=1,
                            help="clDice soft skeleton iterations (default 1; increase for thicker structures)")
        parser.add_argument("--cldice_smooth", type=float, default=1e-6,
                            help="clDice loss smooth factor")
        parser.add_argument("--boundary_weight", type=float, default=0.0,
                            help="Boundary loss weight (used when --loss_type=weighted)")

        parser.add_argument("--log_interval", type=int, default=20,
                            help="Logging interval (iterations)")
        parser.add_argument("--val_interval", type=int, default=1,
                            help="Validation interval (epochs)")
        parser.add_argument("--save_interval", type=int, default=10,
                            help="Model save interval (epochs)")
        parser.add_argument("--use_tensorboard", action="store_true", default=True,
                            help="Use TensorBoard for logging")
        parser.add_argument("--use_wandb", action="store_true", default=False,
                            help="Use Weights & Biases for logging")
        parser.add_argument("--wandb_project", type=str, default="FSSA-UNet",
                            help="Wandb project name")
        parser.add_argument("--wandb_run_name", type=str, default=None,
                            help="Wandb run name")
        parser.add_argument("--log_dir", type=str, default="./logs/fssa_unet",
                            help="TensorBoard log directory")

        parser.add_argument("--use_amp", action="store_true", default=True,
                            help="Use Automatic Mixed Precision")
        parser.add_argument("--no_amp", action="store_true", default=False,
                            help="Disable Automatic Mixed Precision")
        parser.add_argument("--seed", type=int, default=42,
                            help="Random seed")
        parser.add_argument("--early_stopping_patience", type=int, default=20,
                            help="Early stopping patience (epochs)")

        return parser


def get_default_config():
    return Config(
        num_epochs=100,
        batch_size=8,
        lr=1e-4,
        weight_decay=1e-4,
        image_size=352,
        lr_scheduler="cosine",
    )

if __name__ == "__main__":
    cfg = get_default_config()
    print("Default FSSA-UNet Training Configuration:")
    print("=" * 50)
    for field_name in cfg.__dataclass_fields__:
        value = getattr(cfg, field_name)
        print(f"  {field_name:25s}: {value}")
    print("=" * 50)
    print("\nUse '--help' with train_fssa.py to see all CLI options.")
