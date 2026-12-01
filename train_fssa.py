import os
import sys
import math
import random
import argparse
import logging
import time
import zlib
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR, LRScheduler
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard.writer import SummaryWriter
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from fssa_unet import FSSAUNet
from losses import build_loss, compute_iou, compute_dice, compute_metrics
from config import Config, parse_image_ratio


def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def setup_logging(save_path: str):
    os.makedirs(save_path, exist_ok=True)
    log_file = os.path.join(save_path, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ]
    )
    return logging.getLogger(__name__)


def save_checkpoint(
    path: str,
    model: nn.Module,
    payload: dict,
    logger: logging.Logger | None = None,
) -> dict:
    lean_sd, dropped, nbytes = model.lean_state_dict()
    ckpt = dict(payload)
    ckpt['model_state_dict'] = lean_sd
    ckpt['stripped_trunk_digest'] = model.derivable_digest()
    ckpt['stripped_trunk_keys'] = len(dropped)
    torch.save(ckpt, path)
    if logger is not None:
        logger.info(
            f"Checkpoint saved (lean): {path} | model keys {len(lean_sd)} | "
            f"stripped {len(dropped)} frozen encoder keys ({nbytes / 2**20:.1f} MiB)"
        )
    return ckpt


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


class EpochSubsetSampler(Sampler):
    def __init__(self, n_total: int, ratio: float = 1.0, seed: int = 42):
        if n_total <= 0:
            raise ValueError(f"n_total must be positive, got {n_total}")
        self.n_total = int(n_total)
        self.ratio = min(max(float(ratio), 0.5), 1.0)
        self.n_keep = min(self.n_total, math.ceil(self.n_total * self.ratio))
        self.seed = int(seed)
        self.epoch = 0
        self.indices: list = []
        self.fingerprint: str = ""
        self._redraw()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._redraw()

    def _redraw(self) -> None:
        rng = random.Random(self.seed + self.epoch)
        self.indices = rng.sample(range(self.n_total), self.n_keep)
        canonical = sorted(self.indices)
        self.fingerprint = format(
            zlib.crc32(np.asarray(canonical, dtype=np.int64).tobytes()) & 0xFFFFFFFF,
            "08x",
        )

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return self.n_keep

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "fingerprint": self.fingerprint}

    def load_state_dict(self, state: dict) -> None:
        self.set_epoch(state.get("epoch", 0))


class SegmentationDataset(Dataset):
    def __init__(
        self,
        image_root: str,
        mask_root: str,
        size: int = 352,
        mode: str = 'train',
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        image_ratio: float = 1.0,
        no_resize: bool = False,
        subset_mode: str = 'epoch',
        add_noise: bool = False,
        noise_sigma: float = 10.0,
        noise_on_val: bool = False,
        noise_fixed_sigma: bool = False,
    ):
        self.size = size
        self.mode = mode
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.no_resize = no_resize
        self.noise_sigma = 0.0 if noise_sigma is None else float(noise_sigma)
        self.noise_fixed_sigma = bool(noise_fixed_sigma)
        self.apply_noise = bool(
            add_noise and self.noise_sigma > 0
            and (mode == 'train' or (mode == 'val' and noise_on_val))
        )
        if subset_mode not in ('epoch', 'fixed'):
            raise ValueError(
                f"subset_mode must be 'epoch' or 'fixed', got {subset_mode!r}"
            )
        self.subset_mode = subset_mode
        if image_ratio < 0.5:
            image_ratio = 0.5
        elif image_ratio > 1.0:
            image_ratio = 1.0
        self.image_ratio = image_ratio
        self.mean = list(mean)
        self.std = list(std)

        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        self.images = sorted([
            os.path.join(image_root, f)
            for f in os.listdir(image_root)
            if f.lower().endswith(valid_exts)
        ])
        self.masks = sorted([
            os.path.join(mask_root, f)
            for f in os.listdir(mask_root)
            if f.lower().endswith(valid_exts)
        ])

        assert len(self.images) > 0, f"No images found in {image_root}"
        assert len(self.masks) > 0, f"No masks found in {mask_root}"
        assert len(self.images) == len(self.masks), \
            f"Image count ({len(self.images)}) != mask count ({len(self.masks)})"

        self.n_total_raw = len(self.images)

        if self.mode == 'train' and self.subset_mode == 'fixed' and self.image_ratio < 1.0:
            n_total = len(self.images)
            n_keep = math.ceil(n_total * self.image_ratio)
            selected = sorted(random.sample(range(n_total), n_keep))
            self.images = [self.images[i] for i in selected]
            self.masks = [self.masks[i] for i in selected]
            logging.info(
                f"Dataset ({mode}): using {n_keep}/{n_total} samples "
                f"(FIXED subset, ratio={self.image_ratio:.2f}, drawn ONCE at init)"
            )
        elif self.mode == 'train' and self.subset_mode == 'epoch' and self.image_ratio < 1.0:
            n_keep = math.ceil(len(self.images) * self.image_ratio)
            logging.info(
                f"Dataset ({mode}): full {len(self.images)} samples loaded; "
                f"{n_keep} resampled EACH epoch by EpochSubsetSampler "
                f"(ratio={self.image_ratio:.2f})"
            )
        else:
            logging.info(f"Dataset ({mode}): {len(self.images)} samples")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        mask = Image.open(self.masks[idx]).convert('L')

        if self.no_resize:
            image = pad_or_crop_image(image, self.size)
            mask = pad_or_crop_image(mask, self.size)
        else:
            image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)

        if self.mode == 'train':
            if random.random() < self.hflip_prob:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            if random.random() < self.vflip_prob:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        if self.apply_noise:
            if self.noise_fixed_sigma:
                sigma = self.noise_sigma
            else:
                sigma = random.uniform(0.0, self.noise_sigma)
            image = add_gaussian_noise(image, sigma)

        image = TF.normalize(image, mean=self.mean, std=self.std)

        return {'image': image, 'label': mask}


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: LRScheduler | None,
    scaler: GradScaler,
    epoch: int,
    cfg: Config,
    logger: logging.Logger,
    writer: SummaryWriter | None = None,
    global_step: int = 0,
) -> tuple:
    model.train()
    epoch_loss = 0.0
    epoch_iou = 0.0
    epoch_dice = 0.0
    num_batches = len(dataloader)

    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        images = batch['image'].cuda(non_blocking=True)
        masks = batch['label'].cuda(non_blocking=True)

        optimizer.zero_grad()

        if cfg.use_amp:
            with autocast():
                logits = model(images)
                loss, loss_dict = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss, loss_dict = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        if scheduler is not None and cfg.lr_scheduler != 'plateau':
            scheduler.step()

        epoch_loss += loss_dict['total']
        with torch.no_grad():
            batch_iou = compute_iou(logits, masks)
            batch_dice = compute_dice(logits, masks)
        epoch_iou += batch_iou
        epoch_dice += batch_dice

        if (batch_idx + 1) % cfg.log_interval == 0 or batch_idx == 0:
            elapsed = time.time() - start_time
            logger.info(
                f"Epoch [{epoch+1}/{cfg.num_epochs}] "
                f"Batch [{batch_idx+1}/{num_batches}] "
                f"Loss: {loss_dict['total']:.4f} "
                f"(IoU: {loss_dict['iou']:.4f}, BCE: {loss_dict['bce']:.4f}, "
                f"Dice: {loss_dict['dice']:.4f}, clDice: {loss_dict['cldice']:.4f}, "
                f"Boundary: {loss_dict['boundary']:.4f}) "
                f"mIoU: {batch_iou:.4f} | Dice: {batch_dice:.4f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

        if writer is not None:
            writer.add_scalar('Train/Loss', loss_dict['total'], global_step)
            writer.add_scalar('Train/IoU_Loss', loss_dict['iou'], global_step)
            writer.add_scalar('Train/BCE_Loss', loss_dict['bce'], global_step)
            writer.add_scalar('Train/Dice_Loss', loss_dict['dice'], global_step)
            writer.add_scalar('Train/ClDice_Loss', loss_dict['cldice'], global_step)
            writer.add_scalar('Train/Boundary_Loss', loss_dict['boundary'], global_step)
            writer.add_scalar('Train/mIoU', batch_iou, global_step)
            writer.add_scalar('Train/Dice', batch_dice, global_step)
            writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], global_step)

        global_step += 1

    avg_loss = epoch_loss / num_batches
    avg_iou = epoch_iou / num_batches
    avg_dice = epoch_dice / num_batches

    return avg_loss, avg_iou, avg_dice, global_step
@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    epoch: int,
    cfg: Config,
    logger: logging.Logger,
    writer: SummaryWriter | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    all_metrics = {'iou': 0.0, 'dice': 0.0, 'accuracy': 0.0,
                   'precision': 0.0, 'recall': 0.0}
    num_batches = len(dataloader)

    for batch in dataloader:
        images = batch['image'].cuda(non_blocking=True)
        masks = batch['label'].cuda(non_blocking=True)

        if cfg.use_amp:
            with autocast():
                logits = model(images)
                loss, _ = criterion(logits, masks)
        else:
            logits = model(images)
            loss, _ = criterion(logits, masks)

        total_loss += loss.item()

        batch_metrics = compute_metrics(logits, masks)
        for k in all_metrics:
            all_metrics[k] += batch_metrics[k]

    avg_loss = total_loss / num_batches
    for k in all_metrics:
        all_metrics[k] /= num_batches

    logger.info(
        f"Validation Epoch [{epoch+1}/{cfg.num_epochs}] "
        f"Loss: {avg_loss:.4f} | IoU: {all_metrics['iou']:.4f} | "
        f"Dice: {all_metrics['dice']:.4f} | Acc: {all_metrics['accuracy']:.4f}"
    )

    if writer is not None:
        writer.add_scalar('Val/Loss', avg_loss, epoch)
        for k, v in all_metrics.items():
            writer.add_scalar(f'Val/{k.capitalize()}', v, epoch)

    return {'loss': avg_loss, **all_metrics}


def build_scheduler(optimizer: optim.Optimizer, cfg: Config,
                    steps_per_epoch: int) -> LRScheduler | None:
    if cfg.lr_scheduler == 'cosine':
        total_steps = cfg.num_epochs * steps_per_epoch
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=cfg.lr_min)
        logging.info(f"LR Scheduler: CosineAnnealingLR (T_max={total_steps}, eta_min={cfg.lr_min:.2e})")
    elif cfg.lr_scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer, mode='min', factor=cfg.plateau_factor,
            patience=cfg.plateau_patience
        )
        logging.info(f"LR Scheduler: ReduceLROnPlateau (factor={cfg.plateau_factor}, patience={cfg.plateau_patience})")
    elif cfg.lr_scheduler == 'step':
        scheduler = StepLR(optimizer, step_size=cfg.step_size * steps_per_epoch, gamma=cfg.step_gamma)
        logging.info(f"LR Scheduler: StepLR (step_size={cfg.step_size}, gamma={cfg.step_gamma})")
    else:
        scheduler = None
        logging.info("LR Scheduler: None (constant LR)")

    return scheduler


def main(cfg: Config):
    set_seed(cfg.seed)
    os.makedirs(cfg.save_path, exist_ok=True)
    logger = setup_logging(cfg.save_path)

    logger.info("=" * 60)
    logger.info("FSSA-UNet Training")
    logger.info("=" * 60)
    logger.info(f"Config: {cfg}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    logger.info("\n" + "=" * 60)
    logger.info("Loading datasets...")
    logger.info("=" * 60)

    train_dataset = SegmentationDataset(
        image_root=cfg.train_image_path,
        mask_root=cfg.train_mask_path,
        size=cfg.image_size,
        mode='train',
        hflip_prob=cfg.hflip_prob,
        vflip_prob=cfg.vflip_prob,
        image_ratio=cfg.image_ratio,
        no_resize=cfg.no_resize,
        subset_mode=cfg.subset_mode,
        add_noise=cfg.add_noise,
        noise_sigma=cfg.noise_sigma,
        noise_on_val=cfg.noise_on_val,
        noise_fixed_sigma=cfg.noise_fixed_sigma,
    )

    if cfg.add_noise and cfg.noise_sigma > 0:
        sigma_desc = (
            f"FIXED sigma={cfg.noise_sigma}" if cfg.noise_fixed_sigma
            else f"sigma ~ U(0, {cfg.noise_sigma}) resampled every epoch"
        )
        logger.info(
            f"Gaussian noise augmentation: ENABLED on train set "
            f"({sigma_desc}, 0-255 scale)"
        )
    elif cfg.add_noise:
        logger.warning("-add_noise set but -noise_sigma <= 0: no noise is actually added")

    if cfg.subset_mode == 'epoch':
        assert len(train_dataset) == train_dataset.n_total_raw, (
            f"Internal error: subset_mode='epoch' but train_dataset was trimmed early "
            f"({len(train_dataset)} != {train_dataset.n_total_raw})"
        )

    train_sampler = None
    if cfg.subset_mode == 'epoch' and cfg.image_ratio < 1.0:
        train_sampler = EpochSubsetSampler(
            n_total=len(train_dataset),
            ratio=cfg.image_ratio,
            seed=cfg.seed,
        )
        logger.info(
            f"Train subset: EPOCH-RESAMPLED {train_sampler.n_keep}/{train_sampler.n_total} "
            f"per epoch (ratio={cfg.image_ratio:.2f}, seed={cfg.seed})"
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    val_loader = None
    if cfg.val_image_path and cfg.val_mask_path:
        val_dataset = SegmentationDataset(
            image_root=cfg.val_image_path,
            mask_root=cfg.val_mask_path,
            size=cfg.image_size,
            mode='val',
            no_resize=cfg.no_resize,
            add_noise=cfg.add_noise,
            noise_sigma=cfg.noise_sigma,
            noise_on_val=cfg.noise_on_val,
            noise_fixed_sigma=cfg.noise_fixed_sigma,
        )
        if cfg.add_noise and cfg.noise_sigma > 0 and cfg.noise_on_val:
            sigma_desc = (
                f"fixed {cfg.noise_sigma}" if cfg.noise_fixed_sigma
                else f"U(0, {cfg.noise_sigma})"
            )
            logger.warning(
                f"Gaussian noise is ALSO applied to the VALIDATION set "
                f"(sigma {sigma_desc}) - validation metrics reflect "
                f"noisy-input performance and are not comparable to clean runs."
            )
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
    else:
        logger.warning("No validation set provided. Skipping validation.")

    logger.info("\n" + "=" * 60)
    logger.info("Building FSSA-UNet model...")
    logger.info("=" * 60)

    model = FSSAUNet(
        checkpoint_path=cfg.hiera_path,
        model_cfg=cfg.model_cfg,
        use_adapter=cfg.use_adapter,
        adapter_bottleneck=cfg.adapter_bottleneck,
    )
    model = model.to(device)
    logger.info(
        f"Hiera Adapter: {'enabled' if cfg.use_adapter else 'disabled'} "
        f"(bottleneck={cfg.adapter_bottleneck})"
    )

    criterion = build_loss(
        loss_type=cfg.loss_type,
        iou_smooth=cfg.iou_smooth,
        bce_pos_weight=cfg.bce_pos_weight,
        iou_weight=cfg.iou_weight,
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        cldice_weight=cfg.cldice_weight,
        cldice_iterations=cfg.cldice_iterations,
        cldice_smooth=cfg.cldice_smooth,
        boundary_weight=cfg.boundary_weight,
    )
    logger.info(
        f"Loss: type={cfg.loss_type}, "
        f"iou_w={cfg.iou_weight}, bce_w={cfg.bce_weight}, "
        f"dice_w={cfg.dice_weight}, cldice_w={cfg.cldice_weight}, "
        f"boundary_w={cfg.boundary_weight}"
    )

    trainable_params = model.get_trainable_params()
    optimizer = optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
    )
    logger.info(f"Optimizer: AdamW (lr={cfg.lr}, wd={cfg.weight_decay})")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    steps_per_epoch = len(train_loader)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)

    scaler = GradScaler(enabled=cfg.use_amp)
    logger.info(f"AMP: {'enabled' if cfg.use_amp else 'disabled'}")

    writer = None
    if cfg.use_tensorboard:
        log_dir = os.path.join(cfg.log_dir, datetime.now().strftime("%Y%m%d_%H%M%S"))
        writer = SummaryWriter(log_dir=log_dir)
        logger.info(f"TensorBoard: {log_dir}")

    if cfg.use_wandb:
        try:
            import wandb
            wandb.init(
                project=cfg.wandb_project,
                name=cfg.wandb_run_name,
                config=vars(cfg) if hasattr(cfg, '__dataclass_fields__') else cfg,
            )
            logger.info(f"Wandb: project={cfg.wandb_project}")
        except ImportError:
            logger.warning("wandb not installed. Skipping wandb logging.")

    start_epoch = 0
    global_step = 0
    best_val_iou = 0.0
    best_epoch = 0
    early_stopping_counter = 0

    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
        logger.info(f"\nResuming from checkpoint: {cfg.resume_checkpoint}")
        checkpoint = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])

        trunk_digest = checkpoint.get('stripped_trunk_digest')
        if trunk_digest:
            model.verify_derivable(trunk_digest, where=cfg.resume_checkpoint)
            logger.info(
                f"Frozen Hiera encoder verified against SAM2 pretrained "
                f"(digest {trunk_digest[:16]}...)"
            )
        else:
            logger.warning(
                "Checkpoint has no stripped_trunk_digest "
                "(full checkpoint or legacy format): skipping pretrained weight consistency check."
            )

        state_dict = checkpoint['model_state_dict']
        has_adapter_keys = any('prompt_learn' in k for k in state_dict)
        restore_train_state = 'optimizer_state_dict' in checkpoint
        if cfg.use_adapter and not has_adapter_keys:
            logger.warning(
                "Legacy checkpoint without Hiera Adapter detected: "
                "adapter weights stay at initialization; "
                "optimizer/scheduler state will start fresh."
            )
        elif not restore_train_state:
            logger.warning(
                "Checkpoint has no optimizer_state_dict (pure-weight export): only model weights are restored, "
                "optimizer/scheduler/AMP scaler all restart, and epoch is counted from 1. "
                "For strict resume, re-export with export_pure_weights.py --keep-optimizer."
            )
        else:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if restore_train_state and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0) + 1 if restore_train_state else 0
        global_step = checkpoint.get('global_step', 0) if restore_train_state else 0
        best_val_iou = checkpoint.get('best_val_iou', 0.0) if restore_train_state else 0.0
        best_epoch = checkpoint.get('best_epoch', 0) if restore_train_state else 0
        logger.info(
            f"Resumed from epoch {start_epoch}, best IoU: {best_val_iou:.4f}"
            + ("" if restore_train_state else " (optimizer state is fresh)")
        )

    logger.info("\n" + "=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)

    for epoch in range(start_epoch, cfg.num_epochs):
        epoch_start = time.time()

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
            logger.info(
                f"Epoch [{epoch+1}/{cfg.num_epochs}] train subset: "
                f"{train_sampler.n_keep}/{train_sampler.n_total} "
                f"(fp={train_sampler.fingerprint}, epoch-resampled)"
            )

        train_loss, train_iou, train_dice, global_step = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            cfg=cfg,
            logger=logger,
            writer=writer,
            global_step=global_step,
        )

        epoch_time = time.time() - epoch_start

        logger.info(
            f"Epoch [{epoch+1}/{cfg.num_epochs}] Summary: "
            f"Train Loss={train_loss:.4f}, mIoU={train_iou:.4f}, Dice={train_dice:.4f}, "
            f"Time={epoch_time:.1f}s"
        )

        val_metrics = None
        if val_loader is not None and (epoch + 1) % cfg.val_interval == 0:
            val_metrics = validate(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                epoch=epoch,
                cfg=cfg,
                logger=logger,
                writer=writer,
            )

            if cfg.lr_scheduler == 'plateau' and isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'])

            current_val_iou = val_metrics['iou']
            if current_val_iou > best_val_iou:
                best_val_iou = current_val_iou
                best_epoch = epoch
                early_stopping_counter = 0

                best_path = os.path.join(cfg.save_path, 'best_model.pth')
                save_checkpoint(best_path, model, {
                    'epoch': epoch,
                    'global_step': global_step,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                    'scaler_state_dict': scaler.state_dict(),
                    'best_val_iou': best_val_iou,
                    'best_epoch': best_epoch,
                    'val_metrics': val_metrics,
                    'config': cfg,
                }, logger=logger)
                logger.info(f"[OK] Best model saved (IoU={best_val_iou:.4f}) at epoch {epoch+1}")

                if cfg.use_wandb:
                    import wandb
                    wandb.run.summary['best_val_iou'] = best_val_iou
                    wandb.run.summary['best_epoch'] = epoch + 1
            else:
                early_stopping_counter += 1

            if cfg.use_wandb:
                import wandb
                wandb.log({
                    'epoch': epoch + 1,
                    'val/loss': val_metrics['loss'],
                    'val/iou': val_metrics['iou'],
                    'val/dice': val_metrics['dice'],
                    'val/accuracy': val_metrics['accuracy'],
                    'train/loss': train_loss,
                    'train/iou': train_iou,
                    'train/dice': train_dice,
                })

        if (epoch + 1) % cfg.save_interval == 0:
            ckpt_path = os.path.join(cfg.save_path, f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint(ckpt_path, model, {
                'epoch': epoch,
                'global_step': global_step,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'scaler_state_dict': scaler.state_dict(),
                'best_val_iou': best_val_iou,
                'best_epoch': best_epoch,
                'config': cfg,
            }, logger=logger)

        if early_stopping_counter >= cfg.early_stopping_patience and val_loader is not None:
            logger.info(
                f"Early stopping triggered! No improvement for {cfg.early_stopping_patience} epochs."
            )
            break

    logger.info("\n" + "=" * 60)
    logger.info("Training Complete!")
    logger.info(f"Best Val IoU: {best_val_iou:.4f} (epoch {best_epoch+1})")
    logger.info(f"Model saved to: {cfg.save_path}")
    logger.info("=" * 60)

    final_path = os.path.join(cfg.save_path, 'final_model.pth')
    save_checkpoint(final_path, model, {
        'epoch': cfg.num_epochs - 1,
        'global_step': global_step,
        'best_val_iou': best_val_iou,
        'config': cfg,
    }, logger=logger)

    if writer is not None:
        writer.close()
    if cfg.use_wandb:
        import wandb
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "FSSA-UNet Training",
        description="Train FSSA-UNet for Medical Image Segmentation"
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

    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=352)
    parser.add_argument("--no_resize", action="store_true", default=False,
                        help="Do not resize images; pad right/bottom with 0 if smaller than --image_size, or crop from top-left if larger")
    parser.add_argument("--image_ratio", type=parse_image_ratio, default=1.0,
                        help="Fraction of training images used per epoch, clamped to [0.5, 1.0] (default 1.0)")
    parser.add_argument("--subset_mode", type=str, default="epoch",
                        choices=["epoch", "fixed"],
                        help="'epoch' (default): resample the training subset every epoch; "
                             "'fixed': draw once at dataset init and freeze (legacy behavior)")

    parser.add_argument("-add_noise", "--add_noise", dest="add_noise",
                        action="store_true", default=False,
                        help="Add Gaussian noise to the training images (default sigma cap=10, see -noise_sigma); the validation set stays clean")
    parser.add_argument("-noise_sigma", "--noise_sigma", dest="noise_sigma",
                        type=float, default=10.0,
                        help="Gaussian noise sigma (0-255 pixel scale); the default is the cap (per-sample sigma~U(0,sigma)), "
                             "with -noise_fixed_sigma it becomes a fixed strength; default 10")
    parser.add_argument("-noise_fixed_sigma", "--noise_fixed_sigma",
                        dest="noise_fixed_sigma", action="store_true", default=False,
                        help="Fixed noise strength: every sample uses sigma=noise_sigma, no random sampling "
                             "(matches the fixed sigma used by predict_fssa.py)")
    parser.add_argument("-noise_on_val", "--noise_on_val", dest="noise_on_val",
                        action="store_true", default=False,
                        help="Also add noise to the validation set (robustness evaluation); off by default, metrics are not directly comparable to a clean run")

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--lr_scheduler", type=str, default="cosine",
                        choices=["cosine", "plateau", "step", "none"])
    parser.add_argument("--lr_min", type=float, default=1e-7)

    parser.add_argument("--loss_type", type=str, default="weighted",
                        choices=["weighted", "combined", "iou", "bce", "dice", "cldice", "boundary"],
                        help="Loss type (default: weighted = IoU + BCE, adjustable weights)")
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

    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--use_tensorboard", action="store_true", default=True)
    parser.add_argument("--no_tensorboard", action="store_true", default=False)
    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default="FSSA-UNet")
    parser.add_argument("--log_dir", type=str, default="./logs/fssa_unet")

    parser.add_argument("--no_amp", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early_stopping_patience", type=int, default=60)

    args = parser.parse_args()

    if args.noise_sigma < 0:
        raise ValueError("-noise_sigma must be >= 0")
    if args.add_noise and args.noise_sigma == 0:
        print("[INFO] -add_noise set but -noise_sigma=0: no noise is actually added")
    if not args.add_noise and args.noise_on_val:
        print("[INFO] -noise_on_val requires -add_noise, ignored")
        args.noise_on_val = False
    if not args.add_noise and args.noise_fixed_sigma:
        print("[INFO] -noise_fixed_sigma requires -add_noise, ignored")
        args.noise_fixed_sigma = False

    cfg = Config(
        hiera_path=args.hiera_path,
        train_image_path=args.train_image_path,
        train_mask_path=args.train_mask_path,
        val_image_path=args.val_image_path,
        val_mask_path=args.val_mask_path,
        save_path=args.save_path,
        resume_checkpoint=args.resume_checkpoint,
        model_cfg=args.model_cfg,
        use_adapter=args.use_adapter and not args.no_adapter,
        adapter_bottleneck=args.adapter_bottleneck,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        no_resize=args.no_resize,
        image_ratio=args.image_ratio,
        subset_mode=args.subset_mode,
        add_noise=args.add_noise,
        noise_sigma=args.noise_sigma,
        noise_on_val=args.noise_on_val,
        noise_fixed_sigma=args.noise_fixed_sigma,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler=args.lr_scheduler,
        lr_min=args.lr_min,
        loss_type=args.loss_type,
        iou_smooth=args.iou_smooth,
        bce_pos_weight=args.bce_pos_weight,
        iou_weight=args.iou_weight,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        cldice_weight=args.cldice_weight,
        cldice_iterations=args.cldice_iterations,
        cldice_smooth=args.cldice_smooth,
        boundary_weight=args.boundary_weight,
        log_interval=args.log_interval,
        val_interval=args.val_interval,
        save_interval=args.save_interval,
        use_tensorboard=args.use_tensorboard and not args.no_tensorboard,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        log_dir=args.log_dir,
        use_amp=not args.no_amp,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
    )

    main(cfg)
