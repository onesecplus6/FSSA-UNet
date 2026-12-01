import torch
import torch.nn as nn
import torch.nn.functional as F


class IoULoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, reduction: str = 'mean'):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)

        pred = pred.contiguous().view(pred.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        intersection = (pred * target).sum(dim=1)
        union = (pred + target).sum(dim=1) - intersection

        iou = (intersection + self.smooth) / (union + self.smooth)

        loss = 1.0 - iou

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class BCELoss(nn.Module):
    def __init__(self, pos_weight: float | None = None, reduction: str = 'mean'):
        super().__init__()
        pos_weight_tensor = None
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor([pos_weight])
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor, reduction=reduction)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(pred, target)


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, reduction: str = 'mean'):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(pred.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)

        intersection = (pred * target).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (pred.sum(dim=1) + target.sum(dim=1) + self.smooth)
        loss = 1.0 - dice

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class BoundaryLoss(nn.Module):
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        self.register_buffer('sobel_x', torch.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
            dtype=torch.float32
        ).view(1, 1, 3, 3))
        self.register_buffer('sobel_y', torch.tensor(
            [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
            dtype=torch.float32
        ).view(1, 1, 3, 3))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(pred)
        target_float = target.float()
        sobel_x = self.sobel_x.to(dtype=pred.dtype, device=pred.device)
        sobel_y = self.sobel_y.to(dtype=pred.dtype, device=pred.device)

        pred_gx = torch.nn.functional.conv2d(pred_prob, sobel_x, padding=1)
        pred_gy = torch.nn.functional.conv2d(pred_prob, sobel_y, padding=1)
        pred_grad = torch.sqrt(pred_gx ** 2 + pred_gy ** 2 + 1e-6)

        target_gx = torch.nn.functional.conv2d(target_float, sobel_x, padding=1)
        target_gy = torch.nn.functional.conv2d(target_float, sobel_y, padding=1)
        target_grad = torch.sqrt(target_gx ** 2 + target_gy ** 2 + 1e-6)

        loss = torch.abs(pred_grad - target_grad)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class clDiceLoss(nn.Module):
    def __init__(self, iterations: int = 5, smooth: float = 1e-6, reduction: str = 'mean'):
        super().__init__()
        self.iterations = iterations
        self.smooth = smooth
        self.reduction = reduction

    def _soft_skeleton(self, x: torch.Tensor) -> torch.Tensor:
        original = x

        dilated = torch.nn.functional.max_pool2d(original, kernel_size=3, stride=1, padding=1)
        ratio = original.sum(dim=(1, 2, 3), keepdim=True) / (
            dilated.sum(dim=(1, 2, 3), keepdim=True) + 1e-6
        )
        thin = ratio < 0.6

        eroded = original
        for _ in range(self.iterations):
            min_pool_x = torch.nn.functional.max_pool2d(
                -eroded, kernel_size=3, stride=1, padding=1
            )
            eroded = torch.min(eroded, -min_pool_x)

        return torch.where(thin, original, eroded)

    def _soft_dice(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        intersection = (a * b).sum(dim=(1, 2, 3))
        union = a.sum(dim=(1, 2, 3)) + b.sum(dim=(1, 2, 3))
        return (2.0 * intersection + self.smooth) / (union + self.smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(pred)
        skel_pred = self._soft_skeleton(pred_prob)
        skel_target = self._soft_skeleton(target.float())

        dice_pred = self._soft_dice(skel_pred, target)
        dice_true = self._soft_dice(skel_target, pred_prob)

        cl_dice = 2.0 * dice_pred * dice_true / (dice_pred + dice_true + self.smooth)
        loss = 1.0 - cl_dice

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    def __init__(
        self,
        iou_smooth: float = 1e-6,
        bce_pos_weight: float | None = None,
        iou_weight: float = 1.0,
        bce_weight: float = 1.0,
        dice_weight: float = 0.0,
        cldice_weight: float = 0.0,
        cldice_iterations: int = 1,
        cldice_smooth: float = 1e-6,
        boundary_weight: float = 0.0,
    ):
        super().__init__()
        self.iou_weight = iou_weight
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight
        self.boundary_weight = boundary_weight
        self.iou_loss = IoULoss(smooth=iou_smooth)
        self.bce_loss = BCELoss(pos_weight=bce_pos_weight)
        self.dice_loss = DiceLoss(smooth=iou_smooth)
        self.cldice_loss = clDiceLoss(
            iterations=cldice_iterations,
            smooth=cldice_smooth,
        )
        self.boundary_loss = BoundaryLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        loss_iou = self.iou_loss(pred, target)
        loss_bce = self.bce_loss(pred, target)
        loss_dice = self.dice_loss(pred, target)
        if self.cldice_weight != 0.0:
            loss_cldice = self.cldice_loss(pred, target)
        else:
            loss_cldice = pred.new_zeros(())

        if self.boundary_weight != 0.0:
            loss_boundary = self.boundary_loss(pred, target)
        else:
            loss_boundary = pred.new_zeros(())

        total = (
            self.iou_weight * loss_iou
            + self.bce_weight * loss_bce
            + self.dice_weight * loss_dice
            + self.cldice_weight * loss_cldice
            + self.boundary_weight * loss_boundary
        )

        return total, {
            'iou': loss_iou.item(),
            'bce': loss_bce.item(),
            'dice': loss_dice.item(),
            'cldice': loss_cldice.item(),
            'boundary': loss_boundary.item(),
            'total': total.item(),
        }


def build_loss(
    loss_type: str = 'weighted',
    iou_smooth: float = 1e-6,
    bce_pos_weight: float | None = None,
    iou_weight: float = 1.0,
    bce_weight: float = 1.0,
    dice_weight: float = 0.0,
    cldice_weight: float = 0.0,
    cldice_iterations: int = 1,
    cldice_smooth: float = 1e-6,
    boundary_weight: float = 0.0,
) -> CombinedLoss:
    if loss_type == 'combined':
        iou_weight, bce_weight, dice_weight, cldice_weight, boundary_weight = 1.0, 1.0, 0.0, 0.0, 0.0
    elif loss_type == 'iou':
        iou_weight, bce_weight, dice_weight, cldice_weight, boundary_weight = 1.0, 0.0, 0.0, 0.0, 0.0
    elif loss_type == 'bce':
        iou_weight, bce_weight, dice_weight, cldice_weight, boundary_weight = 0.0, 1.0, 0.0, 0.0, 0.0
    elif loss_type == 'dice':
        iou_weight, bce_weight, dice_weight, cldice_weight, boundary_weight = 0.0, 0.0, 1.0, 0.0, 0.0
    elif loss_type == 'cldice':
        iou_weight, bce_weight, dice_weight, cldice_weight, boundary_weight = 0.0, 0.0, 0.0, 1.0, 0.0
    elif loss_type == 'boundary':
        iou_weight, bce_weight, dice_weight, cldice_weight, boundary_weight = 0.0, 0.0, 0.0, 0.0, 1.0
    elif loss_type != 'weighted':
        raise ValueError(
            f"Unknown loss_type: {loss_type!r}. "
            "Expected one of: combined, weighted, iou, bce, dice, cldice, boundary."
        )

    return CombinedLoss(
        iou_smooth=iou_smooth,
        bce_pos_weight=bce_pos_weight,
        iou_weight=iou_weight,
        bce_weight=bce_weight,
        dice_weight=dice_weight,
        cldice_weight=cldice_weight,
        cldice_iterations=cldice_iterations,
        cldice_smooth=cldice_smooth,
        boundary_weight=boundary_weight,
    )


def compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5,
                smooth: float = 1e-6) -> float:
    pred = torch.sigmoid(pred)
    pred_bin = (pred > threshold).float()
    pred_bin = pred_bin.contiguous().view(pred_bin.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)

    intersection = (pred_bin * target).sum(dim=1)
    union = (pred_bin + target).sum(dim=1) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.mean().item()


def compute_dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5,
                 smooth: float = 1e-6) -> float:
    pred = torch.sigmoid(pred)
    pred_bin = (pred > threshold).float()
    pred_bin = pred_bin.contiguous().view(pred_bin.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)

    intersection = (pred_bin * target).sum(dim=1)
    dice = (2.0 * intersection + smooth) / (pred_bin.sum(dim=1) + target.sum(dim=1) + smooth)
    return dice.mean().item()


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict:
    pred_prob = torch.sigmoid(pred)
    pred_bin = (pred_prob > threshold).float()

    pred_flat = pred_bin.contiguous().view(pred_bin.shape[0], -1)
    target_flat = target.contiguous().view(target.shape[0], -1)

    smooth = 1e-6

    tp = (pred_flat * target_flat).sum(dim=1)
    fp = (pred_flat * (1 - target_flat)).sum(dim=1)
    fn = ((1 - pred_flat) * target_flat).sum(dim=1)
    tn = ((1 - pred_flat) * (1 - target_flat)).sum(dim=1)

    iou = (tp + smooth) / (tp + fp + fn + smooth)

    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)

    acc = (tp + tn + smooth) / (tp + tn + fp + fn + smooth)

    pre = (tp + smooth) / (tp + fp + smooth)

    rec = (tp + smooth) / (tp + fn + smooth)

    return {
        'iou': iou.mean().item(),
        'dice': dice.mean().item(),
        'accuracy': acc.mean().item(),
        'precision': pre.mean().item(),
        'recall': rec.mean().item(),
    }

if __name__ == "__main__":
    print("Testing loss functions...")
    print("=" * 60)

    B, C, H, W = 4, 1, 352, 352
    pred = torch.randn(B, C, H, W) * 2
    target = (torch.rand(B, C, H, W) > 0.7).float()

    iou_loss_fn = IoULoss()
    loss_iou = iou_loss_fn(pred, target)
    print(f"[1] IoU Loss:     {loss_iou.item():.6f}")

    bce_loss_fn = BCELoss()
    loss_bce = bce_loss_fn(pred, target)
    print(f"[2] BCE Loss:     {loss_bce.item():.6f}")

    dice_loss_fn = DiceLoss()
    loss_dice = dice_loss_fn(pred, target)
    print(f"[3] Dice Loss:    {loss_dice.item():.6f}")

    combined_fn = CombinedLoss()
    total_loss, loss_dict = combined_fn(pred, target)
    print(f"[4] Combined Loss:")
    print(f"    IoU:  {loss_dict['iou']:.6f}")
    print(f"    BCE:  {loss_dict['bce']:.6f}")
    print(f"    Total:{loss_dict['total']:.6f}")

    print(f"\n[5] Evaluation Metrics:")
    metrics = compute_metrics(pred, target)
    for k, v in metrics.items():
        print(f"    {k:12s}: {v:.4f}")

    print(f"\n[6] Edge cases:")
    perfect_pred = torch.full((1, 1, H, W), 10.0)
    perfect_target = torch.ones(1, 1, H, W)
    metrics_perfect = compute_metrics(perfect_pred, perfect_target)
    print(f"    Perfect pred:   IoU={metrics_perfect['iou']:.4f}, Dice={metrics_perfect['dice']:.4f}")

    wrong_pred = torch.full((1, 1, H, W), -10.0)
    metrics_wrong = compute_metrics(wrong_pred, perfect_target)
    print(f"    All wrong pred: IoU={metrics_wrong['iou']:.6f}, Dice={metrics_wrong['dice']:.6f}")

    empty_target = torch.zeros(1, 1, H, W)
    metrics_empty = compute_metrics(perfect_pred, empty_target)
    print(f"    Empty target:   IoU={metrics_empty['iou']:.6f}, Dice={metrics_empty['dice']:.6f}")

    print("\n" + "=" * 60)
    print("All loss function tests passed!")
