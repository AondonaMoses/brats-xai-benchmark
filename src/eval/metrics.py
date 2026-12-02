import numpy as np
import torch
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree


def dice_score(pred: torch.Tensor, target: torch.Tensor,
               smooth: float = 1e-5) -> np.ndarray:
    pred   = (pred > 0.5).float()
    inter  = (pred * target).sum(dim=(0, 2, 3, 4))
    union  = pred.sum(dim=(0, 2, 3, 4)) + target.sum(dim=(0, 2, 3, 4))
    dsc    = ((2.0 * inter + smooth) / (union + smooth)).cpu().numpy()
    dsc    = np.atleast_1d(dsc)

    gt_sum = target.sum(dim=(0, 2, 3, 4)).cpu().numpy()
    dsc[gt_sum == 0] = np.nan
    return dsc


def iou_score(pred: torch.Tensor, target: torch.Tensor,
              smooth: float = 1e-5) -> np.ndarray:
    pred   = (pred > 0.5).float()
    inter  = (pred * target).sum(dim=(0, 2, 3, 4))
    union  = (pred + target - pred * target).sum(dim=(0, 2, 3, 4))
    iou    = ((inter + smooth) / (union + smooth)).cpu().numpy()
    iou    = np.atleast_1d(iou)

    gt_sum = target.sum(dim=(0, 2, 3, 4)).cpu().numpy()
    iou[gt_sum == 0] = np.nan
    return iou


def _surface_distances(pred_bin: np.ndarray,
                       target_bin: np.ndarray) -> np.ndarray:
    struct = generate_binary_structure(3, 1)

    def border(mask):
        return mask ^ binary_erosion(mask, structure=struct, border_value=1)

    pred_border   = border(pred_bin)
    target_border = border(target_bin)

    coords_pred   = np.argwhere(pred_border).astype(float)
    coords_target = np.argwhere(target_border).astype(float)

    if len(coords_pred) == 0 or len(coords_target) == 0:
        return np.array([np.nan])

    dists, _ = cKDTree(coords_target).query(coords_pred)
    return dists


def hausdorff95(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    pred_np   = (pred > 0.5).numpy().astype(bool)
    target_np = target.numpy().astype(bool)
    B, C      = pred_np.shape[:2]
    hd95      = np.full(C, np.nan)

    for c in range(C):
        if not target_np[:, c].any():
            continue
        vals = []
        for b in range(B):
            if not pred_np[b, c].any() or not target_np[b, c].any():
                continue
            d = _surface_distances(pred_np[b, c], target_np[b, c])
            if not np.isnan(d).all():
                vals.append(np.percentile(d, 95))
        if vals:
            hd95[c] = float(np.mean(vals))

    return hd95


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    regions = ["WT", "TC", "ET"]
    dsc  = dice_score(pred, target)
    iou  = iou_score(pred, target)
    hd95 = hausdorff95(pred, target)

    metrics = {}
    for i, r in enumerate(regions):
        metrics[f"dsc_{r}"]  = float(dsc[i])   if not np.isnan(dsc[i])  else float("nan")
        metrics[f"iou_{r}"]  = float(iou[i])   if not np.isnan(iou[i])  else float("nan")
        metrics[f"hd95_{r}"] = float(hd95[i])  if not np.isnan(hd95[i]) else float("nan")

    metrics["dsc_mean"]  = float(np.nanmean(dsc))
    metrics["iou_mean"]  = float(np.nanmean(iou))
    metrics["hd95_mean"] = float(np.nanmean(hd95))
    return metrics


class DiceLoss(torch.nn.Module):

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred  = torch.sigmoid(pred)
        inter = (pred * target).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
        dsc   = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dsc.mean()


class DiceBCELoss(torch.nn.Module):

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.dice = DiceLoss(smooth)
        self.bce  = torch.nn.BCEWithLogitsLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice(pred, target) + self.bce(pred, target)
