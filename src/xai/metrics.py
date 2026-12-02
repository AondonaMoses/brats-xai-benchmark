import numpy as np
import torch


def overlap(saliency, mask, threshold=0.5):
    """Dice between the thresholded saliency map and the tumour mask."""
    if mask.sum() == 0:
        return float("nan")
    sal_bin  = (saliency >= threshold).astype(np.float32)
    mask_bin = (mask > 0).astype(np.float32)
    inter    = (sal_bin * mask_bin).sum()
    return float(2 * inter / (sal_bin.sum() + mask_bin.sum() + 1e-8))


def pointing_game(saliency, mask):
    if mask.sum() == 0:
        return float("nan")
    peak = np.unravel_index(saliency.argmax(), saliency.shape)
    return float(mask[peak] > 0)


def _top_k_mask(saliency, top_k_fraction, device):
    flat   = saliency.flatten()
    k      = max(1, int(top_k_fraction * len(flat)))
    thresh = np.partition(flat, -k)[-k]
    return torch.from_numpy((saliency >= thresh).astype(np.float32)).to(device)[None, None]


def faithfulness_classification(model, inputs, saliency, class_idx,
                                top_k_fraction=0.1, device="cuda"):
    """Drop in class probability after zeroing the top-k% most salient pixels."""
    with torch.no_grad():
        base = torch.softmax(model(inputs), dim=1)[0, class_idx].item()
        mask = _top_k_mask(saliency, top_k_fraction, device)
        pert = torch.softmax(model(inputs * (1 - mask)), dim=1)[0, class_idx].item()
    return base - pert


def faithfulness_segmentation(model, inputs, saliency, gt_mask, channel,
                              top_k_fraction=0.1, device="cuda"):
    """Drop in Dice after zeroing the top-k% most salient voxels."""
    if gt_mask.sum() == 0:
        return float("nan")

    def dice(pred, gt):
        pb = (pred >= 0.5).astype(np.float32)
        gb = (gt > 0).astype(np.float32)
        d  = pb.sum() + gb.sum()
        return float(2 * (pb * gb).sum() / (d + 1e-8)) if d > 0 else float("nan")

    with torch.no_grad():
        clean = torch.sigmoid(model(inputs))[0, channel].cpu().numpy()
        mask  = _top_k_mask(saliency, top_k_fraction, device)
        pert  = torch.sigmoid(model(inputs.clone() * (1 - mask)))[0, channel].cpu().numpy()

    base, after = dice(clean, gt_mask), dice(pert, gt_mask)
    if np.isnan(base) or np.isnan(after):
        return float("nan")
    return base - after
