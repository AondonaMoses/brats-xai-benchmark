import numpy as np
import torch
import torch.nn.functional as F


def classifier_target_layer(model, model_name):
    if model_name == "resnet18":
        return model.layer4[-1]
    if model_name == "efficientnet":
        return model.features[-1]
    if model_name == "vit":
        return model.blocks[-1].norm1
    raise ValueError(f"Unknown model: {model_name}")


def segmenter_target_layer(model, model_name):
    if model_name in ("unet", "att_unet"):
        return model.bot
    if model_name == "transunet":
        return model.transformer.norm
    if model_name == "swin_unetr":
        return model.swinViT.layers4[-1].blocks[-1].norm2
    raise ValueError(f"Unknown model: {model_name}")


def _minmax(x):
    mn, mx = x.min(), x.max()
    return ((x - mn) / (mx - mn + 1e-8)).astype(np.float32)


class _HookedCAM:
    def __init__(self, model, target_layer, mode="gradcam"):
        if mode not in ("gradcam", "gradcampp"):
            raise ValueError(f"Unknown mode: {mode}")
        self.model = model
        self.mode  = mode
        self._act  = None
        self._grad = None
        self._hooks = [
            target_layer.register_forward_hook(
                lambda _, __, out: setattr(self, "_act", out.detach())),
            target_layer.register_full_backward_hook(
                lambda _, __, grad_out: setattr(self, "_grad", grad_out[0].detach())),
        ]

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _weights(self, act, grad, dims):
        if self.mode == "gradcam":
            return grad.mean(dim=dims, keepdim=True)
        g2 = grad ** 2
        g3 = grad ** 3
        alpha = g2 / (2 * g2 + (act * g3).sum(dim=dims, keepdim=True) + 1e-7)
        return (F.relu(grad) * alpha).mean(dim=dims, keepdim=True)


class GradCAM2D(_HookedCAM):
    """Grad-CAM / Grad-CAM++ for 2D classifiers. Returns an (H, W) map in [0, 1]."""

    def __call__(self, inputs, class_idx):
        self.model.zero_grad()
        self.model(inputs)[0, class_idx].backward()

        act, grad = self._act, self._grad
        size = inputs.shape[2:]
        if act is None or grad is None:
            return np.zeros(size, dtype=np.float32)

        if act.dim() == 4:
            w   = self._weights(act, grad, dims=(2, 3))
            cam = F.relu((w * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()
        elif act.dim() == 3:
            w      = grad.abs().mean(dim=-1)
            tokens = (w * act.norm(dim=-1))[0, 1:]
            n      = int(tokens.shape[0] ** 0.5)
            if n * n == tokens.shape[0]:
                cam = tokens.reshape(n, n).cpu().numpy()
            else:
                flat = tokens.cpu().numpy()
                cam  = np.interp(np.linspace(0, len(flat) - 1, size[0] * size[1]),
                                 np.arange(len(flat)), flat).reshape(size)
            t   = torch.from_numpy(cam.astype(np.float32))[None, None]
            cam = F.interpolate(t, size=size, mode="bilinear",
                                align_corners=False).squeeze().numpy()
        else:
            cam = np.ones(size, dtype=np.float32)

        return _minmax(cam)


class GradCAM3D(_HookedCAM):
    """Grad-CAM / Grad-CAM++ for 3D segmenters, targeting one output channel."""

    def __call__(self, inputs, channel):
        self.model.zero_grad()
        self.model(inputs)[0, channel].sum().backward()

        act, grad = self._act, self._grad
        D, H, W = inputs.shape[2:]
        if act is None or grad is None:
            return np.zeros((D, H, W), dtype=np.float32)

        if act.dim() == 5:
            w   = self._weights(act, grad, dims=(2, 3, 4))
            cam = F.relu((w * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(D, H, W), mode="trilinear", align_corners=False)
            cam = cam.squeeze().cpu().numpy()
        elif act.dim() == 3:
            w      = grad.abs().mean(dim=-1)
            tokens = (w * act.norm(dim=-1))[0].cpu().numpy()
            cam    = self._tokens_to_volume(tokens, (D, H, W))
        else:
            cam = np.ones((D, H, W), dtype=np.float32)

        mn, mx = cam.min(), cam.max()
        if mx > mn:
            cam = (cam - mn) / (mx - mn)
        return cam.astype(np.float32)

    @staticmethod
    def _tokens_to_volume(tokens, shape):
        n = tokens.shape[0]
        for pd in range(1, n + 1):
            if n % pd:
                continue
            ph = int((n // pd) ** 0.5)
            if ph * ph == n // pd:
                t = torch.from_numpy(tokens.reshape(pd, ph, ph).astype(np.float32))[None, None]
                return F.interpolate(t, size=shape, mode="trilinear",
                                     align_corners=False).squeeze().numpy()
        return np.interp(np.linspace(0, n - 1, int(np.prod(shape))),
                         np.arange(n), tokens).reshape(shape)


def rise(model, inputs, class_idx, n_masks=500, mask_size=8, p=0.5, device="cuda"):
    _, _, H, W = inputs.shape
    sal = torch.zeros(H, W, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(n_masks):
            coarse = (torch.rand(1, 1, mask_size, mask_size) < p).float()
            mask   = F.interpolate(coarse, size=(H, W), mode="bilinear",
                                   align_corners=False).to(device)
            prob   = torch.softmax(model(inputs * mask), dim=1)[0, class_idx].item()
            sal   += prob * mask.squeeze()
    return _minmax(sal.cpu().numpy() / n_masks)
