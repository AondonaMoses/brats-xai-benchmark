import torch
import torch.nn as nn
import torchvision.models as tvm


def build_resnet18(in_ch=4, num_classes=2):
    model = tvm.resnet18(weights=None)
    model.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7,
                            stride=2, padding=3, bias=False)
    model.fc = nn.Linear(512, num_classes)
    return model


def build_efficientnet(in_ch=4, num_classes=2):
    model = tvm.efficientnet_b0(weights=None)
    old = model.features[0][0]
    model.features[0][0] = nn.Conv2d(
        in_ch, old.out_channels,
        kernel_size=old.kernel_size, stride=old.stride,
        padding=old.padding, bias=False,
    )
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def build_vit(in_ch=4, num_classes=2):
    import timm
    return timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        in_chans=in_ch,
        num_classes=num_classes,
    )


CLASSIFIERS = {
    "resnet18":     build_resnet18,
    "efficientnet": build_efficientnet,
    "vit":          build_vit,
}


def get_classifier(name: str, in_ch: int = 4, num_classes: int = 2) -> nn.Module:
    if name not in CLASSIFIERS:
        raise ValueError(f"Unknown model: {name}. "
                         f"Choose from {list(CLASSIFIERS.keys())}")
    return CLASSIFIERS[name](in_ch=in_ch, num_classes=num_classes)




class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pad=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, padding=pad, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel, padding=pad, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool  = nn.MaxPool3d(2)
        self.conv  = ConvBnRelu(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose3d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = ConvBnRelu(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet3D(nn.Module):

    def __init__(self, in_ch: int = 4, out_ch: int = 3,
                 features: list = None):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.enc1 = ConvBnRelu(in_ch,       features[0])
        self.enc2 = Down(features[0], features[1])
        self.enc3 = Down(features[1], features[2])
        self.enc4 = Down(features[2], features[3])
        self.bot  = Down(features[3], features[3] * 2)

        self.dec4 = Up(features[3] * 2, features[3], features[3])
        self.dec3 = Up(features[3],     features[2], features[2])
        self.dec2 = Up(features[2],     features[1], features[1])
        self.dec1 = Up(features[1],     features[0], features[0])

        self.head = nn.Conv3d(features[0], out_ch, 1)

    def forward(self, x):
        e1  = self.enc1(x)
        e2  = self.enc2(e1)
        e3  = self.enc3(e2)
        e4  = self.enc4(e3)
        b   = self.bot(e4)
        d4  = self.dec4(b,  e4)
        d3  = self.dec3(d4, e3)
        d2  = self.dec2(d3, e2)
        d1  = self.dec1(d2, e1)
        return self.head(d1)


class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.Wg = nn.Conv3d(g_ch,     inter_ch, 1)
        self.Wx = nn.Conv3d(x_ch,     inter_ch, 1)
        self.psi = nn.Sequential(nn.Conv3d(inter_ch, 1, 1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        gate = self.relu(self.Wg(g) + self.Wx(x))
        alpha = self.psi(gate)
        return x * alpha


class AttUp(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up  = nn.ConvTranspose3d(in_ch, in_ch // 2, 2, stride=2)
        self.att = AttentionGate(in_ch // 2, skip_ch, skip_ch // 2)
        self.conv = ConvBnRelu(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x    = self.up(x)
        skip = self.att(x, skip)
        return self.conv(torch.cat([x, skip], dim=1))


class AttentionUNet3D(nn.Module):

    def __init__(self, in_ch: int = 4, out_ch: int = 3,
                 features: list = None):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.enc1 = ConvBnRelu(in_ch,       features[0])
        self.enc2 = Down(features[0], features[1])
        self.enc3 = Down(features[1], features[2])
        self.enc4 = Down(features[2], features[3])
        self.bot  = Down(features[3], features[3] * 2)

        self.dec4 = AttUp(features[3] * 2, features[3], features[3])
        self.dec3 = AttUp(features[3],     features[2], features[2])
        self.dec2 = AttUp(features[2],     features[1], features[1])
        self.dec1 = AttUp(features[1],     features[0], features[0])

        self.head = nn.Conv3d(features[0], out_ch, 1)

    def forward(self, x):
        e1  = self.enc1(x)
        e2  = self.enc2(e1)
        e3  = self.enc3(e2)
        e4  = self.enc4(e3)
        b   = self.bot(e4)
        d4  = self.dec4(b,  e4)
        d3  = self.dec3(d4, e3)
        d2  = self.dec2(d3, e2)
        d1  = self.dec1(d2, e1)
        return self.head(d1)


class TransformerBottleneck(nn.Module):
    def __init__(self, dim: int, depth: int = 6, heads: int = 8,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, D, H, W = x.shape
        tokens = x.flatten(2).permute(0, 2, 1)
        tokens = self.transformer(tokens)
        tokens = self.norm(tokens)
        return tokens.permute(0, 2, 1).reshape(B, C, D, H, W)


class TransUNet3D(nn.Module):

    def __init__(self, in_ch: int = 4, out_ch: int = 3,
                 features: list = None, tf_depth: int = 6):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.enc1 = ConvBnRelu(in_ch,       features[0])
        self.enc2 = Down(features[0], features[1])
        self.enc3 = Down(features[1], features[2])
        self.enc4 = Down(features[2], features[3])

        bot_ch = features[3] * 2
        self.bot_conv = Down(features[3], bot_ch)
        self.transformer = TransformerBottleneck(bot_ch, depth=tf_depth)

        self.dec4 = Up(bot_ch,       features[3], features[3])
        self.dec3 = Up(features[3],  features[2], features[2])
        self.dec2 = Up(features[2],  features[1], features[1])
        self.dec1 = Up(features[1],  features[0], features[0])

        self.head = nn.Conv3d(features[0], out_ch, 1)

    def forward(self, x):
        e1  = self.enc1(x)
        e2  = self.enc2(e1)
        e3  = self.enc3(e2)
        e4  = self.enc4(e3)
        b   = self.transformer(self.bot_conv(e4))
        d4  = self.dec4(b,  e4)
        d3  = self.dec3(d4, e3)
        d2  = self.dec2(d3, e2)
        d1  = self.dec1(d2, e1)
        return self.head(d1)


def build_swin_unetr(in_ch: int = 4, out_ch: int = 3):
    from monai.networks.nets import SwinUNETR
    import inspect
    sig = inspect.signature(SwinUNETR.__init__).parameters
    kwargs = dict(in_channels=in_ch, out_channels=out_ch,
                  feature_size=48, use_checkpoint=True)
    if "img_size" in sig:
        kwargs["img_size"] = (128, 128, 128)
    if "spatial_dims" in sig:
        kwargs["spatial_dims"] = 3
    return SwinUNETR(**kwargs)


SEGMENTERS = {
    "unet":         lambda cfg: UNet3D(in_ch=cfg["in_ch"], out_ch=cfg["out_ch"]),
    "att_unet":     lambda cfg: AttentionUNet3D(in_ch=cfg["in_ch"], out_ch=cfg["out_ch"]),
    "transunet":    lambda cfg: TransUNet3D(in_ch=cfg["in_ch"], out_ch=cfg["out_ch"]),
    "swin_unetr":   lambda cfg: build_swin_unetr(in_ch=cfg["in_ch"], out_ch=cfg["out_ch"]),
}


def get_segmenter(name: str, in_ch: int = 4, out_ch: int = 3) -> nn.Module:
    if name not in SEGMENTERS:
        raise ValueError(f"Unknown model: {name}. "
                         f"Choose from {list(SEGMENTERS.keys())}")
    return SEGMENTERS[name]({"in_ch": in_ch, "out_ch": out_ch})
