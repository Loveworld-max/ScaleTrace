import math
import copy
import torch
from torch import nn
import torch.nn.functional as F
from public_trunk import PublicCLIP
from ssid_decoder import SignedScaleInnovationDecoder

LAYERS = [6, 12, 18, 24]


class Trunk(PublicCLIP):
    def __init__(self, path):
        super().__init__(str(path))

    def forward(self, image, tokens, post, checkpointing=False, return_cls=False):
        # Public weights only; task tokens are inputs, so gradients pass through the frozen blocks.
        x = self.conv1(image)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        tok = tokens[None].expand(b, -1, -1).to(x.dtype)
        cls = self.class_embedding[None, None].expand(b, 1, -1).to(x.dtype)
        x = torch.cat([tok, cls, x], 1)
        pos = self.positional_embedding
        patch = F.interpolate(
            pos[1:].float().reshape(24, 24, 1024).permute(2, 0, 1)[None],
            (h, w),
            mode="bilinear",
            align_corners=False,
        )
        spatial = patch[0].permute(1, 2, 0).reshape(-1, 1024).to(x.dtype)
        p = torch.cat([pos[:1].expand(3, -1), spatial], 0).to(x.dtype)
        x = self.ln_pre(x + p)
        outs = []
        for i, block in enumerate(self.transformer.resblocks, 1):
            if checkpointing and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            if i in LAYERS:
                outs.append(post(x.float())[:, 3:])
        final = post(x.float())
        return (outs, final[:, :2], final[:, 2]) if return_cls else (outs, final[:, :2])


class Task(nn.Module):
    def __init__(self, trunk, seed):
        super().__init__()
        torch.manual_seed(seed)
        from utils.spatial_cross_attention import build_layer_adaptive_cross_attention
        from utils.feature_transform import FeatureTransformMLP

        self.tokens = nn.Parameter(torch.randn(2, 1024) * (0.1 / math.sqrt(1024)))
        self.post = copy.deepcopy(trunk.ln_post).float()
        self.post.requires_grad_(True)
        self.sca = build_layer_adaptive_cross_attention(
            LAYERS, 1024, num_anchors=4, dropout=0.1, res_scale_init=0.01
        )
        self.saf = nn.ModuleList(
            [FeatureTransformMLP(1024, 1024, 1024, 0.1) for _ in LAYERS]
        )


def compose(q, source):
    up = F.interpolate(
        q.reshape(20, 1, 37, 37).float(),
        (518, 518),
        mode="bilinear",
        align_corners=False,
    ).reshape(5, 4, 518, 518)
    layers = up[0]
    whole = 0.5 * layers.sum(0) + layers[1] + layers[2]
    local = F.interpolate(
        up[1:].reshape(16, 1, 518, 518),
        (311, 311),
        mode="bilinear",
        align_corners=False,
    ).reshape(4, 4, 311, 311)
    sums = 0
    cov = q.new_zeros(518, 518, dtype=torch.float32)
    for v, (y, x) in enumerate([(0, 0), (0, 207), (207, 0), (207, 207)]):
        sums = sums + F.pad(
            2 * (local[v, 1] + local[v, 2]), (x, 518 - x - 311, y, 518 - y - 311)
        )
        cov[y : y + 311, x : x + 311] += 1
    alpha = 0.25 if source == "mvtec" else 0.5
    return (1 - alpha) * whole + alpha * sums / cov


class ScaleTrace(nn.Module):
    def __init__(self, trunk, source, seed=111):
        super().__init__()
        self.source = source
        self.core = Task(trunk, seed)
        self.decoder = SignedScaleInnovationDecoder(feature_dim=1024, channels=16)

    def forward(self, trunk, x, base_only=False):
        x = torch.cat(
            [x]
            + [
                F.interpolate(
                    x[:, :, y : y + 311, x0 : x0 + 311],
                    (518, 518),
                    mode="bilinear",
                    align_corners=False,
                )
                for y, x0 in [(0, 0), (0, 207), (207, 0), (207, 207)]
            ]
        )
        fs, ts = trunk(x, self.core.tokens, self.core.post, checkpointing=self.training)
        anchors = self.core.sca(ts[:, 0], ts[:, 1], fs, LAYERS)
        feat = [self.core.saf[i](f).float() for i, f in enumerate(fs)]
        dirs = [
            F.normalize(a["anomaly"].float(), dim=-1)
            - F.normalize(a["normal"].float(), dim=-1)
            for a in anchors
        ]
        q = torch.stack(
            [
                (F.normalize(f, dim=-1) * dd[:, None]).sum(-1).reshape(5, 37, 37)
                for f, dd in zip(feat, dirs)
            ],
            1,
        )
        z = compose(q, self.source)
        if not base_only:
            z = self.decoder(feat, dirs, z)
        return z.reshape(1, 1, 518, 518)
