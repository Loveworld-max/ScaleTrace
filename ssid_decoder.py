"""Signed scale residual decoder and segmentation objective."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SignedScaleInnovationDecoder(nn.Module):
    def __init__(
        self,
        feature_dim=768,
        channels=16,
        canvas=74,
        output_size=518,
        residual_limit=2.0,
    ):
        super().__init__()
        if min(feature_dim, channels, canvas, output_size) <= 0:
            raise ValueError("Dimensions must be positive")
        if residual_limit <= 0:
            raise ValueError("residual_limit must be positive")
        self.feature_dim = feature_dim
        self.channels = channels
        self.canvas = canvas
        self.output_size = output_size
        self.residual_limit = residual_limit
        self.projects = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(feature_dim),
                    nn.Linear(feature_dim, channels),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )
        # Each sign has its own competition, including a zero-valued null route.
        self.routes = nn.ModuleList(
            [nn.Conv2d(3 * channels + 2, 2, 1) for _ in range(4)]
        )
        self.layer_encoders = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(4 * channels + 7, channels, 1), nn.GELU())
                for _ in range(4)
            ]
        )
        total = 4 * channels
        self.decoder = nn.Sequential(
            nn.Conv2d(total, total, 3, padding=1, groups=total),
            nn.GELU(),
            nn.Conv2d(total, 2 * channels, 1),
            nn.GELU(),
        )
        self.detail = nn.Sequential(
            nn.Conv2d(2 * channels, 2 * channels, 3, padding=1, groups=2 * channels),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1),
            nn.GELU(),
        )
        self.residual_head = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        grid, valid, edge = self._geometry(canvas)
        self.register_buffer("grid", grid)
        self.register_buffer("valid", valid)
        self.register_buffer("edge", edge)

    @staticmethod
    def _geometry(canvas):
        coords = (torch.arange(canvas, dtype=torch.float32) + 0.5) * 518 / canvas
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        grids, masks, edges = [], [], []
        for y, x, size in [
            (0, 0, 518),
            (0, 0, 311),
            (0, 207, 311),
            (207, 0, 311),
            (207, 207, 311),
        ]:
            gx, gy = (xx - x) / size, (yy - y) / size
            mask = (gx >= 0) & (gx <= 1) & (gy >= 0) & (gy <= 1)
            boundary = 2 * torch.minimum(
                torch.minimum(gx, 1 - gx), torch.minimum(gy, 1 - gy)
            ).clamp(0, 0.5)
            grids.append(torch.stack([2 * gx - 1, 2 * gy - 1], -1))
            masks.append(mask[None])
            edges.append(boundary[None] * mask)
        return torch.stack(grids), torch.stack(masks), torch.stack(edges)

    def align(self, values):
        """[B,5,C,h,w] -> physical full-image canvas; invalid values are zero."""
        b, views, c, h, w = values.shape
        if views != 5:
            raise ValueError("Expected whole image followed by four crops")
        sampled = F.grid_sample(
            values.reshape(b * 5, c, h, w).float(),
            self.grid[None]
            .expand(b, -1, -1, -1, -1)
            .reshape(b * 5, self.canvas, self.canvas, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).reshape(b, 5, c, self.canvas, self.canvas)
        return sampled * self.valid[None]

    @staticmethod
    def _signed_route(logits, eligible, value):
        # No candidate is forced through when all crop evidence has the other sign.
        masked = logits.masked_fill(~eligible, -torch.inf)
        null = torch.zeros_like(masked[:, :1])
        weights = torch.cat([masked, null], dim=1).softmax(dim=1)[:, :4]
        return (weights * value).sum(dim=1), weights

    def forward(
        self,
        features: Sequence[Tensor],
        directions: Sequence[Tensor],
        base_logits: Tensor,
        return_diagnostics=False,
    ):
        """Features: four [B,5,n*n,D], directions: four [B,5,D].

        For existing single-image FrozenCore, [5,n*n,D] and [5,D] are
        accepted too. Output always has [B,1,output_size,output_size] shape.
        Frozen feature tensors must be detached by the caller.
        """
        if len(features) != 4 or len(directions) != 4:
            raise ValueError("Expected layers 6,12,18,24, in that order")
        if features[0].ndim == 3:
            features = [f[None] for f in features]
            directions = [d[None] for d in directions]
        b = features[0].shape[0]
        if base_logits.ndim == 2:
            base_logits = base_logits[None, None]
        if base_logits.shape != (b, 1, self.output_size, self.output_size):
            raise ValueError("Pass exact parent logits at the configured output size")
        valid = self.valid[None]
        crop_valid = valid[:, 1:]
        coverage = crop_valid.float().mean(dim=1).expand(b, -1, -1, -1)
        encoded, diagnostics = [], []
        for layer, (f, d) in enumerate(zip(features, directions)):
            if f.ndim != 4 or d.ndim != 3:
                raise ValueError("Incorrect feature or direction rank")
            n = int(f.shape[2] ** 0.5)
            if (
                f.shape[:2] != (b, 5)
                or f.shape[2] != n * n
                or f.shape[3] != self.feature_dim
                or d.shape != (b, 5, self.feature_dim)
            ):
                raise ValueError("Incompatible view, grid, or embedding dimensions")
            z = self.projects[layer](f.float()).permute(0, 1, 3, 2)
            z = self.align(z.reshape(b, 5, self.channels, n, n))
            # d is normalized anomaly anchor minus normalized normal anchor.
            # Do not normalize d again: its norm is part of the teacher evidence.
            q = (F.normalize(f.float(), dim=-1) * d.float()[:, :, None]).sum(-1)
            q = self.align(q.reshape(b, 5, 1, n, n))
            whole_z, whole_q = z[:, :1], q[:, :1]
            dz = z[:, 1:] - whole_z
            dq = q[:, 1:] - whole_q
            edge = self.edge[None, 1:].expand(b, -1, -1, -1, -1)
            route_inputs = torch.cat(
                [whole_z.expand(-1, 4, -1, -1, -1), dz, dz.abs(), dq, edge], dim=2
            )
            scores = self.routes[layer](
                route_inputs.reshape(
                    b * 4, 3 * self.channels + 2, self.canvas, self.canvas
                )
            ).reshape(b, 4, 2, self.canvas, self.canvas)
            pos_value = torch.cat([dz, dq.relu()], dim=2)
            neg_value = torch.cat([dz, (-dq).relu()], dim=2)
            pos, wp = self._signed_route(
                scores[:, :, :1], crop_valid & (dq > 0), pos_value
            )
            neg, wn = self._signed_route(
                scores[:, :, 1:], crop_valid & (dq < 0), neg_value
            )
            count = valid.float().sum(dim=1).clamp_min(1)
            mean_z = z.sum(dim=1) / count
            mean_q = q.sum(dim=1) / count
            max_pos = (dq.relu() * crop_valid).amax(dim=1)
            max_neg = ((-dq).relu() * crop_valid).amax(dim=1)
            descriptor = torch.cat(
                [
                    whole_z[:, 0],
                    mean_z,
                    pos,
                    neg,
                    whole_q[:, 0],
                    mean_q,
                    max_pos,
                    max_neg,
                    coverage,
                ],
                dim=1,
            )
            encoded.append(self.layer_encoders[layer](descriptor))
            if return_diagnostics:
                diagnostics.append(
                    dict(
                        positive_mass=wp.sum(dim=1).detach(),
                        negative_mass=wn.sum(dim=1).detach(),
                        positive_eligible=(crop_valid & (dq > 0)).sum(dim=1).detach(),
                        negative_eligible=(crop_valid & (dq < 0)).sum(dim=1).detach(),
                    )
                )
        hidden = self.decoder(torch.cat(encoded, dim=1))
        hidden = F.interpolate(
            hidden.float(),
            (2 * self.canvas, 2 * self.canvas),
            mode="bilinear",
            align_corners=False,
        )
        raw = self.residual_head(self.detail(hidden)).float()
        correction = self.residual_limit * torch.tanh(raw)
        correction = F.interpolate(
            correction,
            (self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
        result = base_logits.float() + correction
        return (result, diagnostics) if return_diagnostics else result


def segmentation_loss(logits, mask):
    """Initial recipe: per-image foreground/background-balanced BCE + soft Dice.

    This is a practical seed objective, not a claim of a new loss. Ranking loss
    should be tried only after the architecture's first short screening run.
    """
    if logits.shape != mask.shape:
        raise ValueError("Mask and logits must have identical shapes")
    mask = mask.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), mask, reduction="none")
    dims = (1, 2, 3)
    pos, neg = mask.sum(dims), (1 - mask).sum(dims)
    foreground = (bce * mask).sum(dims) / pos.clamp_min(1)
    background = (bce * (1 - mask)).sum(dims) / neg.clamp_min(1)
    balanced = torch.where(pos > 0, 0.5 * (foreground + background), background)
    prob = logits.float().sigmoid()
    dice = 1 - (2 * (prob * mask).sum(dims) + 1) / (prob.sum(dims) + pos + 1)
    return (balanced + dice).mean()
