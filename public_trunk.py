"""Public CLIP visual tower only. No VisualAD imports, task weights or tokens."""

import torch
from torch import nn
from torch.nn import functional as F


class LN(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(x.dtype)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = LN(1024)
        self.ln_2 = LN(1024)
        self.attn = nn.MultiheadAttention(1024, 16)
        self.mlp = nn.ModuleDict(
            {"c_fc": nn.Linear(1024, 4096), "c_proj": nn.Linear(4096, 1024)}
        )

    def forward(self, x):
        b, n, c = x.shape
        y = self.ln_1(x)
        q, k, v = (
            F.linear(y, self.attn.in_proj_weight, self.attn.in_proj_bias)
            .reshape(b, n, 3, 16, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.attn.out_proj(y)
        y = self.mlp["c_fc"](self.ln_2(x))
        y = y * torch.sigmoid(1.702 * y)
        return x + self.mlp["c_proj"](y)


class PublicCLIP(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 1024, 14, 14, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(1024))
        self.positional_embedding = nn.Parameter(torch.empty(577, 1024))
        self.ln_pre = LN(1024)
        self.ln_post = LN(1024)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([Block() for _ in range(24)])
        self.proj = nn.Parameter(torch.empty(1024, 768))
        with open(path, "rb") as stream:
            public = torch.jit.load(stream, map_location="cpu").state_dict()
        state = {k[7:]: v for k, v in public.items() if k.startswith("visual.")}
        self.load_state_dict(state, strict=True)
        self.eval().requires_grad_(False)
        self.half().cuda() if torch.cuda.is_available() else self.float()
