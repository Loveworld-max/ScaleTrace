from rgis import image_scores
import numpy as np
import torch
from network import compose, SignedScaleInnovationDecoder
from ssid_decoder import segmentation_loss

torch.set_num_threads(2)
torch.manual_seed(111)
q = torch.ones(5, 4, 37, 37)
base = compose(q, "mvtec")
torch.testing.assert_close(base, torch.full_like(base, 4.0))
decoder = SignedScaleInnovationDecoder(feature_dim=1024, channels=16)
assert sum(p.numel() for p in decoder.parameters()) == 82393
features = [torch.randn(5, 1369, 1024) for _ in range(4)]
directions = [torch.randn(5, 1024) for _ in features]
z = decoder(features, directions, base).reshape(1, 1, 518, 518)
target = torch.zeros_like(z)
target[:, :, 200:250, 200:250] = 1
loss = segmentation_loss(z, target)
loss.backward()
assert loss.isfinite() and all(
    p.grad is not None and p.grad.isfinite().all() for p in decoder.parameters()
)
print("Coverage, decoder and gradients passed.")


rng = np.random.default_rng(111)


def split():
    return (
        rng.normal(size=(16, 1024)),
        rng.normal(size=16),
        np.arange(16) % 2,
        np.repeat(["a", "b"], 8),
        rng.normal(size=(16, 3)),
    )


a, b, c = split(), split(), split()
pred = image_scores(a, b, c)
assert np.isfinite(pred).all()
np.testing.assert_allclose(pred, image_scores(a, b, (*c[:2], 1 - c[2], *c[3:])))
print("RGIS passed, including target label independence.")
