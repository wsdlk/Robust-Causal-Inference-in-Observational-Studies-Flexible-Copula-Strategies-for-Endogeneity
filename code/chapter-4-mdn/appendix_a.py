from pathlib import Path

import torch
import numpy as np

sample = Path(__file__).resolve().parent / "estimation_results_seed_23"
p, w, y = (
    torch.from_numpy(np.load(sample / f"{name}.npy").ravel()).double()
    for name in ("P", "W", "Y")
)
fit = torch.load(
    sample / "optimal_model_AIC_params.pth", map_location="cpu", weights_only=True
)
weights = fit["pi"]
means = fit["mu"].reshape_as(weights)
scales = fit["sigmasq"].sqrt()
exposure = p[:, None].to(means.dtype)
component_cdfs = torch.distributions.Normal(means, scales).cdf(exposure)
cdf = (weights * component_cdfs).sum(dim=1)
control = torch.special.ndtri(cdf.clamp(1e-6, 1 - 1e-6).double())

baseline = torch.column_stack((torch.ones_like(p), p, w))
adjusted = torch.column_stack((baseline, control))
b0 = torch.linalg.lstsq(baseline, y).solution[1].item()
b1 = torch.linalg.lstsq(adjusted, y).solution[1].item()
print(f"K = {fit['K']}, n = {p.numel()}")
print(f"First observed CDF = {cdf[0]:.4f}, control = {control[0]:.4f}")
print(f"Uncorrected = {b0:.4f}, 2sCOPE-MDN = {b1:.4f}")
