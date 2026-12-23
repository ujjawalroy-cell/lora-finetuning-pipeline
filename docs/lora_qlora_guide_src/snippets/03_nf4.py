import torch
from scipy.stats import norm


def nf4_levels(offset: float = 0.9677083) -> torch.Tensor:
    """Build the 16 NF4 code values exactly like bitsandbytes does.

    8 quantiles for the positive half, 7 for the negative half, plus an
    exact zero; then normalise into [-1, 1].
    """
    pos = norm.ppf(torch.linspace(offset, 0.5, 9)[:-1].numpy()).tolist()
    neg = (-norm.ppf(torch.linspace(offset, 0.5, 8)[:-1].numpy())).tolist()
    v = torch.tensor(sorted(pos + [0.0] + neg))
    return v / v.abs().max()


NF4 = nf4_levels()


def quantize_nf4(w: torch.Tensor, block: int = 64):
    """Blockwise absmax quantisation to 4-bit NF4 codes."""
    flat = w.reshape(-1, block)                        # (n_blocks, 64)
    absmax = flat.abs().amax(dim=1, keepdim=True)      # one FP32 const / block
    normed = flat / absmax                             # now in [-1, 1]
    codes = (normed.unsqueeze(-1) - NF4).abs().argmin(-1).to(torch.uint8)
    # two 4-bit codes would be packed into one byte in a real kernel
    return codes, absmax


def dequantize_nf4(codes, absmax, shape):
    return (NF4[codes.long()] * absmax).reshape(shape)


def double_quantize(absmax: torch.Tensor, group: int = 256):
    """Quantise the FP32 block constants themselves to 8 bits (int8 here;
    bitsandbytes uses an 8-bit float code). Constants are mean-centred."""
    c = absmax.reshape(-1, group)
    mean = c.mean()
    c_centered = c - mean
    scale = c_centered.abs().amax(dim=1, keepdim=True) / 127      # c1 (FP32)
    q = torch.round(c_centered / scale).to(torch.int8)            # c2 (8-bit)
    return q, scale, mean


def double_dequantize(q, scale, mean):
    return (q.float() * scale + mean).reshape(-1, 1)


torch.manual_seed(0)
W = torch.randn(4096, 4096) * 0.02
codes, absmax = quantize_nf4(W)
q, scale, mean = double_quantize(absmax)
W_hat = dequantize_nf4(codes, double_dequantize(q, scale, mean), W.shape)

rel_err = (W - W_hat).norm() / W.norm()
bits = 4 + (8 * absmax.numel() + 32 * scale.numel()) / W.numel()
print(f"relative error: {rel_err:.4f}   storage: {bits:.3f} bits/param")
