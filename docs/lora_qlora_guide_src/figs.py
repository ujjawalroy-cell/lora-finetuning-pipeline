"""Generate all figures for the LoRA / QLoRA guide."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch
from scipy.stats import norm

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

FROZEN = "#8C9AAB"
TRAIN = "#E8833A"
QUANT = "#7A5AF8"
BLUE = "#2F6FDE"
INK = "#1F2937"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#9CA3AF",
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})

NF4 = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
                0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                0.7229568362236023, 1.0])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc, ec=None, fs=11, tc="white", lw=1.5, style="round,pad=0.02,rounding_size=0.15"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec or fc, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, p, q, color=INK, lw=1.6, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw, linestyle=ls))


# ---------------------------------------------------------------- Fig 1: architecture
def fig_architecture():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    ax = axes[0]
    ax.set_title("(a) Full fine-tuning", fontsize=13, color=INK, pad=8)
    box(ax, 3.5, 0.4, 3, 1.0, r"input  $x \in \mathbb{R}^{k}$", "#E5E7EB", tc=INK)
    box(ax, 2.0, 3.0, 6, 3.6, "Pretrained weight $W$\n$d \\times k$\n\nevery entry receives\na gradient (trainable)", TRAIN, fs=12)
    box(ax, 3.5, 8.4, 3, 1.0, r"output  $h = Wx$", "#E5E7EB", tc=INK)
    arrow(ax, (5, 1.45), (5, 2.95)); arrow(ax, (5, 6.65), (5, 8.35))

    ax = axes[1]
    ax.set_title("(b) LoRA", fontsize=13, color=INK, pad=8)
    box(ax, 3.5, 0.4, 3, 1.0, r"input  $x \in \mathbb{R}^{k}$", "#E5E7EB", tc=INK)
    box(ax, 0.4, 3.0, 4.2, 3.6, "Pretrained weight $W_0$\n$d \\times k$\n\nFROZEN\n(no gradient)", FROZEN, fs=12)
    # A : k -> r (wide bottom, narrow top)
    ax.add_patch(Polygon([[5.4, 3.0], [9.6, 3.0], [8.3, 4.5], [6.7, 4.5]], closed=True, fc=TRAIN, ec=TRAIN))
    ax.text(7.5, 3.7, r"$A \in \mathbb{R}^{r\times k}$", ha="center", va="center", color="white", fontsize=11)
    ax.text(9.75, 3.4, r"$A \sim \mathcal{N}(0,\sigma^2)$", fontsize=9.5, color=INK)
    # B : r -> d (narrow bottom, wide top)
    ax.add_patch(Polygon([[6.7, 5.1], [8.3, 5.1], [9.6, 6.6], [5.4, 6.6]], closed=True, fc=TRAIN, ec=TRAIN))
    ax.text(7.5, 5.9, r"$B \in \mathbb{R}^{d\times r}$", ha="center", va="center", color="white", fontsize=11)
    ax.text(9.75, 6.2, r"$B = 0$", fontsize=9.5, color=INK)
    ax.text(8.45, 4.75, "rank $r$ bottleneck", fontsize=9, color=INK, va="center")
    arrow(ax, (7.5, 4.5), (7.5, 5.1))
    # sum
    ax.add_patch(Circle((5, 7.6), 0.38, fc="white", ec=INK, lw=1.6))
    ax.text(5, 7.6, "+", ha="center", va="center", fontsize=16, color=INK)
    box(ax, 3.5, 8.65, 3, 0.95, r"$h = W_0x + \frac{\alpha}{r}BAx$", "#E5E7EB", tc=INK)
    arrow(ax, (5, 1.45), (2.5, 2.95)); arrow(ax, (5, 1.45), (7.5, 2.95))
    arrow(ax, (2.5, 6.65), (4.7, 7.4)); arrow(ax, (7.5, 6.65), (5.3, 7.4))
    ax.text(6.9, 7.25, r"$\times\,\frac{\alpha}{r}$", fontsize=11, color=INK)
    arrow(ax, (5, 7.98), (5, 8.62))
    save(fig, "fig1_architecture.png")


# ---------------------------------------------------------------- Fig 2: decomposition shapes
def fig_decomposition():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 15); ax.set_ylim(-1.6, 5); ax.axis("off")
    ax.add_patch(plt.Rectangle((0.3, 0.3), 4, 4, fc=TRAIN, alpha=0.25, ec=TRAIN, lw=2))
    ax.text(2.3, 2.3, r"$\Delta W$", fontsize=26, ha="center", va="center", color=INK)
    ax.text(2.3, 4.55, r"$k$", ha="center", fontsize=13); ax.text(0.05, 2.3, r"$d$", va="center", fontsize=13)
    ax.text(5.0, 2.3, "=", fontsize=30, ha="center", va="center")
    ax.add_patch(plt.Rectangle((6.0, 0.3), 0.5, 4, fc=TRAIN, ec=TRAIN, lw=2))
    ax.text(6.25, 2.3, r"$B$", fontsize=16, ha="center", va="center", color="white")
    ax.text(6.25, 4.55, r"$r$", ha="center", fontsize=13); ax.text(5.75, 2.3, r"$d$", va="center", fontsize=13)
    ax.text(7.2, 2.3, r"$\times$", fontsize=26, ha="center", va="center")
    ax.add_patch(plt.Rectangle((8.0, 3.8), 4, 0.5, fc=TRAIN, ec=TRAIN, lw=2))
    ax.text(10.0, 4.05, r"$A$", fontsize=16, ha="center", va="center", color="white")
    ax.text(10.0, 4.55, r"$k$", ha="center", fontsize=13); ax.text(7.75, 4.05, r"$r$", va="center", fontsize=13)
    ax.text(12.4, 3.0, "Example:  d = k = 4096,  r = 8", fontsize=12, color=INK)
    ax.text(12.4, 2.3, "ΔW (dense):   16,777,216 params", fontsize=11.5, color=INK)
    ax.text(12.4, 1.7, "B + A (LoRA):       65,536 params", fontsize=11.5, color=TRAIN, fontweight="bold")
    ax.text(12.4, 1.1, "→ 256× fewer  (0.39%)", fontsize=11.5, color=INK)
    ax.text(7.5, -1.0, r"rank$(BA)\leq r$ : the update can only move the weights inside an r-dimensional subspace",
            fontsize=12, ha="center", color=INK)
    save(fig, "fig2_decomposition.png")


# ---------------------------------------------------------------- Fig 3: spectrum
def fig_spectrum():
    rng = np.random.default_rng(0)
    d = 512
    true_r = 8
    U, _ = np.linalg.qr(rng.normal(size=(d, true_r)))
    V, _ = np.linalg.qr(rng.normal(size=(d, true_r)))
    s = np.array([10, 7, 5, 3.5, 2.5, 1.8, 1.2, 0.9])
    dW = U @ np.diag(s) @ V.T + 0.004 * rng.normal(size=(d, d))
    R = rng.normal(size=(d, d)) / np.sqrt(d)
    sv_dw = np.linalg.svd(dW, compute_uv=False)
    sv_r = np.linalg.svd(R, compute_uv=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    n = 64
    ax = axes[0]
    ax.plot(np.arange(1, n + 1), sv_dw[:n] / sv_dw[0], "o-", color=TRAIN, ms=4, label="fine-tuning update ΔW (low intrinsic rank)")
    ax.plot(np.arange(1, n + 1), sv_r[:n] / sv_r[0], "s-", color=FROZEN, ms=3, label="random dense matrix (full rank)")
    ax.set_yscale("log"); ax.set_xlabel("singular value index i"); ax.set_ylabel(r"$\sigma_i / \sigma_1$  (log)")
    ax.set_title("Singular value spectrum", fontsize=12); ax.legend(fontsize=9, frameon=False)
    ax.axvline(true_r, color=INK, ls=":", lw=1); ax.text(true_r + 1, 2e-2, "sharp drop after\na handful of directions", fontsize=9)
    ax = axes[1]
    e_dw = np.cumsum(sv_dw ** 2) / np.sum(sv_dw ** 2)
    e_r = np.cumsum(sv_r ** 2) / np.sum(sv_r ** 2)
    ax.plot(np.arange(1, n + 1), e_dw[:n] * 100, color=TRAIN, lw=2.2, label="ΔW")
    ax.plot(np.arange(1, n + 1), e_r[:n] * 100, color=FROZEN, lw=2.2, label="random matrix")
    ax.set_xlabel("rank r kept"); ax.set_ylabel("% of energy captured  (‖·‖²_F)")
    ax.set_title("Best rank-r approximation (Eckart–Young)", fontsize=12); ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(0, 102)
    ax.annotate(f"r = 8 keeps {e_dw[7]*100:.1f}%", xy=(8, e_dw[7] * 100), xytext=(20, 70),
                arrowprops=dict(arrowstyle="->", color=INK), fontsize=10)
    fig.text(0.5, -0.03, "Illustrative synthetic example (d = 512): an update with a few dominant directions vs. an unstructured random matrix.",
             ha="center", fontsize=9, color="#6B7280")
    fig.tight_layout()
    save(fig, "fig3_spectrum.png")


# ---------------------------------------------------------------- Fig 4: params vs rank
def fig_params():
    L, d, ff = 32, 4096, 11008
    per_r = L * (4 * (d + d) + 2 * (d + ff) + (ff + d))
    total = 6.74e9
    ranks = [4, 8, 16, 32, 64, 128, 256]
    vals = [per_r * r for r in ranks]
    fig, ax = plt.subplots(figsize=(11, 4.3))
    bars = ax.bar([str(r) for r in ranks], vals, color=TRAIN)
    ax.axhline(total, color=FROZEN, lw=2, ls="--")
    ax.text(6.4, total * 1.25, "full fine-tuning: 6.74 B trainable", ha="right", color=INK, fontsize=10)
    ax.set_yscale("log"); ax.set_ylim(5e6, 3e10)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.2, f"{v/1e6:.0f}M\n({v/total*100:.2f}%)", ha="center", fontsize=9)
    ax.set_xlabel("LoRA rank r"); ax.set_ylabel("trainable parameters (log)")
    ax.set_title("Trainable parameters for a 7B Llama-style model, LoRA on all 7 linear projections × 32 layers", fontsize=11.5)
    save(fig, "fig4_params.png")
    return per_r


# ---------------------------------------------------------------- Fig 5: memory
def fig_memory():
    P = 6.74e9
    lora = 40e6  # r=16 all linear
    GB = 1e9
    labels = ["Full fine-tuning\n(BF16 + AdamW)", "LoRA\n(BF16 base, r=16)", "QLoRA\n(NF4 + DQ base, r=16)"]
    weights = [P * 2 / GB, P * 2 / GB + lora * 2 / GB, P * (4 + 0.127) / 8 / GB + lora * 2 / GB]
    master = [P * 4 / GB, lora * 4 / GB, lora * 4 / GB]
    grads = [P * 2 / GB, lora * 2 / GB, lora * 2 / GB]
    opt = [P * 8 / GB, lora * 8 / GB, lora * 8 / GB]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(3)
    b = np.zeros(3)
    for vals, lab, c in [(weights, "model weights", FROZEN), (master, "FP32 master copy (trainable)", "#4B5563"),
                         (grads, "gradients", BLUE), (opt, "AdamW states (m, v)", TRAIN)]:
        ax.bar(x, vals, bottom=b, color=c, label=lab, width=0.55)
        b += np.array(vals)
    for i, t in enumerate(b):
        ax.text(i, t + 2, f"≈ {t:.1f} GB", ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("GPU memory (GB)"); ax.set_ylim(0, 125)
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("Static memory to fine-tune a 7B model (activations, KV and CUDA overhead excluded)", fontsize=11.5)
    save(fig, "fig5_memory.png")
    return b


# ---------------------------------------------------------------- Fig 6: NF4 levels
def fig_nf4():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(20000, 64))
    wn = (w / np.abs(w).max(axis=1, keepdims=True)).ravel()
    int4 = np.linspace(-1, 1, 16)
    def bucket(x, lv):
        return np.abs(x[:, None] - lv[None, :]).argmin(axis=1)
    nf_counts = np.bincount(bucket(wn[:400000], NF4), minlength=16) / 400000
    in_counts = np.bincount(bucket(wn[:400000], int4), minlength=16) / 400000

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    ax.hist(wn, bins=200, density=True, color="#D1D5DB", label="weights / absmax(block)")
    for i, q in enumerate(NF4):
        ax.axvline(q, color=QUANT, lw=1.4, ymax=0.92, label="NF4 levels" if i == 0 else None)
    for i, q in enumerate(int4):
        ax.plot([q], [-0.07], marker="|", color=TRAIN, ms=14, mew=2, label="uniform INT4 levels" if i == 0 else None)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-0.15, None)
    ax.set_title("Quantization levels vs. weight distribution", fontsize=12)
    ax.set_xlabel("normalized weight value"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1]
    xx = np.arange(16)
    ax.bar(xx - 0.2, in_counts * 100, width=0.4, color=TRAIN, label="uniform INT4")
    ax.bar(xx + 0.2, nf_counts * 100, width=0.4, color=QUANT, label="NF4")
    ax.axhline(100 / 16, color=INK, ls=":", lw=1); ax.text(15.6, 100 / 16 + 0.6, "ideal 6.25%", ha="right", fontsize=9)
    ax.set_xlabel("4-bit code (0…15)"); ax.set_ylabel("% of weights mapped to code")
    ax.set_title("How evenly each code is used (blocks of 64)", fontsize=12)
    ax.set_xticks(xx); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "fig6_nf4.png")
    return nf_counts, in_counts


# ---------------------------------------------------------------- Fig 7: error vs block size
def fig_blockerr():
    rng = np.random.default_rng(2)
    N = 2 ** 20
    w = rng.normal(size=N)
    idx = rng.choice(N, size=N // 1000, replace=False)
    w[idx] *= 10  # 0.1% outliers
    int4 = np.arange(-7, 8) / 7.0
    sizes = [32, 64, 128, 256, 1024, 4096, 16384]
    res = {"NF4": [], "INT4 (symmetric absmax)": []}
    for B in sizes:
        blocks = w.reshape(-1, B)
        c = np.abs(blocks).max(axis=1, keepdims=True)
        x = blocks / c
        for name, lv in [("NF4", NF4), ("INT4 (symmetric absmax)", int4)]:
            # nearest-level via searchsorted on midpoints
            mids = (lv[1:] + lv[:-1]) / 2
            q = lv[np.searchsorted(mids, x)]
            res[name].append(np.mean((q * c - blocks) ** 2))
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(sizes, res["INT4 (symmetric absmax)"], "s-", color=TRAIN, label="INT4 (symmetric absmax)")
    ax.plot(sizes, res["NF4"], "o-", color=QUANT, label="NF4")
    ax.set_xscale("log", base=2); ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("block size B (weights sharing one absmax constant)"); ax.set_ylabel("mean squared error")
    ax.axvline(64, color=INK, ls=":", lw=1); ax.text(70, max(res["INT4 (symmetric absmax)"]) * 0.95, "QLoRA uses B = 64", fontsize=9.5)
    ax.set_title("Quantization error on Gaussian weights with 0.1% outliers", fontsize=12)
    ax.legend(frameon=False)
    save(fig, "fig7_blockerr.png")
    return sizes, res


# ---------------------------------------------------------------- Fig 8: double quantization
def fig_dq():
    fig = plt.figure(figsize=(12.5, 4.4))
    ax = fig.add_axes([0, 0, 0.64, 1]); ax.set_xlim(0, 13); ax.set_ylim(0, 8); ax.axis("off")
    for i in range(6):
        box(ax, 0.3 + i * 1.05, 6.0, 0.95, 1.2, "64 W\nNF4", QUANT, fs=8.5)
    ax.text(6.75, 6.6, "…", fontsize=18)
    ax.text(0.3, 7.5, "Step 1: weights quantized in blocks of 64 → one absmax constant per block", fontsize=10, color=INK)
    for i in range(6):
        box(ax, 0.3 + i * 1.05, 3.4, 0.95, 1.0, "$c_2$\nFP32", BLUE, fs=8.5)
        arrow(ax, (0.77 + i * 1.05, 5.95), (0.77 + i * 1.05, 4.45), lw=1.1)
    ax.text(6.75, 3.8, "…", fontsize=18)
    ax.text(7.4, 3.95, "32 bits / 64 weights\n= 0.5 bits per param", fontsize=10, color=INK)
    ax.text(1.2, 2.65, "Step 2: group 256 of these constants, quantize them to FP8 (mean-centered)", fontsize=10, color=INK)
    box(ax, 0.3, 0.6, 6.2, 1.2, "256 × $c_2$ in FP8   +   one $c_1$ in FP32", "#0E7490", fs=10.5)
    arrow(ax, (0.77, 3.35), (0.77, 1.85), lw=1.4)
    ax.text(7.0, 0.85, r"$\frac{8}{64} + \frac{32}{64 \cdot 256} \approx 0.127$ bits / param", fontsize=11.5, color=INK)
    ax2 = fig.add_axes([0.71, 0.14, 0.27, 0.72])
    vals = [0.5, 0.127]
    ax2.bar(["no DQ", "with DQ"], vals, color=[BLUE, "#0E7490"], width=0.55)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.015, f"{v} bits", ha="center", fontsize=10)
    ax2.set_ylabel("constant overhead (bits / param)"); ax2.set_ylim(0, 0.6)
    ax2.set_title("≈ 3 GB saved on a 65B model", fontsize=10.5)
    save(fig, "fig8_dq.png")


# ---------------------------------------------------------------- Fig 9: QLoRA dataflow
def fig_qlora_flow():
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis("off")
    box(ax, 0.2, 6.6, 3.0, 1.5, "Base weight $W$\nstored as NF4\n(+ DQ constants)", QUANT, fs=10.5)
    box(ax, 4.2, 6.6, 3.0, 1.5, "dequantize\non the fly →\n$W^{BF16}$ (transient)", "#A78BFA", fs=10.5)
    arrow(ax, (3.25, 7.35), (4.15, 7.35))
    box(ax, 0.2, 3.6, 3.0, 1.4, "input $X$\n(BF16)", "#E5E7EB", tc=INK, fs=11)
    box(ax, 4.2, 3.6, 3.0, 1.4, r"$X\,W^{BF16}$" + "\nBF16 matmul", FROZEN, fs=11)
    box(ax, 4.2, 0.6, 3.0, 1.6, "LoRA path (BF16)\n" + r"$s\,X L_1 L_2$" + "\ntrainable", TRAIN, fs=10.5)
    arrow(ax, (5.7, 6.55), (5.7, 5.05))
    arrow(ax, (3.25, 4.3), (4.15, 4.3)); arrow(ax, (1.7, 3.55), (4.15, 1.4))
    ax.add_patch(Circle((8.4, 3.0), 0.38, fc="white", ec=INK, lw=1.6)); ax.text(8.4, 3.0, "+", ha="center", va="center", fontsize=16)
    arrow(ax, (7.25, 4.3), (8.15, 3.25)); arrow(ax, (7.25, 1.4), (8.15, 2.75))
    box(ax, 9.3, 2.4, 2.0, 1.2, "output $Y$\n(BF16)", "#E5E7EB", tc=INK, fs=11)
    arrow(ax, (8.8, 3.0), (9.25, 3.0))
    # backward
    arrow(ax, (10.3, 2.35), (7.3, 0.9), color="#DC2626", lw=1.6, ls="--")
    ax.text(8.3, 0.25, r"$\partial E/\partial L_1,\ \partial E/\partial L_2$", color="#DC2626", fontsize=10.5)
    arrow(ax, (9.4, 3.65), (7.3, 4.8), color="#DC2626", lw=1.6, ls="--")
    ax.text(8.0, 5.3, r"$\partial E/\partial X$ flows through $W^{BF16}$" + "\n(no gradient stored for $W$)", color="#DC2626", fontsize=9.5)
    # paged optimizer
    box(ax, 11.8, 6.4, 2.0, 1.7, "Paged AdamW\nstates for\n$L_1, L_2$ only", "#0E7490", fs=10)
    box(ax, 11.8, 3.9, 2.0, 1.4, "CPU RAM\n(page-out on\nmemory spikes)", "#E5E7EB", tc=INK, fs=9.5)
    arrow(ax, (12.5, 6.35), (12.5, 5.35), color="#0E7490", style="<|-|>")
    ax.text(0.2, 8.55, "Forward (solid)  ·  Backward (red dashed)  ·  Only the small LoRA matrices are updated", fontsize=10.5, color=INK)
    save(fig, "fig9_qlora_flow.png")


if __name__ == "__main__":
    fig_architecture(); fig_decomposition(); fig_spectrum()
    per_r = fig_params(); totals = fig_memory()
    nf, i4 = fig_nf4(); sizes, res = fig_blockerr(); fig_dq(); fig_qlora_flow()
    # verify NF4 table from first principles (bitsandbytes construction)
    off = 0.9677083
    v1 = norm.ppf(np.linspace(off, 0.5, 9)[:-1]).tolist()
    v3 = (-norm.ppf(np.linspace(off, 0.5, 8)[:-1])).tolist()
    v = np.sort(np.array(v1 + [0.0] + v3)); v /= v.max()
    print("NF4 max abs diff vs table:", np.abs(v - NF4).max())
    print("params per rank:", per_r, " r=16:", per_r * 16)
    print("memory totals GB:", totals)
    print("NF4 code usage %:", np.round(nf * 100, 2)); print("INT4 usage %:", np.round(i4 * 100, 2))
    print("block mse:", {k: [f"{x:.4f}" for x in v_] for k, v_ in res.items()})
