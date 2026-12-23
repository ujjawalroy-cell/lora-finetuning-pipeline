def add_lora(model: nn.Module, target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
             r=8, alpha=16, dropout=0.05):
    """Replace every nn.Linear whose name ends with a target by a LoRALinear."""
    for p in model.parameters():                     # 1. freeze everything
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_names:
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
    return model


def count_trainable(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")


# ---- quick sanity check on a toy attention block ---------------------------
class ToyAttention(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.v_proj, self.o_proj = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        att = F.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        return self.o_proj(att @ v)


torch.manual_seed(0)
model = ToyAttention()
x = torch.randn(2, 10, 512)
before = model(x)
add_lora(model, r=8, alpha=16)
count_trainable(model)          # trainable: 32,768 / 1,083,392 (3.025%)
assert torch.allclose(model(x), before)   # B = 0  ->  identical output at init

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
for _ in range(5):
    loss = model(x).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

model.eval()                                     # disable dropout
out_unmerged = model(x)
for m in model.modules():
    if isinstance(m, LoRALinear):
        m.merge()
assert torch.allclose(model(x), out_unmerged, atol=1e-5)  # merge is exact
print("merge OK")
