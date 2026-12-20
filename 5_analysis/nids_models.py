"""COPY ZAINAB - models: MLP, FT-Transformer (feature tokens), Autoencoder. PyTorch, CPU."""
import numpy as np, torch, torch.nn as nn

torch.set_num_threads(2)


class MLP(nn.Module):
    def __init__(s, d, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1),
                              nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1))
    def forward(s, x): return s.net(x).squeeze(-1)


class FTTransformer(nn.Module):
    """Each of the d features becomes one token: x_j * W_j + b_j (feature-specific embedding),
    plus a learned [CLS] token. Self-attention then models interactions between features."""
    def __init__(s, d, dim=32, heads=4, layers=2, ff=64, drop=0.1):
        super().__init__()
        s.W = nn.Parameter(torch.randn(d, dim) * 0.1)
        s.b = nn.Parameter(torch.zeros(d, dim))
        s.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, ff, drop, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, layers)
        s.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
    def tokens(s, x): return x.unsqueeze(-1) * s.W + s.b
    def forward(s, x, return_attn=False):
        t = torch.cat([s.cls.expand(len(x), -1, -1), s.tokens(x)], 1)
        return s.head(s.enc(t)[:, 0]).squeeze(-1)


class AutoEncoder(nn.Module):
    def __init__(s, d, bottleneck=8):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, bottleneck))
        s.dec = nn.Sequential(nn.Linear(bottleneck, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))
    def forward(s, x): return s.dec(s.enc(x))


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for i in range(0, n, bs): yield idx[i:i + bs]


def fit_classifier(model, X, y, epochs=4, bs=1024, lr=2e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y.astype("float32"))
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-6)).clamp(max=10.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * int(np.ceil(len(X) / bs)))
    model.train()
    for _ in range(epochs):
        for b in _batches(len(X), bs, rng):
            opt.zero_grad(); loss_fn(model(X_t[b]), y_t[b]).backward(); opt.step(); sched.step()
    return model


def fit_autoencoder(model, X_benign, epochs=8, bs=1024, lr=2e-3, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(X_benign); opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for b in _batches(len(X_benign), bs, rng):
            opt.zero_grad(); ((model(X_t[b]) - X_t[b]) ** 2).mean().backward(); opt.step()
    return model


@torch.no_grad()
def predict_proba(model, X, bs=8192):
    model.eval(); out = []
    for i in range(0, len(X), bs): out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


@torch.no_grad()
def recon_error(model, X, bs=8192):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]); out.append(((model(x) - x) ** 2).mean(1).numpy())
    return np.concatenate(out)
