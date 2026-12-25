"""Modell, Daten und Trainingsschleife (CPU oder GPU)."""
import io, random, torch, torch.nn as nn, torch.nn.functional as F
D, LAYERS, HEADS, CTX = 256, 4, 4, 256
WIDTHS = [128, 384, 896]          # Experten: klein, mittel, gross

class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.out = nn.Linear(D, 3*D), nn.Linear(D, D)
        s.ff = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D))
    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, HEADS, -1).transpose(1, 2) for t in s.qkv(s.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.out(a.transpose(1, 2).reshape(B, T, D))
        return x + s.ff(s.n2(x))

class Trunk(nn.Module):
    def __init__(s):
        super().__init__()
        s.tok, s.pos = nn.Embedding(256, D), nn.Embedding(CTX, D)
        s.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        s.norm = nn.LayerNorm(D)
        for e in (s.tok, s.pos): nn.init.normal_(e.weight, std=0.02)
    def forward(s, x):
        h = s.tok(x) + s.pos.weight[:x.shape[1]]
        for b in s.blocks: h = b(h)
        return s.norm(h)

def expert(slot):
    m = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, WIDTHS[slot]), nn.GELU(), nn.Linear(WIDTHS[slot], D))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m

def logits(trunk, x, experts=(), router=None):
    h = trunk(x)
    if experts:
        out = torch.stack([e(h) for e in experts], -2)
        g = router(h).softmax(-1) if router is not None else torch.ones_like(out[..., 0])
        h = h + (out * g[..., None]).sum(-2)
    return h @ trunk.tok.weight.T

def split(data):
    """Drei zusammenhaengende Shards, je 95 % Training und 5 % Pruefung."""
    n = len(data) // 3
    parts = [data[i*n:(i+1)*n] for i in range(3)]
    return [(p[:int(n*.95)], p[int(n*.95):]) for p in parts]

def batch(data, size, rng, dev):
    xs = [data[i:i+CTX+1] for i in (rng.randrange(len(data)-CTX-1) for _ in range(size))]
    t = torch.tensor([list(x) for x in xs], device=dev)
    return t[:, :-1], t[:, 1:]

def loss_of(fwd, data, size, rng, dev):
    x, y = batch(data, size, rng, dev)
    return F.cross_entropy(fwd(x).flatten(0, 1), y.flatten())

@torch.no_grad()
def evaluate(fwd, data, dev, n=20):
    rng = random.Random(0)
    return sum(loss_of(fwd, data, 8, rng, dev).item() for _ in range(n)) / n

def train(params, fwd, data, steps, dev, report, lr=3e-4, size=16):
    params = list(params); opt = torch.optim.AdamW(params, lr=lr); rng = random.Random()
    for step in range(1, steps+1):
        loss = loss_of(fwd, data, size, rng, dev)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 10 == 0 or step == steps: report(step, steps, loss.item())

def pack(m):
    b = io.BytesIO(); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, b); return b.getvalue()

def unpack(m, raw):
    m.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)); return m

def device(want="auto"):
    if want == "cpu": return "cpu"
    try:
        torch.ones(2, device="cuda").sum().item(); return "cuda"
    except Exception: return "cpu"
