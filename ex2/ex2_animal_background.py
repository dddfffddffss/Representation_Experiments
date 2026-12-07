"""
ex2: 동물(S) × 배경(N) 8-원자 실험 (설계·결과: theory/experiments.md 실험 2)

원자 e1..e8.  동물: 소(1,2) 말(1,3) 양(1,4).  배경: 초원(5,6) 사막(7,8).
관측은 항상 동물 하나 + 배경 하나 (활성 원자 4개). encoder는 원자·순수 동물·순수 배경을 보지 못한다.

  u = sum_i c_i w_i e_i,  w_i ~ Unif(0.7, 1.3),  c_i = a (동물 원자 1-4) / 1 (배경 원자 5-8)
  X = W2 tanh(W1 u + b) + eps,  eps ~ N(0, 0.04^2 I_32)        (ex1과 같은 형태의 mixer, world seed = run seed)

  학습 분포: P(S) 균등, P(N = major(S) | S) = p.  major: 소→초원, 말→사막, 양→초원.  p = 0.5이면 S, N 독립.
  평가 분포: 6개 조합 균등.

동물 원자 배율 a (--balance):
  none : a = 1. 원래 설계. 동물끼리는 원자 1개만 달라서 배경 차이(원자 2개)가 입력 기하를 지배한다.
  u    : a = sqrt(2). u 공간에서 '동물만 바뀜'과 '배경만 바뀜'의 거리를 같게.
  x    : X 공간 조합 centroid에서 두 거리가 같아지도록 이분법으로 a를 맞춤 (기본값).

Positive pair (--pos):
  instance : 같은 u에 독립 관측 노이즈 (ex1 실험 1과 같음, 기본값)
  combo    : 같은 (S, N), w와 노이즈를 새로 뽑음

방법:
  infonce    : 배치 내 negative 전부 (B-1개), 양방향
  locrl_inf  : 다른 root에서 균등하게 J개 resampling (locality 없는 LocRL; InfoNCE와 J 효과 분리용)
  locrl_t<r> : LocRL, X anchor 가우시안 커널 (LocNCE_Representation/locnce/bench.py bank_pool과 같은 형태)
               w_im ∝ exp(-||H_i - X_m||^2 / 2t),  H_i = X_i + sqrt(t) eta,  t = r * D̄
               D̄ = 서로 다른 조합의 X centroid 사이 평균 제곱거리 (world마다 다름)
  bg_oracle  : 같은 배경을 가진 다른 root에서 균등하게 J개 (실제 배경 라벨을 쓰는 oracle anchor)

사용법:
  python ex2_animal_background.py                  # 전체 grid 학습 + JSON + 그림 + 뷰어
  python ex2_animal_background.py --diag_t         # 학습 없이 t별 negative 구성만 출력
  python ex2_animal_background.py --viewer_only    # 저장된 JSON으로 그림·뷰어만 다시 생성
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ANIMALS = ("소", "말", "양")
BACKGROUNDS = ("초원", "사막")
ANIMAL_ATOMS = torch.tensor([[0, 1], [0, 2], [0, 3]])  # 0-based: 소(1,2) 말(1,3) 양(1,4)
BG_ATOMS = torch.tensor([[4, 5], [6, 7]])  # 초원(5,6) 사막(7,8)
MAJOR = torch.tensor([0, 1, 0])  # 학습 분포에서 각 동물의 다수 배경
N_ATOMS, OBS_DIM = 8, 32
COMBOS = [(s, n) for s in range(3) for n in range(2)]  # 조합 index k = 2 * s + n
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- world

def uniform_combos(n_per):
    k = torch.arange(6).repeat_interleave(n_per)
    return k // 2, k % 2


def sample_biased(n, p, gen):
    S = torch.randint(3, (n,), generator=gen)
    major = MAJOR[S]
    flip = torch.rand(n, generator=gen) >= p
    return S, torch.where(flip, 1 - major, major)


def pair_geometry(C):
    """조합 centroid (6, d): '배경만 바뀜' / '동물만 바뀜' 쌍의 평균 제곱거리."""
    M = C.reshape(3, 2, -1)
    d_bg = (M[:, 0] - M[:, 1]).square().sum(-1).mean()
    d_an = torch.stack([(M[s, n] - M[t, n]).square().sum() for n in range(2) for s in range(3) for t in range(s + 1, 3)]).mean()
    return {"bg_swap": float(d_bg), "animal_swap": float(d_an)}


def anova(C):
    """3x2 균형 설계 centroid의 제곱합을 동물 주효과 / 배경 주효과 / 상호작용 비율로 분해. 상호작용 = 비가법성."""
    M = C.reshape(3, 2, -1)
    M = M - M.mean((0, 1), keepdim=True)
    a = M.mean(1, keepdim=True)
    b = M.mean(0, keepdim=True)
    inter = M - a - b
    ss = torch.stack([2 * a.square().sum(), 3 * b.square().sum(), inter.square().sum()])
    tot = ss.sum()
    return {"S": float(ss[0] / tot), "N": float(ss[1] / tot), "SxN": float(ss[2] / tot)}


def parallelism(C):
    """배경 이동 벡터(초원→사막)가 동물 사이에서, 동물 이동 벡터가 배경 사이에서 얼마나 같은 방향인지 (cos 평균)."""
    M = C.reshape(3, 2, -1)
    pairs = [(s, t) for s in range(3) for t in range(s + 1, 3)]
    dn = M[:, 1] - M[:, 0]
    bg = np.mean([float(F.cosine_similarity(dn[s], dn[t], dim=0)) for s, t in pairs])
    an = np.mean([float(F.cosine_similarity(M[t, 0] - M[s, 0], M[t, 1] - M[s, 1], dim=0)) for s, t in pairs])
    return {"bg": float(bg), "animal": float(an)}


class World:
    """고정 mixer + 원자 강도 분포. (seed, balance)가 같으면 같은 world."""

    def __init__(self, seed, balance="x", hidden=64, w_lo=0.7, w_hi=1.3, noise=0.04):
        g = torch.Generator().manual_seed(10_000 + seed)
        self.W1 = torch.randn(hidden, N_ATOMS, generator=g) / math.sqrt(3.0)
        self.b = 0.1 * torch.randn(hidden, generator=g)
        self.W2 = torch.randn(OBS_DIM, hidden, generator=g) / math.sqrt(hidden)
        self.w_lo, self.w_hi, self.noise = w_lo, w_hi, noise
        if balance == "none":
            self.a = 1.0
        elif balance == "u":
            self.a = math.sqrt(2.0)
        else:
            self.a = self._calibrate_x()
        self.ref = self.reference()

    def mix(self, u):
        return torch.tanh(u @ self.W1.T + self.b) @ self.W2.T

    def coef(self, a=None):
        c = torch.ones(N_ATOMS)
        c[:4] = self.a if a is None else a
        return c

    def mask(self, S, N, a=None):
        m = torch.zeros(len(S), N_ATOMS)
        r = torch.arange(len(S))
        for k in range(2):
            m[r, ANIMAL_ATOMS[S, k]] = 1.0
            m[r, BG_ATOMS[N, k]] = 1.0
        return m * self.coef(a)

    def latent(self, S, N, gen, a=None):
        w = self.w_lo + (self.w_hi - self.w_lo) * torch.rand(len(S), N_ATOMS, generator=gen)
        return self.mask(S, N, a) * w

    def observe(self, u, gen):
        x = self.mix(u)
        return x + self.noise * torch.randn(x.shape, generator=gen)

    def x_centroids(self, a=None, n_per=2000):
        g = torch.Generator().manual_seed(7)
        S, N = uniform_combos(n_per)
        x = self.mix(self.latent(S, N, g, a))
        return torch.stack([x[(S == s) & (N == n)].mean(0) for s, n in COMBOS])

    def _calibrate_x(self):
        lo, hi = math.log(0.1), math.log(10.0)
        for _ in range(30):
            mid = (lo + hi) / 2
            d = pair_geometry(self.x_centroids(math.exp(mid), n_per=500))
            lo, hi = (mid, hi) if d["bg_swap"] > d["animal_swap"] else (lo, mid)
        return math.exp((lo + hi) / 2)

    def reference(self):
        C = self.x_centroids()
        U = self.mask(*uniform_combos(1)) * (self.w_lo + self.w_hi) / 2
        D = torch.cdist(C, C).square()
        g = torch.Generator().manual_seed(8)
        S, N = uniform_combos(500)
        x = self.observe(self.latent(S, N, g), g)
        within = np.mean([float((x[(S == s) & (N == n)] - C[2 * s + n]).square().sum(1).mean()) for s, n in COMBOS])
        return {"animal_scale": self.a, "x_pairs": pair_geometry(C), "x_anova": anova(C), "u_pairs": pair_geometry(U),
                "u_anova": anova(U), "d_between": float(D[~torch.eye(6, dtype=torch.bool)].mean()), "x_within": within,
                "x_parallel": parallelism(C)}


# ---------------------------------------------------------------- model and losses

class Encoder(nn.Module):
    def __init__(self, dim, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_DIM, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, dim))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)  # z ∈ S^{dim-1}


def method_spec(name):
    if name == "infonce":
        return {"kind": "infonce"}
    if name == "bg_oracle":
        return {"kind": "oracle"}
    if name == "locrl_inf":
        return {"kind": "locrl", "t_rel": math.inf}
    if name.startswith("locrl_t"):
        return {"kind": "locrl", "t_rel": float(name[len("locrl_t"):])}
    raise ValueError(name)


def composition(S, N, idx):
    """resampled negative의 구성: [같은 조합, 같은 배경·다른 동물, 같은 동물·다른 배경, 둘 다 다름]."""
    sS, sN = S[idx] == S[:, None], N[idx] == N[:, None]
    return torch.stack([(sS & sN), (~sS & sN), (sS & ~sN), (~sS & ~sN)]).float().mean((1, 2))


@torch.no_grad()
def pool(x, t, j, gen, labels=None):
    """root마다 다른 root에서 negative j개를 뽑는다. t: 절대 커널 폭 (inf면 균등). labels: 같은 라벨 안에서 균등 (oracle)."""
    B = len(x)
    eye = torch.eye(B, dtype=torch.bool)
    if labels is not None:
        m = (labels[:, None] == labels[None]) & ~eye
        m = torch.where(m.any(-1, keepdim=True), m, ~eye)
        w = m.float() / m.float().sum(-1, keepdim=True)
    elif math.isinf(t):
        w = (~eye).float() / (B - 1)
    else:
        h = x + math.sqrt(t) * torch.randn(x.shape, generator=gen)
        logw = -torch.cdist(h, x).square() / (2 * t)
        w = logw.masked_fill(eye, -math.inf).softmax(-1)
    idx = torch.multinomial(w, j, replacement=True, generator=gen)
    return idx, float((1 / w.square().sum(-1)).mean())


def infonce(z1, z2, tau):
    logits = z1 @ z2.T / tau
    y = torch.arange(len(z1))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def locrl(z1, z2, x1, x2, t, j, tau, gen, labels=None):
    out, idxs, ess = 0.0, [], 0.0
    zero = torch.zeros(len(z1), dtype=torch.long)
    for za, zb, xb in ((z1, z2, x2), (z2, z1, x1)):
        idx, e = pool(xb, t, j, gen, labels)
        logits = torch.cat([(za * zb).sum(-1, keepdim=True), torch.einsum("id,ijd->ij", za, zb[idx])], 1) / tau
        out = out + F.cross_entropy(logits, zero) / 2
        idxs.append(idx)
        ess += e / 2
    return out, idxs, ess


# ---------------------------------------------------------------- evaluation

def probe_acc(ztr, ytr, zte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(ztr, ytr)
    return float((clf.predict(zte) == yte).mean())


def probes(z, S, N, zs, Ss, Ns):
    """z, S, N: 균등 평가셋. zs, Ss, Ns: 학습 분포(편향)에서 뽑은 라벨 셋."""
    z, zs = z.numpy(), zs.numpy()
    S, N, Ss, Ns = S.numpy(), N.numpy(), Ss.numpy(), Ns.numpy()
    half = np.arange(len(z)) % 2 == 0
    out = {
        "animal_iid": probe_acc(z[half], S[half], z[~half], S[~half]),
        "bg_iid": probe_acc(z[half], N[half], z[~half], N[~half]),
        # 한 배경에서만 동물 probe를 학습하고 다른 배경에서 평가 (양방향 평균)
        "animal_xbg": float(np.mean([probe_acc(z[N == n], S[N == n], z[N != n], S[N != n]) for n in range(2)])),
        # 한 동물에서만 배경 probe를 학습하고 나머지 동물에서 평가 (세 동물 평균)
        "bg_xanimal": float(np.mean([probe_acc(z[S == s], N[S == s], z[S != s], N[S != s]) for s in range(3)])),
    }
    # 편향 분포에서 학습한 동물 probe를 균등 분포에 적용: shortcut 의존도
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(zs, Ss)
    hit = clf.predict(z) == S
    conflict = N != MAJOR.numpy()[S]
    out["animal_shift"] = float(hit.mean())
    out["animal_conflict"] = float(hit[conflict].mean())
    out["animal_shift_groups"] = [float(hit[(S == s) & (N == n)].mean()) for s, n in COMBOS]
    return out


def geometry(z, S, N):
    C = torch.stack([z[(S == s) & (N == n)].mean(0) for s, n in COMBOS])  # 정규화 전 centroid
    D = F.normalize(C, dim=-1).reshape(3, 2, -1)
    cos_same_animal = float(torch.stack([D[s, 0] @ D[s, 1] for s in range(3)]).mean())
    cos_same_bg = float(torch.stack([D[s, n] @ D[t, n] for n in range(2) for s in range(3) for t in range(s + 1, 3)]).mean())
    return C, {"anova": anova(C), "parallel": parallelism(C), "pairs": pair_geometry(C),
               "concentration": [float(v) for v in C.norm(dim=1)],
               "cos_same_animal": cos_same_animal, "cos_same_bg": cos_same_bg, "delta_S": cos_same_animal - cos_same_bg}


def pure_inputs(world):
    c = world.coef()
    A = torch.zeros(3, N_ATOMS)
    B = torch.zeros(2, N_ATOMS)
    for s in range(3):
        A[s, ANIMAL_ATOMS[s]] = 1
    for n in range(2):
        B[n, BG_ATOMS[n]] = 1
    return A * c, B * c


def structure(enc, world, n_curve=25):
    """noise 없는 입력에서: 원자 Jacobian 화살표, 인자 교체 곡선, 순수 원자/object probe."""
    A, B = pure_inputs(world)
    f = lambda u: enc(world.mix(u))
    U0 = torch.stack([A[s] + B[n] for s, n in COMBOS])  # w = 1
    jac = torch.stack([torch.autograd.functional.jacobian(f, U0[k:k + 1])[0, :, 0, :] for k in range(6)])  # (6, d, 8)
    arrows = (jac * world.coef()).transpose(1, 2)  # (6, 8, d): 원자 i를 자연 배율만큼 켤 때의 접선 방향
    with torch.no_grad():
        lam = torch.linspace(0, 1, n_curve)[:, None]
        bg_curves = [f(A[s] + (1 - lam) * B[0] + lam * B[1]) for s in range(3)]
        an_curves = [f((1 - lam) * A[s] + lam * A[t] + B[n]) for n in range(2) for s, t in ((0, 1), (1, 2), (2, 0))]
        atoms = f(torch.diag(world.coef()))
        objects = f(torch.cat([A, B]))
        z0 = f(U0)
    active = (U0 > 0)
    norms = arrows.norm(dim=-1)  # (6, 8)
    return {
        "z0": z0, "arrows": arrows.detach(), "bg_curves": bg_curves, "an_curves": an_curves, "atoms": atoms, "objects": objects,
        "sens": norms.detach(), "sens_active": float(norms[active].mean()), "sens_inactive": float(norms[~active].mean()),
    }


# ---------------------------------------------------------------- one run

def rnd(x, k=3):
    if isinstance(x, torch.Tensor):
        x = x.detach().numpy()
    return np.round(np.asarray(x, dtype=float), k).tolist()


def run(spec):
    t0 = time.time()
    torch.set_num_threads(spec["threads"])
    seed, p, dim = spec["seed"], spec["p"], spec["dim"]
    world = World(seed, spec["balance"])
    m = method_spec(spec["method"])
    t_abs = m.get("t_rel", math.inf) * world.ref["d_between"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    enc = Encoder(dim)
    opt = torch.optim.Adam(enc.parameters(), lr=spec["lr"])
    losses, comp, ess = [], torch.zeros(4), 0.0
    for step in range(spec["steps"]):
        S, N = sample_biased(spec["batch"], p, gen)
        u1 = world.latent(S, N, gen)
        u2 = u1 if spec["pos"] == "instance" else world.latent(S, N, gen)
        x1, x2 = world.observe(u1, gen), world.observe(u2, gen)
        z1, z2 = enc(x1), enc(x2)
        if m["kind"] == "infonce":
            loss = infonce(z1, z2, spec["tau"])
            idx = torch.arange(len(S)).repeat(len(S), 1)[~torch.eye(len(S), dtype=torch.bool)].view(len(S), -1)
            c, e = composition(S, N, idx), len(S) - 1
        else:
            labels = N if m["kind"] == "oracle" else None
            loss, idxs, e = locrl(z1, z2, x1, x2, t_abs, spec["J"], spec["tau"], gen, labels)
            c = sum(composition(S, N, i) for i in idxs) / 2
        comp += c
        ess += e
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    comp, ess = comp / spec["steps"], ess / spec["steps"]

    enc.eval()
    g = torch.Generator().manual_seed(seed + 999)
    S, N = uniform_combos(spec["n_eval"])
    x = world.observe(world.latent(S, N, g), g)
    Ss, Ns = sample_biased(6 * spec["n_eval"], p, g)
    xs = world.observe(world.latent(Ss, Ns, g), g)
    with torch.no_grad():
        z, zs = enc(x), enc(xs)
    C, geo = geometry(z, S, N)
    st = structure(enc, world)
    metrics = {"probe": probes(z, S, N, zs, Ss, Ns), "geo": geo, "neg_comp": rnd(comp), "ess": round(ess, 2),
               "sens_active": st["sens_active"], "sens_inactive": st["sens_inactive"],
               "final_loss": float(np.mean(losses[-200:]))}
    x_probe = probes(x, S, N, xs, Ss, Ns)  # 입력 X 자체의 선형 probe (참고값)

    keep = torch.cat([torch.nonzero(torch.arange(len(S)) // spec["n_eval"] == k)[:spec["n_export"], 0] for k in range(6)])
    out = {
        "key": spec["key"], "spec": {k: spec[k] for k in ("balance", "pos", "method", "p", "dim", "seed")},
        "t_abs": None if math.isinf(t_abs) else t_abs, "world": world.ref, "metrics": metrics, "x_probe": x_probe,
        "points": rnd(z[keep]), "labels": (S[keep] * 2 + N[keep]).tolist(), "centroids": rnd(C, 4),
        "z0": rnd(st["z0"]), "arrows": rnd(st["arrows"]), "sens": rnd(st["sens"]),
        "bg_curves": [rnd(c) for c in st["bg_curves"]], "an_curves": [rnd(c) for c in st["an_curves"]],
        "atoms": rnd(st["atoms"]), "objects": rnd(st["objects"]),
        "loss": [round(float(np.mean(losses[i:i + 100])), 4) for i in range(0, len(losses), 100)],
        "seconds": round(time.time() - t0, 1),
    }
    pr = metrics["probe"]
    print(f"[{spec['key']}] animal_xbg={pr['animal_xbg']:.3f} conflict={pr['animal_conflict']:.3f} "
          f"SxN={geo['anova']['SxN']:.3f} neg={rnd(comp, 2)} {out['seconds']}s", flush=True)
    return out


# ---------------------------------------------------------------- grid / diagnostics / main

def make_grid(args):
    specs = []
    for balance in args.balances:
        ps = args.ps if balance == args.balances[0] else args.ps_secondary
        for p in ps:
            for method in args.methods:
                for dim in args.dims:
                    for seed in args.seeds:
                        key = f"{balance}|{args.pos}|{method}|p{p}|d{dim}|s{seed}"
                        specs.append(dict(key=key, balance=balance, pos=args.pos, method=method, p=p, dim=dim, seed=seed,
                                          steps=args.steps, batch=args.batch, tau=args.tau, lr=args.lr, J=args.J,
                                          n_eval=args.n_eval, n_export=args.n_export, threads=args.threads))
    return specs


def diag_t(args):
    """학습 없이: world마다 t_rel별 negative 구성 (anchor가 X이므로 encoder와 무관)."""
    t_list = [1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, math.inf]
    names = ["같은조합", "같은배경·다른동물", "같은동물·다른배경", "둘다다름"]
    for balance in args.balances:
        for seed in args.seeds:
            w = World(seed, balance)
            r = w.ref
            print(f"\n== balance={balance} seed={seed}  a={r['animal_scale']:.3f}  D̄={r['d_between']:.3f}  "
                  f"within={r['x_within']:.3f}  X pairs={r['x_pairs']}  X anova={r['x_anova']}")
            for p in (0.5, 0.95):
                gen = torch.Generator().manual_seed(0)
                print(f"  p={p}   t_rel: " + " | ".join(names) + "  | ESS")
                for t in t_list:
                    comp, ess = torch.zeros(4), 0.0
                    for _ in range(10):
                        S, N = sample_biased(args.batch, p, gen)
                        x = w.observe(w.latent(S, N, gen), gen)
                        idx, e = pool(x, t * r["d_between"], args.J, gen)
                        comp += composition(S, N, idx) / 10
                        ess += e / 10
                    print(f"    {t:>8.4g}: " + "  ".join(f"{v:.3f}" for v in comp.tolist()) + f"  {ess:6.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--balances", nargs="+", default=["x", "none"],
                    help="첫 번째 값은 --ps 전체, 나머지는 --ps_secondary로만 학습")
    ap.add_argument("--ps", nargs="+", type=float, default=[0.5, 0.75, 0.9, 0.95, 0.99])
    ap.add_argument("--ps_secondary", nargs="+", type=float, default=[0.5, 0.95])
    ap.add_argument("--methods", nargs="+",
                    default=["infonce", "locrl_inf", "locrl_t0.5", "locrl_t0.125", "locrl_t0.03125", "bg_oracle"])
    ap.add_argument("--dims", nargs="+", type=int, default=[3, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pos", default="instance", choices=["instance", "combo"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--J", type=int, default=19)
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--n_export", type=int, default=80)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--tag", default="ex2_runs")
    ap.add_argument("--diag_t", action="store_true")
    ap.add_argument("--viewer_only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, args.tag + ".json")

    if args.diag_t:
        torch.set_num_threads(8)
        return diag_t(args)

    if not args.viewer_only:
        specs = make_grid(args)
        print(f"{len(specs)} runs, {args.workers} workers x {args.threads} threads")
        t0 = time.time()
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
            runs = list(ex.map(run, specs))
        data = {"config": {k: v for k, v in vars(args).items() if k not in ("diag_t", "viewer_only")},
                "animals": ANIMALS, "backgrounds": BACKGROUNDS, "major": MAJOR.tolist(),
                "animal_atoms": (ANIMAL_ATOMS + 1).tolist(), "bg_atoms": (BG_ATOMS + 1).tolist(), "runs": runs}
        with open(path, "w") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        print(f"saved {path}  ({time.time() - t0:.0f}s)")

    import ex2_report
    ex2_report.build(path, args.out)


if __name__ == "__main__":
    main()
