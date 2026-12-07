"""
theory/experiments.md 실험 1 구현: compositional feature DAG + 고정 nonlinear mixing + InfoNCE (S^2 representation)

  실험 1: positive = 같은 instance(u)에 독립 Gaussian noise만 다르게
  실험 2: positive = 같은 instance에서 활성 원자를 random masking한 두 부분 + noise

문서에 명시되지 않아 여기서 정한 값 (CLI로 변경 가능):
  f_true hidden width = 64, W1 ~ N(0, 1/3), b ~ N(0, 0.1^2), W2 ~ N(0, 1/64)
  encoder = MLP 32-128-128-3 (GELU), tau = 0.1, batch = 256, Adam lr 1e-3
  masking: 활성 원자를 각각 p_keep = 0.6으로 유지 (빈 view는 원자 1개를 강제로 유지)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURES = {
    "A": [2, 4, 6, 8, 10],
    "B": [3, 6, 9],
    "C": [5, 10],
    "D": [2, 5, 8],
    "E": [2, 3, 4, 6, 8, 9, 10],  # A ∪ B
    "F": [2, 5, 8, 10],           # C ∪ D
}
NAMES = list(FEATURES)
N_ATOMS, OBS_DIM, NOISE = 10, 32, 0.04

# (n_features, 10) 0/1 mask, 원자 번호는 1-based → index = atom - 1
MASK = torch.zeros(len(NAMES), N_ATOMS)
for k, n in enumerate(NAMES):
    MASK[k, [a - 1 for a in FEATURES[n]]] = 1.0


class TrueMixing:
    """X = W2 tanh(W1 u + b) + eps (고정, 학습 안 됨)"""

    def __init__(self, hidden, gen):
        self.W1 = torch.randn(hidden, N_ATOMS, generator=gen) / np.sqrt(3.0)
        self.b = 0.1 * torch.randn(hidden, generator=gen)
        self.W2 = torch.randn(OBS_DIM, hidden, generator=gen) / np.sqrt(hidden)

    def __call__(self, u, noise=NOISE):
        x = torch.tanh(u @ self.W1.T + self.b) @ self.W2.T
        return x + noise * torch.randn_like(x)


def sample_latents(n, gen):
    labels = torch.randint(len(NAMES), (n,), generator=gen)
    w = 0.7 + 0.6 * torch.rand(n, N_ATOMS, generator=gen)  # w_i ~ Unif(0.7, 1.3)
    return MASK[labels] * w, labels


def random_mask(u, p_keep, gen):
    """활성 원자 중 일부만 남긴다 (image random crop의 유사체)."""
    active = u > 0
    keep = (torch.rand(u.shape, generator=gen) < p_keep) & active
    empty = keep.sum(1) == 0
    if empty.any():  # 하나도 안 남은 view는 활성 원자 하나를 무작위로 유지
        scores = torch.rand(int(empty.sum()), N_ATOMS, generator=gen) * active[empty]
        keep[empty] = F.one_hot(scores.argmax(1), N_ATOMS).bool()
    return u * keep


class Encoder(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, 3),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)  # z ∈ S^2


def info_nce(z, z_pos, tau):
    # -E log exp(z_i·z_i+/τ) / Σ_j exp(z_i·z_j+/τ)
    logits = z @ z_pos.T / tau
    return F.cross_entropy(logits, torch.arange(len(z)))


def train(exp, f_true, args, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    enc = Encoder(args.width)
    opt = torch.optim.Adam(enc.parameters(), lr=args.lr)
    losses = []
    for step in range(args.steps):
        u, _ = sample_latents(args.batch, gen)
        if exp == 1:
            u1, u2 = u, u
        else:
            u1, u2 = random_mask(u, args.p_keep, gen), random_mask(u, args.p_keep, gen)
        loss = info_nce(enc(f_true(u1)), enc(f_true(u2)), args.tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 1000 == 0:
            print(f"  [exp{exp}] step {step + 1:5d}  loss {np.mean(losses[-200:]):.3f}")
    return enc, losses


def cos_matrix(v):
    v = F.normalize(v, dim=-1)
    return v @ v.T


def upper(m):
    i, j = np.triu_indices(m.shape[0], 1)
    return m[i, j]


@torch.no_grad()
def evaluate(enc, f_true, args, seed):
    gen = torch.Generator().manual_seed(seed + 999)
    labels = torch.arange(len(NAMES)).repeat_interleave(args.n_eval)
    w = 0.7 + 0.6 * torch.rand(len(labels), N_ATOMS, generator=gen)
    z = enc(f_true(MASK[labels] * w))

    centroids_raw = torch.stack([z[labels == k].mean(0) for k in range(len(NAMES))])
    concentration = centroids_raw.norm(dim=1)  # mean resultant length: 1이면 한 점에 수렴
    centroids = F.normalize(centroids_raw, dim=-1)

    # 원자 하나만 켠 probe (w = 1). 실험 1에서는 학습 분포 밖 입력이라는 점에 주의
    atoms = enc(f_true(torch.eye(N_ATOMS), noise=0.0))

    z_cos = cos_matrix(centroids).numpy()
    gt_cos = cos_matrix(MASK).numpy()  # 원자 indicator 사이 cosine = 진짜 공유 구조
    x_cos = cos_matrix(torch.stack([f_true(MASK[labels] * w, noise=0.0)[labels == k].mean(0)
                                    for k in range(len(NAMES))])).numpy()
    r_gt = float(np.corrcoef(upper(z_cos), upper(gt_cos))[0, 1])
    r_x = float(np.corrcoef(upper(z_cos), upper(x_cos))[0, 1])

    # 각 원자 probe가 그 원자를 포함하는 feature centroid에 더 가까운지
    atom_feat_cos = (atoms @ centroids.T).numpy()  # (10, 6)
    member = MASK.T.numpy().astype(bool)
    has_both = member.any(1) & (~member).any(1)
    atom_gap = float(np.mean([atom_feat_cos[i][member[i]].mean() - atom_feat_cos[i][~member[i]].mean()
                              for i in range(N_ATOMS) if has_both[i]]))

    return {
        "z": z.numpy(), "labels": labels.numpy(), "centroids": centroids.numpy(),
        "concentration": concentration.numpy(), "atoms": atoms.numpy(),
        "z_cos": z_cos, "gt_cos": gt_cos, "x_cos": x_cos,
        "r_gt": r_gt, "r_x": r_x, "atom_feat_cos": atom_feat_cos, "atom_gap": atom_gap,
    }


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2563eb", "#d97706", "#16a34a", "#db2777", "#7c3aed", "#0891b2"]
    fig = plt.figure(figsize=(13, 6.2))
    titles = {1: "Exp 1: Gaussian noise", 2: "Exp 2: random feature masking + noise"}
    pu, pv = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    for col, (exp, r) in enumerate(results.items()):
        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        ax.plot_wireframe(np.cos(pu) * np.sin(pv), np.sin(pu) * np.sin(pv), np.cos(pv),
                          color="0.6", lw=0.3, alpha=0.35)
        for k, n in enumerate(NAMES):
            p = r["z"][r["labels"] == k][::2]
            ax.scatter(*p.T, s=5, color=colors[k], alpha=0.45, depthshade=False)
            c = r["centroids"][k] * 1.12
            ax.text(*c, n, color=colors[k], fontsize=13, fontweight="bold", ha="center")
        a = r["atoms"]
        ax.scatter(*a.T, s=40, marker="^", color="k", depthshade=False)
        for i in range(N_ATOMS):
            ax.text(*(a[i] * 1.08), str(i + 1), fontsize=8, color="0.15")
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.set_axis_off()
        ax.set_title(f"{titles[exp]}\ncorr(z-cos, true overlap) = {r['r_gt']:.2f}", fontsize=11)
    fig.text(0.5, 0.02, "dots: samples colored by feature (A-F) · letters: feature centroid direction · "
             "black ▲ + number: single-atom probe", ha="center", fontsize=9, color="0.3")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def export_json(results, losses, args, path):
    rng = np.random.default_rng(0)
    out = {"features": FEATURES, "config": vars(args), "experiments": {}}
    for exp, r in results.items():
        pts = []
        for k in range(len(NAMES)):
            idx = np.flatnonzero(r["labels"] == k)
            idx = rng.choice(idx, min(args.n_export, len(idx)), replace=False)
            pts += [[k] + [round(float(v), 4) for v in r["z"][i]] for i in idx]
        out["experiments"][str(exp)] = {
            "points": pts,
            "centroids": np.round(r["centroids"], 4).tolist(),
            "concentration": np.round(r["concentration"], 4).tolist(),
            "atoms": np.round(r["atoms"], 4).tolist(),
            "z_cos": np.round(r["z_cos"], 3).tolist(),
            "gt_cos": np.round(r["gt_cos"], 3).tolist(),
            "x_cos": np.round(r["x_cos"], 3).tolist(),
            "atom_feat_cos": np.round(r["atom_feat_cos"], 3).tolist(),
            "r_gt": round(r["r_gt"], 3), "r_x": round(r["r_x"], 3),
            "atom_gap": round(r["atom_gap"], 3),
            "loss": [round(float(np.mean(losses[exp][i:i + 50])), 4)
                     for i in range(0, len(losses[exp]), 50)],
        }
    with open(path, "w") as f:
        json.dump(out, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64, help="f_true hidden width")
    ap.add_argument("--p_keep", type=float, default=0.6)
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--n_export", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(8)

    # 두 실험이 완전히 같은 f_true를 공유
    f_true = TrueMixing(args.hidden, torch.Generator().manual_seed(1234))

    results, losses = {}, {}
    for exp in (1, 2):
        print(f"Experiment {exp}")
        enc, losses[exp] = train(exp, f_true, args, args.seed)
        results[exp] = evaluate(enc, f_true, args, args.seed)
        r = results[exp]
        print(f"  corr(z centroid cos, true atom-overlap cos) = {r['r_gt']:.3f}")
        print(f"  corr(z centroid cos, X-space centroid cos)  = {r['r_x']:.3f}")
        print(f"  concentration (mean resultant length) per feature: "
              + ", ".join(f"{n}={c:.2f}" for n, c in zip(NAMES, r["concentration"])))
        print(f"  atom probe gap (cos to member - non-member features) = {r['atom_gap']:.3f}")
        print("  z centroid cosine:\n" + "\n".join(
            "    " + n + " " + " ".join(f"{v:+.2f}" for v in row) for n, row in zip(NAMES, r["z_cos"])))

    plot(results, os.path.join(args.out, "sphere_ex1_ex2.png"))
    export_json(results, losses, args, os.path.join(args.out, "embeddings.json"))
    print("saved:", args.out)


if __name__ == "__main__":
    main()
