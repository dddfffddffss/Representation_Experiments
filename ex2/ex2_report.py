"""ex2 결과 정리: summary.md, 정적 그림 2장, 인터랙티브 뷰어 (단일 HTML + site/ 폴더).

  python ex2_report.py results/ex2_runs.json results
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METHOD_ORDER = ["infonce", "locrl_inf", "locrl_t0.5", "locrl_t0.125", "locrl_t0.03125", "bg_oracle"]
METHOD_LABEL = {"infonce": "InfoNCE", "locrl_inf": "LocRL t=∞", "locrl_t0.5": "LocRL t=1/2", "locrl_t0.125": "LocRL t=1/8",
                "locrl_t0.03125": "LocRL t=1/32", "bg_oracle": "배경 oracle"}
METRICS = [  # (key, 이름, getter)
    ("animal_xbg", "동물 probe: 다른 배경으로 일반화", lambda r: r["metrics"]["probe"]["animal_xbg"]),
    ("animal_conflict", "동물 probe(편향 학습): 소수 조합 정확도", lambda r: r["metrics"]["probe"]["animal_conflict"]),
    ("bg_xanimal", "배경 probe: 다른 동물로 일반화", lambda r: r["metrics"]["probe"]["bg_xanimal"]),
    ("SxN", "중심 분산 중 S×N 상호작용 비율", lambda r: r["metrics"]["geo"]["anova"]["SxN"]),
    ("par_bg", "배경 이동 평행성 (cos)", lambda r: r["metrics"]["geo"]["parallel"]["bg"]),
    ("par_animal", "동물 이동 평행성 (cos)", lambda r: r["metrics"]["geo"]["parallel"]["animal"]),
]


def methods_in(runs):
    present = {r["spec"]["method"] for r in runs}
    return [m for m in METHOD_ORDER if m in present] + sorted(present - set(METHOD_ORDER))


def group(runs):
    g = defaultdict(list)
    for r in runs:
        s = r["spec"]
        g[(s["balance"], s["method"], s["p"], s["dim"])].append(r)
    return g


def mean_sd(rs, get):
    v = np.array([get(r) for r in rs])
    return v.mean(), v.std()


def summary_md(data, path):
    runs = data["runs"]
    g = group(runs)
    methods = methods_in(runs)
    balances = sorted({r["spec"]["balance"] for r in runs}, key=lambda b: b != "x")
    lines = ["# ex2 요약 (seed 평균 ± 표준편차)", "",
             f"설정: {json.dumps({k: data['config'][k] for k in ('steps', 'batch', 'tau', 'J', 'pos')}, ensure_ascii=False)}", ""]
    seen = set()
    for r in runs:
        k = (r["spec"]["balance"], r["spec"]["seed"])
        if k in seen:
            continue
        seen.add(k)
        w = r["world"]
        lines.append(f"- world balance={k[0]} seed={k[1]}: 동물 원자 배율 a={w['animal_scale']:.3f}, "
                     f"X 쌍거리 배경만={w['x_pairs']['bg_swap']:.2f} 동물만={w['x_pairs']['animal_swap']:.2f}, "
                     f"X 중심 분산 S/N/SxN={w['x_anova']['S']:.2f}/{w['x_anova']['N']:.2f}/{w['x_anova']['SxN']:.3f}")
    for balance in balances:
        ps = sorted({r["spec"]["p"] for r in runs if r["spec"]["balance"] == balance})
        dims = sorted({r["spec"]["dim"] for r in runs if r["spec"]["balance"] == balance})
        for key, name, get in METRICS:
            lines += ["", f"## balance={balance} · {name}", "",
                      "| 방법 | " + " | ".join(f"{d}D p={p}" for d in dims for p in ps) + " |",
                      "|---|" + "---|" * (len(dims) * len(ps))]
            for m in methods:
                cells = []
                for d in dims:
                    for p in ps:
                        rs = g.get((balance, m, p, d))
                        cells.append(f"{mean_sd(rs, get)[0]:.2f}±{mean_sd(rs, get)[1]:.2f}" if rs else "")
                lines.append(f"| {METHOD_LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def factor_basis(C):
    """조합 중심 (6, d) → 행이 [동물축1, 배경축, 동물축2, 나머지...]인 직교 행렬 (뷰어의 '인자 정렬'과 같음)."""
    M = C.reshape(3, 2, -1)
    d = C.shape[1]
    v = M[:, 1].mean(0) - M[:, 0].mean(0)
    basis = [v / (np.linalg.norm(v) + 1e-12)]
    for vec in list(M.mean(1) - M.mean((0, 1))) + list(np.eye(d)):
        w = vec - sum((vec @ b) * b for b in basis)
        if np.linalg.norm(w) > 1e-6 and len(basis) < d:
            basis.append(w / np.linalg.norm(w))
    rows = [basis[1], basis[0]] + basis[2:]
    return np.array(rows)


def sphere_figure(data, path, balance="x", dim=3, seed=0, ps=(0.5, 0.95)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Baekmuk Dotum", "DejaVu Sans"]
    runs = {(r["spec"]["method"], r["spec"]["p"]): r for r in data["runs"]
            if r["spec"]["balance"] == balance and r["spec"]["dim"] == dim and r["spec"]["seed"] == seed}
    methods = [m for m in methods_in(data["runs"]) if any((m, p) in runs for p in ps)]
    colors = ["#257de0", "#f47230", "#00b894"]
    fig = plt.figure(figsize=(2.9 * len(methods), 6.4))
    pu, pv = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    for row, p in enumerate(ps):
        for col, m in enumerate(methods):
            r = runs.get((m, p))
            ax = fig.add_subplot(len(ps), len(methods), row * len(methods) + col + 1, projection="3d")
            ax.plot_wireframe(np.cos(pu) * np.sin(pv), np.sin(pu) * np.sin(pv), np.cos(pv), color="0.75", lw=0.25, alpha=0.4)
            if r is None:
                continue
            R = factor_basis(np.array(r["centroids"]))
            q = np.array(r["points"]) @ R.T
            lab = np.array(r["labels"])
            for k in range(6):
                s, n = divmod(k, 2)
                pts = q[lab == k]
                ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=9, c=colors[s], marker="o" if n == 0 else "D",
                           alpha=0.6, depthshade=False, linewidths=0)
            for curve in r["bg_curves"]:
                c = np.array(curve) @ R.T
                ax.plot(c[:, 0], c[:, 2], c[:, 1], color="0.15", lw=1.0)
            ax.set_box_aspect((1, 1, 1), zoom=1.45)
            ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
            ax.view_init(elev=18, azim=-60)
            ax.set_axis_off()
            pr = r["metrics"]["probe"]
            ax.set_title(f"{METHOD_LABEL.get(m, m)} · p={p}\n교차배경 {pr['animal_xbg']:.2f} · S×N {r['metrics']['geo']['anova']['SxN']:.2f}",
                         fontsize=9)
    fig.text(0.5, 0.01, f"balance={balance}, {dim}D, seed {seed}. 세로축 = 배경 방향(사막 위), 가로·깊이 = 동물 주효과 평면. "
             "색: 소 파랑 / 말 주황 / 양 청록, ○ 초원 ◇ 사막, 검은 선: 같은 동물의 배경 교체 경로", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sweep_figure(data, path, balance="x"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Baekmuk Dotum", "DejaVu Sans"]
    runs = [r for r in data["runs"] if r["spec"]["balance"] == balance]
    g = group(runs)
    methods = methods_in(runs)
    ps = sorted({r["spec"]["p"] for r in runs})
    dims = sorted({r["spec"]["dim"] for r in runs})
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    shown = [m for m in METRICS if m[0] in ("animal_xbg", "animal_conflict", "SxN", "par_bg")]
    fig, axes = plt.subplots(len(dims), len(shown), figsize=(4.2 * len(shown), 3.4 * len(dims)), squeeze=False)
    x = np.arange(len(ps))
    for i, d in enumerate(dims):
        for j, (key, name, get) in enumerate(shown):
            ax = axes[i, j]
            for k, m in enumerate(methods):
                st = [mean_sd(g[(balance, m, p, d)], get) for p in ps]
                mu, sd = np.array([s[0] for s in st]), np.array([s[1] for s in st])
                ax.plot(x, mu, "-o", color=palette[k % 8], lw=2, ms=4, label=METHOD_LABEL.get(m, m))
                ax.fill_between(x, mu - sd, mu + sd, color=palette[k % 8], alpha=0.1, lw=0)
            if key in ("animal_xbg", "animal_conflict"):
                ax.axhline(1 / 3, color="0.6", lw=1)
                ax.set_ylim(0, 1)
            elif key == "SxN":
                ax.set_ylim(0, 1)
            else:
                ax.axhline(0, color="0.6", lw=1)
                ax.set_ylim(-1, 1)
            ax.set_xticks(x, [str(p) for p in ps])
            ax.set_xlabel("편향 p = P(다수 배경 | 동물)")
            ax.set_title(f"{d}D · {name}", fontsize=10)
            ax.grid(axis="y", color="0.92", lw=1)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    axes[0, -1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_viewer(data, out):
    with open(os.path.join(HERE, "viewer_template.html")) as f:
        tpl = f.read()
    cfg = {k: data["config"][k] for k in ("steps", "batch", "tau", "J", "pos", "n_eval")}
    tpl = tpl.replace("__CONFIG__", json.dumps(cfg))
    runs_json = json.dumps(data["runs"], ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    with open(os.path.join(out, "ex2_viewer.html"), "w") as f:  # 단일 파일 (로컬에서 바로 열기)
        f.write(tpl.replace("__INLINE__", runs_json))
    site = os.path.join(out, "site")
    os.makedirs(site, exist_ok=True)
    with open(os.path.join(site, "index.html"), "w") as f:  # runs.json을 fetch하는 버전 (게시용)
        f.write(tpl.replace("__INLINE__", "null"))
    with open(os.path.join(site, "runs.json"), "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in data["runs"]) + "\n]\n")


def build(path, out):
    with open(path) as f:
        data = json.load(f)
    summary_md(data, os.path.join(out, "summary.md"))
    sphere_figure(data, os.path.join(out, "ex2_spheres.png"))
    sweep_figure(data, os.path.join(out, "ex2_sweep.png"))
    build_viewer(data, out)
    print("report:", out)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
