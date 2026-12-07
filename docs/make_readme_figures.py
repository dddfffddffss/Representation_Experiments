"""Readme.md에 넣는 3D 임베딩 예시 그림 두 장을 저장된 결과에서 그린다 (학습 없음).

  python docs/make_readme_figures.py
  → docs/ex1_embedding.png  (ex1/results/embeddings.json)
  → docs/ex2_embedding.png  (ex2/results/ex2_runs.json, balance x · 3D · seed 0)

구면은 정사영으로 그린다. 앞쪽 반구는 진하게, 뒤쪽 반구는 흐리게 그린다.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs")
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "Baekmuk Dotum", "DejaVu Sans"], "font.size": 11})
INK, MUTE, GRID = "#191919", "#666666", "#d9d9d9"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # 검증된 기본 categorical 순서
HALO = [pe.withStroke(linewidth=3.5, foreground="white")]


def tilt(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def globe(ax, R):
    """단위구 윤곽과 앞쪽 반구의 위도·경도선 (R: 데이터 → 화면 회전, 화면 좌표 x 오른쪽 · y 위 · z 관찰자 쪽)."""
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="#bdbdbd", lw=1)
    lines = [np.stack([np.sqrt(1 - h * h) * np.cos(t), np.full_like(t, h), np.sqrt(1 - h * h) * np.sin(t)], 1)
             for h in (-0.66, -0.33, 0, 0.33, 0.66)]
    lines += [np.stack([np.cos(t) * np.cos(p), np.sin(t), np.cos(t) * np.sin(p)], 1) for p in np.arange(6) * np.pi / 6]
    for L in lines:
        q = L @ R.T
        q[q[:, 2] < 0] = np.nan
        ax.plot(q[:, 0], q[:, 1], color=GRID, lw=0.6)
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")


def points(ax, q, colors, markers, size=9):
    """앞/뒤 반구를 나눠 뒤쪽부터 그린다."""
    for front in (False, True):
        for mk in set(markers):
            m = (q[:, 2] >= 0) == front
            m &= np.array([x == mk for x in markers])
            if m.any():
                ax.scatter(q[m, 0], q[m, 1], s=size, c=[colors[i] for i in np.flatnonzero(m)], marker=mk,
                           alpha=0.8 if front else 0.18, linewidths=0, zorder=2 + front)


def labels(ax, items, min_gap=0.17):
    """(x, y, 글자, 색) 목록을 서로 겹치지 않게 조금씩 밀어서 적는다."""
    placed = []
    for x, y, txt, col in sorted(items, key=lambda v: -v[1]):
        lx, ly = x + 0.09, y + 0.07
        for _ in range(30):
            if all(abs(lx - px) > 0.55 or abs(ly - py) > min_gap for px, py in placed):
                break
            ly -= 0.05
        placed.append((lx, ly))
        if abs(ly - y - 0.07) > 0.02:
            ax.plot([x, lx - 0.02], [y, ly + 0.03], color=MUTE, lw=0.7, zorder=5)
        ax.text(lx, ly, txt, color=INK, fontsize=11, fontweight="bold", path_effects=HALO, zorder=6, va="center")


def centroid_marks(ax, q, colors, markers):
    for i in range(len(q)):
        ax.scatter(q[i, 0], q[i, 1], s=95, c=colors[i], marker=markers[i], edgecolors="white", linewidths=2,
                   alpha=1 if q[i, 2] >= 0 else 0.45, zorder=4)


def view_toward(C):
    """중심들이 잘 보이도록: 평균 방향을 관찰자 쪽(z), 중심 분산의 첫 주성분을 가로축으로."""
    U = C / np.linalg.norm(C, axis=1, keepdims=True)
    m = U.mean(0)
    _, _, Vt = np.linalg.svd(U - U.mean(0))
    z = m / np.linalg.norm(m) if np.linalg.norm(m) > 0.3 else Vt[2]
    x = Vt[0] - (Vt[0] @ z) * z
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def ex1_figure():
    d = json.load(open(os.path.join(ROOT, "ex1", "results", "embeddings.json")))
    names = list(d["features"])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.9))
    titles = {"1": "1-a 노이즈 positive", "2": "1-b 원자 마스킹 positive"}
    for ax, (e, r) in zip(axes, d["experiments"].items()):
        P = np.array(r["points"])
        k, Z = P[:, 0].astype(int), P[:, 1:]
        C = np.array(r["centroids"])
        R = view_toward(C)
        globe(ax, R)
        q = Z @ R.T
        points(ax, q, [CAT[i] for i in k], ["o"] * len(k), size=7)
        qc = C @ R.T
        centroid_marks(ax, qc, CAT, ["o"] * 6)
        labels(ax, [(qc[i, 0], qc[i, 1], names[i], CAT[i]) for i in range(6)])
        ax.set_title(f"{titles[e]}\n정답 공유 구조와의 상관 {r['r_gt']:.2f}", fontsize=12, color=INK)
    fig.text(0.5, 0.02, "점: sample (feature별 색) · 큰 점과 글자: feature 중심 · E = A∪B, F = C∪D · 흐린 점은 구 뒤쪽",
             ha="center", fontsize=10, color=MUTE)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.08, wspace=0.04)
    fig.savefig(os.path.join(OUT, "ex1_embedding.png"), dpi=200)
    plt.close(fig)


def factor_view(C):
    """ex2 뷰어의 '인자 정렬': 세로축 = 배경 방향(사막 위), 가로·깊이 = 동물 주효과 평면, 위에서 약간 내려다봄."""
    M = C.reshape(3, 2, -1)
    v = M[:, 1].mean(0) - M[:, 0].mean(0)
    basis = [v / np.linalg.norm(v)]
    for vec in list(M.mean(1) - M.mean((0, 1))) + list(np.eye(3)):
        w = vec - sum((vec @ b) * b for b in basis)
        if np.linalg.norm(w) > 1e-6 and len(basis) < 3:
            basis.append(w / np.linalg.norm(w))
    return tilt(0.45) @ np.array([basis[1], basis[0], basis[2]])


def ex2_figure():
    runs = {r["key"]: r for r in json.load(open(os.path.join(ROOT, "ex2", "results", "ex2_runs.json")))["runs"]}
    panels = [("infonce", 0.5, "InfoNCE · 편향 없음 (p = 0.5)"), ("infonce", 0.95, "InfoNCE · 편향 p = 0.95"),
              ("locrl_t0.5", 0.5, r"LocRL $t=\bar{D}/2$ · p = 0.5")]
    AN, BG = ["소", "말", "양"], ["초원", "사막"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.9))
    for ax, (m, p, title) in zip(axes, panels):
        r = runs[f"x|instance|{m}|p{p}|d3|s0"]
        Z, lab, C = np.array(r["points"]), np.array(r["labels"]), np.array(r["centroids"])
        R = factor_view(C)
        globe(ax, R)
        q = Z @ R.T
        points(ax, q, [CAT[k // 2] for k in lab], ["o" if k % 2 == 0 else "D" for k in lab], size=8)
        for s, curve in enumerate(r["bg_curves"]):
            c = np.array(curve) @ R.T
            ax.plot(c[:, 0], c[:, 1], color=CAT[s], lw=2, zorder=3, solid_capstyle="round",
                    path_effects=[pe.withStroke(linewidth=3.8, foreground="white")])
            ax.annotate("", xy=c[-1, :2], xytext=c[-3, :2], zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=CAT[s], lw=2, mutation_scale=13))
        U = C / np.linalg.norm(C, axis=1, keepdims=True)
        qc = U @ R.T
        centroid_marks(ax, qc, [CAT[k // 2] for k in range(6)], ["o" if k % 2 == 0 else "D" for k in range(6)])
        labels(ax, [(qc[k, 0], qc[k, 1], f"{AN[k // 2]}·{BG[k % 2]}", CAT[k // 2]) for k in range(6)])
        pr, geo = r["metrics"]["probe"], r["metrics"]["geo"]
        ax.set_title(f"{title}\n교차 배경 정확도 {pr['animal_xbg']:.2f} · S×N {geo['anova']['SxN']:.2f}", fontsize=12, color=INK)
    fig.text(0.5, 0.02, "색: 소 파랑 · 말 주황 · 양 청록   ○ 초원 ◇ 사막   선: 같은 동물을 초원→사막으로 보간한 경로   "
             "세로축 = 배경 방향(사막 위) · 3D · seed 0", ha="center", fontsize=10, color=MUTE)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.07, wspace=0.04)
    fig.savefig(os.path.join(OUT, "ex2_embedding.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ex1_figure()
    ex2_figure()
    print("saved:", OUT)
