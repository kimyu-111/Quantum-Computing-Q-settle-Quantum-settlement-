"""
qs_figures — 기획서용 그래프 8개
================================================================
결과 파일(results/*.json)을 읽어 그림을 저장한다.
라벨은 영어로 쓴다 (이 환경에 한글 글꼴이 없어 깨지기 때문.
기획서 그림도 영어 라벨이 일반적이라 그대로 써도 된다).
각 그림 함수는 재료가 없으면 조용히 건너뛴다 (부분 실행 대비).
================================================================
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = "results/figs"

EN = {"전이": "Transfer (0 evals)", "이상적QAA(상한선)": "Ideal annealing (upper bound)",
      "고전SA(QUBO)": "Classical SA", "기본": "QAOA baseline",
      "어닐링출발": "TQA init", "사다리": "Layerwise (INTERP)",
      "꼬리평균": "CVaR", "워름스타트": "Warm start", "워름0.10": "Warm eps=0.10",
      "워름+꼬리": "Warm+CVaR", "벌점이중화": "Dual penalty"}


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    path = os.path.join(FIGDIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    저장: {path}")
    return path


def f1_ladder(ladder_rows):
    """크기별 성능. 두 칸으로 나눈다.

    ★ 금액비(수선 후)는 크기와 무관하게 전부 1.00 이 나온다 — 수선기가
      모든 답을 살려내기 때문. 그래서 그리면 평평한 직선이 되어 아무것도
      못 보여준다(2026-07-26 실측). 대신 두 가지를 그린다:
        왼쪽  에너지점수 = 양자 상태 자체의 품질 (1.0 최적 / 0.0 찍기)
        오른쪽 가용률    = 수선 전에 규칙을 지킨 비율 = 수선기 부담
    """
    if not ladder_rows:
        return
    rows = [r for r in ladder_rows if r.get("mode") == "normal"]
    if not rows:
        rows = ladder_rows
    variants = sorted({r["variant"] for r in rows})
    has_e = any(r.get("energy_score") is not None for r in rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        pts_e, pts_f = {}, {}
        for r in sub:
            if r.get("energy_score") is not None:
                pts_e.setdefault(r["qubits"], []).append(r["energy_score"])
            pts_f.setdefault(r["qubits"], []).append(r["feas_rate"])
        lab = EN.get(v, v)
        if pts_e:
            xs = sorted(pts_e)
            axes[0].plot(xs, [float(np.median(pts_e[x])) for x in xs],
                         "o-", label=lab)
        xs = sorted(pts_f)
        axes[1].plot(xs, [float(np.mean(pts_f[x])) * 100 for x in xs],
                     "o-", label=lab)

    if has_e:
        axes[0].axhline(0, color="k", ls=":", lw=1)
        axes[0].set_ylabel("Energy score (1=optimal, 0=random)")
        axes[0].set_title("Quantum state quality vs size")
    else:
        axes[0].text(0.5, 0.5, "energy_score not recorded\n(re-run stage 3-5)",
                     ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("Quantum state quality vs size")
    axes[0].set_xlabel("Qubits")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Qubits")
    axes[1].set_ylabel("Feasible shots before repair (%)")
    axes[1].set_title("Repair-layer load: how often rules are broken")
    axes[1].set_ylim(0, 105)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    _save(fig, "f1_ladder.png")


def f2_pareto(pareto):
    if not pareto:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    ax = axes[0]
    tf = pareto["true_front"]
    ax.plot([p[0] for p in tf], [p[1] for p in tf], "k*-", ms=10,
            label=f"True front ({len(tf)} pts)")
    ns = pareto.get("nonsupported") or []
    if ns:
        ax.scatter([p[0] for p in ns], [p[1] for p in ns], s=260,
                   facecolors="none", edgecolors="red", linewidths=2,
                   label=f"Non-supported ({len(ns)}) — WSM can never reach",
                   zorder=5)
    styles = {"WSM-SA": "o--", "WSM-Quantum": "s--", "eps-CM (MILP)": "^:"}
    for name, pts in pareto["methods"].items():
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    styles.get(name, "x-"), label=name, alpha=0.8)
    ax.set_xlabel("Unsettled value")
    ax.set_ylabel("Actual liquidity used")
    ax.set_title("Pareto front recovery")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax2 = axes[1]
    names = list(pareto["hv"].keys())
    vals = [pareto["hv"][k] for k in names]
    ax2.bar(range(len(names)), vals, color=["#333"] + ["#4a7"] * (len(names) - 1))
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=15, fontsize=8)
    ax2.set_ylabel("Hypervolume (higher = better)")
    ax2.set_title("Front quality (HV)")
    _save(fig, "f2_pareto.png")


def f3_milp_time(scaling_rows):
    if not scaling_rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = [r["npay"] for r in scaling_rows]
    ax.plot(xs, [r["t_milp"] for r in scaling_rows], "o-", label="Exact (HiGHS)")
    ax.plot(xs, [r["t_sa"] for r in scaling_rows], "s-", label="SA (fixed budget)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Payments")
    ax.set_ylabel("Time (s)")
    ax.set_title("Classical solver time vs size (full synthetic data)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    _save(fig, "f3_milp_time.png")


def f4_resource(slices_meta):
    if not slices_meta:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    pairs = sorted((m["npay"], m["qubits"]) for m in slices_meta)
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    ax.plot(xs, ys, "o-", label="Qubits needed (conditional slack, measured)")
    if len(xs) >= 2:                       # 추세를 연장해 한계 도달점 표시
        k = np.polyfit(xs, ys, 1)
        x_hit = (36 - k[1]) / k[0] if k[0] > 0 else None
        if x_hit and x_hit > max(xs):
            ax.plot([max(xs), x_hit], [max(ys), 36], "b:", alpha=0.6)
            ax.annotate(f"~{x_hit:.0f} payments\nreach IonQ limit",
                        xy=(x_hit, 36), fontsize=8,
                        xytext=(x_hit * 0.62, 44),
                        arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.axhline(36, color="tab:red", ls="--", label="IonQ Forte (36 qubits)")
    ax.axhline(80, color="tab:purple", ls=":", label="Pasqal (80 atoms)")
    ax.set_xlabel("Payments in slice")
    ax.set_ylabel("Qubits")
    ax.set_title("Resource estimate: qubits vs payments")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "f4_resource.png")


def f5_seed_stability(stage1_rows, n_boot=200):
    if not stage1_rows:
        return
    variants = sorted({r["variant"] for r in stage1_rows})
    def _val(r):
        return r["energy_score"] if r.get("energy_score") is not None \
            else r["value_ratio"]
    by_v = {v: [_val(r) for r in stage1_rows if r["variant"] == v]
            for v in variants}
    max_seeds = min(len(x) for x in by_v.values())
    if max_seeds < 3:
        return
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    sizes = list(range(2, max_seeds + 1))
    flip = []
    full_winner = max(variants, key=lambda v: np.median(by_v[v]))
    for k in sizes:
        wins = 0
        for _ in range(n_boot):
            meds = {v: np.median(rng.choice(by_v[v], k, replace=False))
                    for v in variants}
            if max(meds, key=meds.get) == full_winner:
                wins += 1
        flip.append(1 - wins / n_boot)
    ax.plot(sizes, [f * 100 for f in flip], "o-")
    ax.axhline(5, color="tab:red", ls="--", lw=1, label="5% risk")
    ax.legend(fontsize=8)
    ax.set_xlabel("Number of seeds used")
    ax.set_ylabel("Chance of picking a different winner (%)")
    ax.set_title("Why few seeds lie: winner instability vs #seeds")
    ax.grid(alpha=0.3)
    _save(fig, "f5_seed_stability.png")


def f6_walls(diag_rows):
    if not diag_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    xs = [d["qubits"] for d in diag_rows]
    axes[0].plot(xs, [d["neg_before"] * 100 for d in diag_rows], "o--",
                 label="before flip")
    axes[0].plot(xs, [d["neg_after"] * 100 for d in diag_rows], "s-",
                 label="after flip")
    axes[0].set_xlabel("Qubits")
    axes[0].set_ylabel("Negative coupling weight (%)")
    axes[0].set_title("Wall 1: negative couplings vs size")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(xs, [d["dist_ratio"] for d in diag_rows], "o-")
    axes[1].axhline(38 * 2 / 5, color="tab:red", ls="--",
                    label="device span limit")
    axes[1].set_xlabel("Qubits")
    axes[1].set_ylabel("Required distance ratio")
    axes[1].set_title("Wall 4: radius pressure vs size")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    _save(fig, "f6_walls.png")


def f7_shock(shock_summary):
    if not shock_summary:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    methods = [("greedy", "Greedy (by value)"), ("fifo", "FIFO"),
               ("sa", "Simulated annealing")]
    xs = np.arange(len(methods))
    a = [shock_summary["평시"][k] * 100 for k, _ in methods]
    b = [shock_summary["충격"][k] * 100 for k, _ in methods]
    ax.bar(xs - 0.18, a, 0.36, label="Normal day")
    ax.bar(xs + 0.18, b, 0.36, label="Post-outage backlog")
    ax.set_xticks(xs)
    ax.set_xticklabels([n for _, n in methods], fontsize=9)
    ax.set_ylabel("Quality vs optimum (%)")
    ax.set_title("Heuristics tuned for normal days degrade under shock")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "f7_shock.png")


def f8_transfer(gate):
    if not gate:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.scatter(gate["full_evals"], gate["full_vals"], s=60, label="Full optimize")
    ax.scatter(gate["tr_evals"], gate["tr_vals"], s=60, marker="^",
               label="Parameter transfer")
    ax.set_xlabel("Circuit evaluations used")
    ax.set_ylabel("Value ratio")
    ax.set_title(f"Transfer gate at {gate.get('qubits','?')} qubits: "
                 f"{'PASS' if gate.get('passed') else 'FAIL'}")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("symlog")
    _save(fig, "f8_transfer.png")


def f9_boundary(diags, ladder_rows=None, neg_tol=0.05):
    """실패 경계 지도 — 크기별로 어느 벽이 통과/실패인지, 우회 전후 비교.

    "어디까지 되고 어디서부터 안 되나"를 한 장으로 보여준다.
    왼쪽 = 우회 전(원래 QUBO 그대로) / 오른쪽 = 우회 후(뒤집기 적용).
    초록 = 통과, 빨강 = 실패.
    """
    if not diags:
        return
    diags = sorted(diags, key=lambda d: d["qubits"])
    qs = [d["qubits"] for d in diags]
    walls = ["Negative couplings\n(Pasqal wall 1)",
             "Radius fit\n(Pasqal wall 4)",
             "Atom count\n(Pasqal wall 2)"]

    before = np.array([
        [1 if d["neg_before"] <= neg_tol else 0 for d in diags],
        [1 if d["radius_ok"] else 0 for d in diags],
        [1 if d["atoms_ok"] else 0 for d in diags]], dtype=float)
    after = np.array([
        [1 if d["neg_after"] <= neg_tol else 0 for d in diags],
        [1 if d["radius_ok"] else 0 for d in diags],
        [1 if d["atoms_ok"] else 0 for d in diags]], dtype=float)

    if ladder_rows:
        fr = {}
        for r in ladder_rows:
            if r.get("mode") == "normal" and r["variant"] != "고전SA(QUBO)":
                fr.setdefault(r["qubits"], []).append(r["feas_rate"])
        if fr:
            walls.append("Rule compliance\nbefore repair (>20%)")
            row = [1 if np.mean(fr.get(q, [0])) > 0.2 else 0 for q in qs]
            before = np.vstack([before, row])
            after = np.vstack([after, row])

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d94545", "#3f9c58"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4), sharey=True)
    for ax, M, title in ((axes[0], before, "Before mitigation"),
                         (axes[1], after, "After mitigation (label flipping)")):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(qs)))
        ax.set_xticklabels(qs)
        ax.set_xlabel("Qubits")
        ax.set_title(title, fontsize=10)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, "PASS" if M[i, j] else "FAIL", ha="center",
                        va="center", color="white", fontsize=8, weight="bold")
        ax.set_xticks(np.arange(-.5, len(qs), 1), minor=True)
        ax.set_yticks(np.arange(-.5, M.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
    axes[0].set_yticks(range(before.shape[0]))
    axes[0].set_yticklabels(walls, fontsize=8)
    fig.suptitle("Failure boundary map: what breaks, and where", fontsize=12)
    _save(fig, "f9_boundary.png")


def mitigation_table(diags, ladder_rows=None):
    """'우회 전 vs 후'를 숫자 표로 (보고서에 그대로 들어갈 재료)."""
    if not diags:
        return []
    ok_before = [d["qubits"] for d in diags if d["neg_before"] <= 0.05]
    ok_after = [d["qubits"] for d in diags if d["neg_after"] <= 0.05]
    nb = float(np.mean([d["neg_before"] for d in diags]))
    na = float(np.mean([d["neg_after"] for d in diags]))
    rows = [("음수 결합 비중(평균)", f"{nb*100:.0f}%", f"{na*100:.0f}%"),
            ("음수 벽 통과 최대 큐빗",
             f"{max(ok_before) if ok_before else 0}",
             f"{max(ok_after) if ok_after else 0}"),
            ("반경 벽 통과", f"{sum(d['radius_ok'] for d in diags)}/{len(diags)}",
             f"{sum(d['radius_ok'] for d in diags)}/{len(diags)}")]
    if ladder_rows:
        fr = [r["feas_rate"] for r in ladder_rows
              if r.get("mode") == "normal" and r["variant"] != "고전SA(QUBO)"]
        if fr:
            rows.append(("수선 전 규칙 준수율(양자 평균)", "-",
                         f"{np.mean(fr)*100:.0f}%"))
    return rows