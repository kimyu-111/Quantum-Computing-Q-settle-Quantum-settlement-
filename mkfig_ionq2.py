# -*- coding: utf-8 -*-
"""IonQ 실기 측정 분포 그림 — recheck_counts.py 의 검증된 해독 경로를 사용."""
import os, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

# 한글 폰트: 있는 것을 찾아 쓴다 (리눅스 나눔 -> 윈도우 맑은 고딕 -> Noto 순)
for fd in ("/usr/share/fonts/truetype/nanum/",):
    if os.path.isdir(fd):
        for f in os.listdir(fd):
            fm.fontManager.addfont(os.path.join(fd, f))
for name in ("NanumGothic", "Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, ".")
from recheck_counts import prep, score

NAVY, ORANGE, GREY, RED = "#1E2761", "#D9822B", "#C9CDD6", "#C0392B"


def draw(cp, ip, title, sub, out):
    P = prep(ip)
    shots, rows, best = score(cp, P)
    ok, bad = {}, {}
    for s, f, c, _ in rows:
        d = ok if f else bad
        d[s] = d.get(s, 0) + c
    xs = sorted(set(list(ok) + list(bad)))
    yo = np.array([ok.get(v, 0) for v in xs], float)
    yb = np.array([bad.get(v, 0) for v in xs], float)
    xs = np.array(xs, float)

    fig, ax = plt.subplots(figsize=(7.6, 3.2), dpi=220)
    w = 0.62
    ax.bar(xs, yb, width=w, color=GREY, label="잔고 초과 (규칙 위반)")
    ax.bar(xs, yo, width=w, bottom=yb, color=NAVY, label="실행 가능")
    hit = ok.get(best, 0)
    ax.bar([best], [hit], width=w, bottom=[bad.get(best, 0)], color=ORANGE,
           label="최적 금액 도달")

    top = (yo + yb).max()
    ax.set_ylim(0, top * 1.30)
    ax.set_xlim(xs.min() - 1.2, xs.max() + 2.2)
    ax.annotate("최적 %.0f — %d샷 (%.1f%%)" % (best, hit, 100 * hit / shots),
                xy=(best, hit + bad.get(best, 0)), xytext=(0, 14),
                textcoords="offset points", ha="center", fontsize=9,
                color=ORANGE, weight="bold",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.1))
    feas = int(yo.sum())
    ax.text(0.99, 0.93, "실행 가능 %d샷 (%.1f%%) · 서로 다른 결과 %d개 / %d샷"
            % (feas, 100 * feas / shots, len(rows), shots),
            transform=ax.transAxes, ha="right", fontsize=8.3, color="#5A6270")

    ax.set_xlabel("처리 금액 (단위)", fontsize=9.5)
    ax.set_ylabel("관측 샷 수", fontsize=9.5)
    ax.set_title(title, fontsize=12, weight="bold", pad=16, color=NAVY)
    ax.text(0.5, 1.045, sub, transform=ax.transAxes, ha="center",
            fontsize=8.6, color="#5A6270")
    ax.legend(frameon=False, fontsize=8.4, loc="upper left", ncol=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#B8BEC9"); ax.spines["bottom"].set_color("#B8BEC9")
    ax.tick_params(labelsize=8.5, colors="#5A6270")
    ax.grid(axis="y", color="#EEF0F4", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out, "| 최적", hit, "| 실행가능", feas, "| 샷", shots)


draw("ionq_qpu_counts_01a0134b.json", "shock_instance.json",
     "IonQ Forte-1 실기 1차 — 평시 교착 18큐빗",
     "job 01a0134b · 1,000샷 · 결제 8건 / 은행 6개 · 게이지 해제 후 결제 조합 기준 채점",
     "results/figs/ionq_qpu_1_hist.png")

draw("ionq_qpu_counts_01a0144c.json", "shock_stress70.json",
     "IonQ Forte-1 실기 2차 — 장애·충격 70% 교착 20큐빗",
     "job 01a0144c · 1,000샷 · 결제 8건 / 은행 5개 · 게이지 해제 후 결제 조합 기준 채점",
     "results/figs/ionq_qpu_2_hist.png")
