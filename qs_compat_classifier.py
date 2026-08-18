"""
qs_compat_classifier — 호환성 분류기 (기획서 5-5 학습 정책 1단계)
================================================================
grid2d 결과 JSON(단일 실행 또는 병합)을 읽어 다음을 출력한다.

  1) 상관·회귀 계수 재계산      — 본문 표 6-1, 3-4 수치와 대조 (검증 기록용)
  2) 규칙(집중도<=2.0) 대 로지스틱 회귀의 LOO 정확도  — 5-5 수치 갱신용
  3) 학습된 50% 경계, 전이 구간, 오분류 칸 목록

외부 패키지는 numpy만 사용. 난수 없음(결정론적).

실행:
  python qs_compat_classifier.py grid2d.json
두 실행 병합:
  python -c "import json;a=json.load(open('run1.json'));b=json.load(open('run2.json'));json.dump(a+b,open('grid2d_merged.json','w'))"
  python qs_compat_classifier.py grid2d_merged.json

기획서 반영 규칙:
  - 5-5의 [[확인: 40칸 병합본으로 재계산]] 자리에 이 출력의 LOO 수치를 넣는다.
  - "재현·개선" 서사까지만 쓴다. 표본 수십 개 학습을 완성 모델로 쓰지 않는다.
================================================================
"""
import json
import sys

import numpy as np


def load(path):
    with open(path) as f:
        d = json.load(f)
    cols = {}
    for k in ("npay", "nbank", "qA", "qB2", "density", "neg", "neg_flip", "ppb"):
        cols[k] = np.array([r[k] for r in d], float)
    cols["y"] = np.array([1.0 if r["all_removed"] else 0.0 for r in d])
    return d, cols


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def ols(X, t):
    """최소제곱 적합. 계수, 표준오차, 결정계수를 돌려준다."""
    X1 = np.column_stack([X, np.ones(len(t))])
    b = np.linalg.lstsq(X1, t, rcond=None)[0]
    r = t - X1 @ b
    dof = len(t) - X1.shape[1]
    s2 = float(r @ r) / dof
    cov = s2 * np.linalg.inv(X1.T @ X1)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - float(r @ r) / float(((t - t.mean()) ** 2).sum())
    return b, se, r2


def fit_logistic(X, t, lam=0.1, iters=300):
    """L2 규제 로지스틱 회귀 (뉴턴법). 결정론적."""
    X1 = np.column_stack([X, np.ones(len(t))])
    w = np.zeros(X1.shape[1])
    for _ in range(iters):
        z = X1 @ w
        p = 1.0 / (1.0 + np.exp(-z))
        W = p * (1 - p) + 1e-9
        g = X1.T @ (p - t) + lam * w
        H = (X1 * W[:, None]).T @ X1 + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def loo(X, t, lam=0.1):
    """표본 하나 빼기 교차검증. 정확도와 오분류 인덱스를 돌려준다."""
    ok, errs = 0, []
    for i in range(len(t)):
        m = np.ones(len(t), bool)
        m[i] = False
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-12
        w = fit_logistic((X[m] - mu) / sd, t[m], lam)
        z = float(np.append((X[i] - mu) / sd, 1.0) @ w)
        pred = 1.0 if z > 0 else 0.0
        if pred == t[i]:
            ok += 1
        else:
            errs.append(i)
    return ok, errs


def main(path):
    d, c = load(path)
    n = len(d)
    y = c["y"]
    print(f"칸 수 {n} / 완전 제거 {int(y.sum())}")
    print()
    print("[1] 상관 (본문 3-4 대조)")
    print(f"  집중도 ~ 잔여 음수   {corr(c['ppb'], c['neg_flip']):+.3f}   (기획서 병합치 +0.92)")
    print(f"  밀도   ~ 은행 수     {corr(c['density'], c['nbank']):+.3f}   (기획서 병합치 -0.89)")
    print(f"  밀도   ~ 결제 건수   {corr(c['density'], c['npay']):+.3f}   (기획서 병합치 -0.09)")
    print(f"  변환 전 음수 무게 범위  {c['neg'].min():.3f} ~ {c['neg'].max():.3f}")
    print()
    print("[2] 큐빗 관계식 (본문 표 6-1 대조)")
    for name, t, ref in (("인코딩 없음 qA ", c["qA"], "1.50 pay + 3.68 bank + 34.3"),
                         ("본 연구    qB2", c["qB2"], "1.59 pay + 0.13 bank + 2.1")):
        b, se, r2 = ols(np.column_stack([c["npay"], c["nbank"]]), t)
        print(f"  {name} = {b[0]:.2f}(±{se[0]:.2f})·pay + {b[1]:.2f}(±{se[1]:.2f})·bank"
              f" + {b[2]:.1f}(±{se[2]:.1f})   R²={r2:.3f}   (기획서: {ref})")
    print()
    print("[3] 호환성 분류 — 규칙 대 학습 (본문 5-5 갱신용)")
    rule = (c["ppb"] <= 2.0).astype(float)
    print(f"  규칙 '집중도<=2.0 → 제거 가능'      {int((rule == y).sum())}/{n}")
    X1 = c["ppb"].reshape(-1, 1)
    X4 = np.column_stack([c["ppb"], c["density"], c["nbank"], c["npay"]])
    ok1, _ = loo(X1, y)
    ok4, e4 = loo(X4, y)
    print(f"  로지스틱 LOO — 집중도 단독          {ok1}/{n}")
    print(f"  로지스틱 LOO — 4특징                {ok4}/{n}")
    mu, sd = X1.mean(0), X1.std(0) + 1e-12
    w = fit_logistic((X1 - mu) / sd, y)
    print(f"  학습된 50% 경계 (집중도 단독)       {mu[0] - w[1] * sd[0] / w[0]:.2f}")
    rm, nrm = c["ppb"][y == 1], c["ppb"][y == 0]
    print(f"  전이 구간 (제거 최대 ~ 실패 최소)   [{nrm.min():.3f}, {rm.max():.3f}]")
    if e4:
        print("  4특징 오분류 칸 (결제, 은행, 집중도):")
        for i in e4:
            print(f"    ({d[i]['npay']}, {d[i]['nbank']}, {d[i]['ppb']:.2f})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])