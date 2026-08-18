"""
qs_pareto — 균형선(파레토) 도구
================================================================
목표 두 개(못 보낸 금액 ↓, 실제 유동성 사용 ↓)를 동시에 볼 때의 도구들.

  true_front : 정답 균형선 (결제 조합 전수)
  wsm_sweep  : 가중치를 바꿔가며 푸는 방식 (지금까지 쓰던 방식)
               ★ 한계: 균형선의 오목한 구간은 절대 못 찾는다 (수학적 사실)
  ecm_milp   : ε-제약법 — "유동성은 ε 이하로 묶고 금액을 최대화"
               오목한 구간까지 찾는다. WSM의 구멍을 메우는 짝.
  hv2d       : 하이퍼볼륨 — 균형선의 품질을 숫자 하나로.
               (기준점 기준, 찾은 점들이 덮는 넓이. 클수록 좋다)

주의: 채점 축은 '실제 유동성 사용(liq_used)'이다.
     QUBO 안에는 제곱(불균형)이 들어가지만 채점은 진짜 잣대로 한다.
================================================================
"""
import numpy as np

import qs_core as C


def eval_point(inst, x):
    o = C.raw_objectives(inst, x)
    return (o["unsettled"], o["liq_used"])


def nondominated(points):
    """둘 다 작을수록 좋은 2차원에서, 지지 않는 점만 남긴다."""
    pts = sorted(set(points))
    out, best_y = [], np.inf
    for x, y in pts:
        if y < best_y - 1e-12:
            out.append((x, y))
            best_y = y
    return out


def true_front(inst, cap=16):
    """결제 조합 전수로 만든 정답 균형선 (가용해만)."""
    npay = len(inst.payments)
    if npay > cap:
        raise ValueError(f"결제 {npay}건 > 전수 상한 {cap}")
    amounts = np.array(inst.amounts, dtype=float)
    A = C.coeff_matrix(inst)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    idx = np.arange(1 << npay, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(npay)) & 1).astype(float)
    net = X @ A.T
    ok = np.all(net <= bal[None, :] + 1e-9, axis=1)
    uns = amounts.sum() - X @ amounts
    liq = np.maximum(net, 0).sum(axis=1)
    return nondominated(list(zip(uns[ok], liq[ok])))


def hv2d(points, ref):
    """하이퍼볼륨(2차원, 최소화). 손계산 예제: 점 (1,3),(2,2),(3,1),
       기준점 (4,4) -> 1+2+3 = 6."""
    pts = nondominated(points)
    pts = [(x, y) for x, y in pts if x <= ref[0] and y <= ref[1]]
    if not pts:
        return 0.0
    hv, prev_x = 0.0, None
    best_y = ref[1]
    xs = sorted(pts)
    for i, (x, y) in enumerate(xs):
        nxt = xs[i + 1][0] if i + 1 < len(xs) else ref[0]
        best_y = min(best_y, y)
        hv += max(0.0, nxt - x) * max(0.0, ref[1] - best_y)
    return float(hv)


def wsm_sweep(inst, solver_fn, weights_list=None):
    """가중치 스윕. solver_fn(inst, weights) -> 비트열."""
    if weights_list is None:
        weights_list = [(1.0, wl, 0.0)
                        for wl in (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)]
    pts, sols = [], []
    for w in weights_list:
        x = solver_fn(inst, w)
        fixed, _ = C.repair(inst, x)
        pts.append(eval_point(inst, fixed))
        sols.append((w, fixed))
    return nondominated(pts), pts, sols


def ecm_milp(inst, eps_list=None):
    """ε-제약법 (정확솔버로): 유동성 사용 <= ε 로 묶고 금액 최대화.
       유동성 사용 = 양수 순유출 합은 그대로는 일차식이 아니라서
       은행마다 보조 변수 y(연속)를 둔다: y >= 순유출, y >= 0, 합 y <= ε."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    amounts = np.array(inst.amounts, dtype=float)
    A = C.coeff_matrix(inst)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    npay, nb = len(amounts), len(inst.banks)

    if eps_list is None:
        full_liq = float(np.maximum(A @ np.ones(npay), 0).sum())
        eps_list = np.linspace(0, full_liq, 9)

    pts = []
    for eps in eps_list:
        cvec = np.concatenate([-amounts, np.zeros(nb)])
        # 제약 1: A x - y <= 0   (y 가 순유출 이상)
        A1 = np.hstack([A, -np.eye(nb)])
        # 제약 2: A x <= 잔고    (규칙)
        A2 = np.hstack([A, np.zeros((nb, nb))])
        # 제약 3: 합 y <= eps
        A3 = np.concatenate([np.zeros(npay), np.ones(nb)])[None, :]
        cons = [LinearConstraint(A1, -np.inf, 0),
                LinearConstraint(A2, -np.inf, bal),
                LinearConstraint(A3, -np.inf, eps)]
        integ = np.concatenate([np.ones(npay), np.zeros(nb)])
        res = milp(c=cvec, constraints=cons, integrality=integ,
                   bounds=Bounds(np.zeros(npay + nb),
                                 np.concatenate([np.ones(npay),
                                                 np.full(nb, np.inf)])))
        if res.success:
            x = tuple(int(round(v)) for v in res.x[:npay])
            pts.append(eval_point(inst, x))
    return nondominated(pts), pts


def enumerate_front(inst, cap=16):
    """정답 균형선 + 가중합이 원리적으로 도달 가능한 점(지원점) 구분.
       비지원점 = 아무리 촘촘히 가중치를 쓸어도 가중합이 못 찾는 점.
       ★ 이 구분을 안 하고 '가중합이 놓쳤다'고 쓰면, 가중치를 성기게 준
         탓인지 원리적 한계인지 구별이 안 되어 반박당한다. (2026-07-26 실측)"""
    npay = len(inst.payments)
    if npay > cap:
        raise ValueError(f"결제 {npay}건 > 상한 {cap}")
    A = C.coeff_matrix(inst)
    bal = np.array([inst.balances[b] for b in inst.banks], dtype=float)
    amt = np.array(inst.amounts, dtype=float)
    idx = np.arange(1 << npay, dtype=np.int64)
    X = ((idx[:, None] >> np.arange(npay)) & 1).astype(float)
    net = X @ A.T
    ok = np.all(net <= bal[None, :] + 1e-9, axis=1)
    uns = amt.sum() - X @ amt
    liq = np.maximum(net, 0).sum(axis=1)
    front = nondominated(list(zip(uns[ok], liq[ok])))

    ws = np.concatenate([[0.0], np.logspace(-4, 4, 200)])
    pts = []
    for w in ws:
        sc = np.where(ok, uns + w * liq, np.inf)
        k = int(np.argmin(sc))
        pts.append((float(uns[k]), float(liq[k])))
    supported = nondominated(pts)
    ns = [t for t in front
          if not any(abs(t[0] - g[0]) < 1e-9 and abs(t[1] - g[1]) < 1e-9
                     for g in supported)]
    return dict(front=front, supported=supported, nonsupported=ns,
                X=X, ok=ok, uns=uns, liq=liq, net=net)


def wsm_exact_sweep(pre, n_weights=41):
    """가중합을 정확히 풀어 쓸어본다 (방법 자체의 한계만 남기기 위해).
       가중치를 촘촘히 줘야 공정한 비교가 된다."""
    ws = np.concatenate([[0.0], np.logspace(-3, 3, n_weights - 1)])
    pts = []
    for w in ws:
        sc = np.where(pre["ok"], pre["uns"] + w * pre["liq"], np.inf)
        k = int(np.argmin(sc))
        pts.append((float(pre["uns"][k]), float(pre["liq"][k])))
    return nondominated(pts), pts


def recovery_rate(found, truth, tol=1e-6):
    """정답 균형선의 점 중 몇 %를 찾았나."""
    hit = sum(1 for t in truth
              if any(abs(t[0] - f[0]) < tol and abs(t[1] - f[1]) < tol
                     for f in found))
    return hit / max(1, len(truth))