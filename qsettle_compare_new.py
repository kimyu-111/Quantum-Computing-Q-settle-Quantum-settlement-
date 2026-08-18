"""
Q-Settle : 방법론 전체 비교 + 새 방법 등록소
================================================================
이 파일이 하는 일 두 가지:
  1) Pasqal 쪽과 IonQ 쪽 실험을 한 번에 돌리고 한 장으로 요약한다.
  2) 팀원이 논문에서 찾아온 새 방법을 '등록'하는 자리를 제공한다.

파일 구성:
  qsettle_common.py           공용 도구
  qsettle_pasqal_methods.py   Pasqal 벽 공략 (뒤집기, 뭉개기)
  qsettle_ionq_methods.py     IonQ 벽 공략 (동네 측정, QAOA 변형)
  qsettle_compare_methods.py  <- 지금 이 파일

실행법:
  python3 qsettle_compare_methods.py
  QSETTLE_QUICK=1 python3 qsettle_compare_methods.py   # 빠른 축소판
  QSETTLE_SKIP_QAOA=1 python3 ...                      # braket 없을 때
================================================================
"""
import os

import numpy as np

from qsettle_common import (SCENARIO_MICRO, SCENARIO_TIGHT, all_energies,
                            bits_of, build_qubo, energy, make_instance,
                            neg_stats, offdiag_edges, score_bits, truth_of)
import qsettle_pasqal_method_new as PAS
import qsettle_ion_method_new as ION


# =============================================================
# PART 1. 새 방법 등록소 (팀원 논문용)
# =============================================================
# 팀원이 논문에서 방법을 찾아오면 여기에 등록한다.
#
# 규칙 5개 (스펙 동결 관문의 코드 버전):
#   1) 입출력 모양을 맞춘다.
#        QUBO를 바꾸는 방법  -> (Q, const, cfg) 를 받아 (Q2, const2, info) 반환
#        푸는 방법을 바꾸는  -> ION.make_variants 목록에 한 줄 추가
#   2) 토이 정답지(전수 탐색)와 반드시 대조한다.
#   3) '무엇을 얼마나 내줬는지'를 숫자 하나로 남긴다.
#        (큐빗/게이트/세기폭 절감 % 와 품질 손실 % 의 쌍)
#        이 비율이 자원 추정 절에 그대로 들어간다.
#   4) 논문 원문을 읽고 출처를 주석에 박은 뒤에만 편입한다.
#        요약본이나 AI가 알려준 인용을 그대로 쓰지 않는다.
#   5) 기존 결과를 지우지 말고 나란히 세운다. 진 방법도 기록이 재산이다.

def method_template(Q, const, cfg):
    """새 QUBO 변환 방법 템플릿. 복사해서 쓴다.

    출처: (여기에 논문 제목, 저자, 연도, 식 번호를 적는다)
    한 줄 설명: (초등학생도 알아들을 한 문장)
    """
    Q2, const2 = Q, const                    # 여기에 변환을 구현
    info = dict(qubit_saving=0.0,            # 큐빗 절감 비율
                edge_saving=0.0,             # 결합 절감 비율
                note="미구현")
    return Q2, const2, info


def _flip_transform(Q, const, cfg):
    """뒤집기. 답이 '뒤집힌 언어'로 나오므로 되돌리는 decode를 반드시 함께 준다.

    ★ 이 decode를 빼먹으면 정답이 '규칙 위반'으로 잘못 채점된다.
      (2026-07-25 실제로 겪은 버그. 새 방법 등록 시 제일 흔한 실수.)
    """
    Q2, c2, info = PAS.flip_qubo(Q, const)
    F = set(info["flips"])
    info["decode"] = lambda bits: tuple(
        b ^ (1 if i in F else 0) for i, b in enumerate(bits))
    return Q2, c2, info


def _prune_transform(frac):
    def fn(Q, const, cfg):
        Q2, st = PAS.coarsen_qubo(Q, frac, 0)
        return Q2, const, st            # decode 없음 = 변수 뜻이 그대로
    return fn


TRANSFORMS = {
    # 이름: 함수(Q, const, cfg) -> (Q2, const2, info)
    #   info["decode"]가 있으면 답을 원래 언어로 되돌린 뒤 채점한다.
    "뒤집기": _flip_transform,
    "솎기30": _prune_transform(0.3),
    "솎기50": _prune_transform(0.5),
    # "새방법": method_template,     <- 팀원이 여기에 등록
}


def evaluate_transform(scn, name, fn, penalty=2.0, cfg=None):
    """등록된 변환 하나를 정답지와 대조해 '대가'를 잰다.
       모든 새 방법은 이 함수를 통과해야 편입된다."""
    Q, const, tot, n, _ = build_qubo(scn, penalty)
    e_star = float(all_energies(Q, const).min())
    edges0 = len(offdiag_edges(Q))
    _, _, w_neg0 = neg_stats(Q)

    Q2, c2, info = fn(Q, const, cfg or {})
    edges1 = len(offdiag_edges(Q2))
    _, _, w_neg1 = neg_stats(Q2)

    s2 = int(np.argmin(all_energies(Q2, c2)))       # 바뀐 문제의 1등
    raw = bits_of(s2, len(Q2))
    decode = info.get("decode") if isinstance(info, dict) else None
    z = decode(raw) if decode else raw               # 원래 언어로 되돌리기
    gap = float(energy(Q, const, z) - e_star)        # 원래 잣대로 채점
    sc = score_bits(scn, z, n)
    truth = truth_of(scn)
    return dict(name=name, qubits=len(Q2), edges=edges1,
                edge_saving=(edges0 - edges1) / edges0 if edges0 else 0.0,
                neg_before=w_neg0, neg_after=w_neg1,
                gap=gap, value=sc["value"], feasible=sc["feasible"],
                truth=truth["value"])


# =============================================================
# PART 2. 한 장 요약
# =============================================================
def summary_table(scns, penalty=2.0):
    print("\n" + "=" * 78)
    print("요약 1. QUBO 변환들의 대가 (같은 잣대로 채점)")
    print("=" * 78)
    print(f"  {'문제':<10}{'변환':<9}{'큐빗':>5}{'결합':>6}{'결합절감':>9}"
          f"{'음수무게':>9}{'에너지격차':>11}{'금액':>7}{'가용':>6}")
    for scn in scns:
        base = evaluate_transform(scn, "원본",
                                  lambda Q, c, cfg: (Q, c, {}), penalty)
        rows = [base] + [evaluate_transform(scn, nm, fn, penalty)
                         for nm, fn in TRANSFORMS.items()]
        for r in rows:
            print(f"  {scn['name'][:9]:<10}{r['name']:<9}{r['qubits']:>5}"
                  f"{r['edges']:>6}{r['edge_saving']*100:>8.0f}%"
                  f"{r['neg_after']*100:>8.0f}%{r['gap']:>11.2f}"
                  f"{r['value']:>6}억{('O' if r['feasible'] else '★위반'):>6}")
    print("  읽는 법: 절감(왼쪽 이득) 대비 격차·금액(오른쪽 대가)을 본다.")
    print("           격차 0 + 금액 유지 = 공짜 이득. 그런 건 거의 없다.")


# =============================================================
# PART 3. 실행
# =============================================================
if __name__ == "__main__":
    QUICK = os.environ.get("QSETTLE_QUICK") == "1"
    SKIP_QAOA = os.environ.get("QSETTLE_SKIP_QAOA") == "1"
    scns = ([SCENARIO_MICRO] if QUICK else
            [SCENARIO_MICRO, SCENARIO_TIGHT, make_instance(3, 6, seed=1)])

    print("=" * 78)
    print("Q-Settle 방법론 전체 비교")
    print("=" * 78)

    print("\n[1/4] Pasqal - 이름표 뒤집기")
    for scn in scns:
        PAS.experiment_flip(scn)

    print("\n[2/4] Pasqal - 결합 뭉개기")
    for scn in scns:
        PAS.experiment_coarsen(scn)

    print("\n[3/4] IonQ - 동네 구조 측정")
    for scn in scns:
        ION.experiment_communities(scn)

    if SKIP_QAOA:
        print("\n[4/4] IonQ - QAOA 변형: 건너뜀 (QSETTLE_SKIP_QAOA=1)")
    else:
        print("\n[4/4] IonQ - QAOA 변형 비교")
        try:
            if QUICK:
                ION.experiment_qaoa_variants(SCENARIO_MICRO, seeds=(0, 1),
                                             p=2, shots=400, budget=25)
            else:
                ION.experiment_qaoa_variants(SCENARIO_MICRO,
                                             seeds=tuple(range(5)),
                                             p=2, shots=1000, budget=60)
        except ImportError:
            print("  braket 미설치로 건너뜀.")

    summary_table(scns)

    print("\n끝. 각 실험의 '읽는 법' 줄이 기획서 문장의 씨앗이다.")