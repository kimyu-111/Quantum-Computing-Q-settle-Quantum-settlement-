# -*- coding: utf-8 -*-
"""
qs_fix — qs_core.slack_layout 구멍 메우기

증상
  잔고가 0 이고 받는 결제가 없는 은행은 슬랙이 안 붙고,
  build_qubo / exact_reference 가 그 은행을 "항상 만족"으로 넘긴다.
  -> 그 은행은 무한정 송금해도 벌점을 안 받는다.
  -> 최적해라고 나온 답이 실제로는 규칙 위반인 경우가 생긴다.

원인 (qs_core.py slack_layout)
  slack_weights() 가 두 경우에 빈 목록을 반환하는데 코드가 둘을 구분 안 한다.
    (1) hi <= rhs        : 최대로 보내도 잔고 안 넘음 -> 진짜로 제약 불필요 (건너뛰기 맞음)
    (2) U = rhs - lo = 0 : 잔고 0 + 수취 0 -> 제약이 꼭 필요한데 건너뛰어 버림 (버그)

고침
  건너뛰는 조건을 'not sw' 에서 'hi <= rhs' 로 바꾼다.
  (2) 는 슬랙 없이 spec 을 등록해 벌점 penalty*(순유출 - 잔고)^2 이 걸리게 한다.

쓰는 법
  실행 스크립트 맨 위에서 한 번만:
      import qs_fix; qs_fix.apply()
  qs_core 를 직접 고쳤다면 이 파일은 필요 없다 (두 번 적용해도 무해).
"""
import qs_core as C

_original = C.slack_layout
_applied = False


def slack_layout_fixed(inst):
    npay = len(inst.payments)
    n = npay
    specs = []
    for bank in inst.banks:
        c = C.bank_coeffs(inst, bank)
        rhs = inst.balances[bank]
        hi = sum(max(0.0, float(x)) for x in c)
        if hi <= rhs:
            continue                       # 진짜로 항상 만족
        sw = C.slack_weights(c, rhs)       # 빈 목록이어도 벌점은 건다
        idxs = list(range(n, n + len(sw)))
        n += len(sw)
        specs.append((bank, c, sw, idxs, sum(sw)))
    return specs, npay, n


def apply(verbose=True):
    global _applied
    if not _applied:
        C.slack_layout = slack_layout_fixed
        _applied = True
        if verbose:
            print("  [qs_fix] slack_layout 구멍 메움 (잔고 0 은행 제약 복구)")
    return True


def selftest():
    """고치기 전에는 통과, 고친 뒤에는 걸러져야 하는 사례."""
    inst = C.Instance(
        ["A", "B"],
        [("A", "B", 3, 1.0)],
        {"A": 0, "B": 0},
        set(),
    )
    C.slack_layout = _original
    before = C.exact_reference(inst, (1.0, 0.0, 0.0))
    C.slack_layout = slack_layout_fixed
    after = C.exact_reference(inst, (1.0, 0.0, 0.0))
    print("  자가검사: 잔고 0 인 A 가 3을 보내는 1건짜리 문제")
    print(f"    고치기 전: 최적 성사 {sum(before['best_x'])}건 "
          f"(실행가능 {before['n_feasible']}개)  <- 위반인데 통과시킴")
    print(f"    고친 후  : 최적 성사 {sum(after['best_x'])}건 "
          f"(실행가능 {after['n_feasible']}개)  <- 정상")
    return sum(before['best_x']) == 1 and sum(after['best_x']) == 0


if __name__ == "__main__":
    ok = selftest()
    print("  =>", "고침 확인" if ok else "★예상과 다름 — 클로드에 알릴 것")