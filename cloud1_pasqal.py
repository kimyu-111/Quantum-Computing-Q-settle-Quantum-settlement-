"""
cloud1_pasqal.py — Pasqal 클라우드 (에뮬레이터 리허설 -> 실기)

★ 안전 설계 — 500샷은 되돌릴 수 없다
   · 기본 동작은 '연결 확인'뿐이다. 아무것도 제출하지 않는다.
   · 에뮬레이터(--target emu)는 크레딧이 무제한이므로 자유롭게 쓴다.
   · 실기(--target qpu)는 --live 와 --confirm-shots 를 둘 다 줘야 제출된다.
     --confirm-shots 값이 계산된 소모량과 다르면 즉시 중단한다.
   · 매 단계마다 남은 샷을 화면에 출력한다.

표 4-4 Fresnel 500샷 배분 (기획서 원문)
   A  게이지 변환 전 제출        거부 예상        0샷   음수 결합으로 제출 불가
   B  동일 문제, 변환 후 제출    실행 예상      150샷   같은 문제가 실행 가능해짐
   C  집중도 3.5 이상 조각       거부/배치실패    0샷   기하 항이 실기에서 발동
   D  집중도 1.2 이하 조각       실행 예상      150샷   실행 가능 경계의 반대편
   E  최적 크기에서 분포 확보    실행 예상      200샷   수선 전후 금액비 실기 확인
                                                합계 500샷

   A·C 는 '거부되는 것이 결과'라 샷을 안 먹는다. 이게 절반을 공짜로 얻는 설계다.
   A 나 C 가 거부되지 않고 실행되면 M(pi) 모형이 실기보다 보수적이라는 뜻이므로
   모형을 수정하고 보고한다 (기획서 4-4 에 이미 약속된 대응).

사용법
   1) 연결 확인만 (아무것도 제출 안 함)
      python cloud1_pasqal.py

   2) 에뮬레이터 리허설 — 오늘 밤에 걸어둘 것 (대기열이 길다)
      python cloud1_pasqal.py --target emu --stages A B C D

   3) 실기 B단계 (150샷 소모)
      python cloud1_pasqal.py --target qpu --stages B --live --confirm-shots 150

환경변수로 자격증명을 주는 것을 권장한다 (코드에 비밀번호를 적지 말 것):
   export PASQAL_USER="..."   PASQAL_PASS="..."   PASQAL_PROJECT="22f65172"
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import qs_core as C
import qs_bridge as B
import qs_embed as E
import qs_toy as T
import qs_layout as L

_PAIR_CACHE = {}   # E1/E2 가 같은 문제를 쓰도록 보관

from pulser import Register, Sequence, Pulse, QPUBackend
from pulser.waveforms import InterpolatedWaveform
from pulser_pasqal import PasqalCloud, EmuMPSBackend, EmuFreeBackend

# ── 표 4-4 배분 ─────────────────────────────────────────────────────────────
# 표 4-4 를 격자 제약 발견(2026-08-14) 이후로 갱신했다.
# 원래 B(150샷) 를 B1/B2 로 쪼개 '격자 친화도'를 실기에서 비교한다.
# 총합 500샷은 그대로 유지한다.
STAGES = {
    "A":  dict(shots=0,   expect="REJECT", desc="게이지 변환 전 제출",
               axis="제약1 음수 결합"),
    "B1": dict(shots=75,  expect="ACCEPT", desc="격자 친화 문제 (친화도 최상)",
               axis="제약5 격자 · 친화 쪽"),
    "B2": dict(shots=150,  expect="ACCEPT", desc="격자 비친화 문제 (왜곡 감수)",  # 8/16 재현 실행분(원 제출 75)
               axis="제약5 격자 · 비친화 쪽"),
    "SHOCK": dict(shots=150, expect="ACCEPT", desc="교착 인스턴스 18큐빗 (은행 원장 기반)",
               axis="심사평1 - 문제 정의 교정"),
    "C":  dict(shots=0,   expect="REJECT", desc="집중도 3.5 이상 조각",
               axis="제약2 기하"),
    # ── 2026-08-22 추가: 격자 친화도 통제쌍 (장애 원장 09:00-12:00 창) ──────
    #   두 인스턴스는 큐빗 9 · 결제 5 · 최적 -2.5 · 축퇴 1 · 무작위 1/512 ·
    #   다음 준위 간격 1.5 · 음수결합 0.25 · flip 5 가 전부 같고,
    #   격자 친화도만 0.407 vs 0.852 (2.09배) 다르다.
    #   Final 3 에서 IonQ 는 무차이였다 -> 파스칼에서 차이가 나면
    #   "친화도는 하드웨어 특성" 이 완결된다.
    "FRIENDLY":   dict(shots=100, expect="ACCEPT", desc="격자 친화 (원장 기반 통제쌍 A)",
                       axis="심사평1 - 원장 기반 · 친화도 상", src="shock_friendly.json"),
    "UNFRIENDLY": dict(shots=100, expect="ACCEPT", desc="격자 비친화 (원장 기반 통제쌍 B)",
                       axis="심사평1 - 원장 기반 · 친화도 하", src="shock_unfriendly.json"),
    "D":  dict(shots=150, expect="ACCEPT", desc="집중도 1.2 이하 조각",
               axis="제약2 반대편"),
    "E":  dict(shots=200, expect="ACCEPT", desc="최적 크기에서 분포 확보",
               axis="분포 확보"),
}
# 호환: 예전 'B' 를 주면 B1+B2 로 바꿔 읽는다
STAGE_ALIAS = {"B": ["B1", "B2"]}
TOTAL_BUDGET = 500
WEIGHTS = (1.0, 0.3, 0.0)      # 상계불균형 항이 0이면 A단계가 발동하지 않는다
OUT = "cloud1_pasqal_result.json"


# ============================================================================
# 연결
# ============================================================================
def connect(args):
    user = args.user or os.environ.get("PASQAL_USER", "")
    pw = args.password or os.environ.get("PASQAL_PASS", "")
    proj = args.project or os.environ.get("PASQAL_PROJECT", "")
    if not (user and pw and proj):
        sys.exit("자격증명이 없다. --user/--password/--project 또는 "
                 "PASQAL_USER/PASQAL_PASS/PASQAL_PROJECT 환경변수를 설정할 것")

    # ★ project_id 는 UUID 여야 한다 (2026-08-14 실측)
    #   콘솔에는 앞 8자리만 잘려서 보인다. 예: "Project id: 22f65172"
    #   장비 목록 조회는 검증을 안 해서 통과하지만, 작업 제출에서
    #   422 'value is not a valid uuid' 로 막힌다.
    #   콘솔의 복사 아이콘을 눌러 36자 전체를 가져올 것.
    import re as _re
    if not _re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                         r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", proj.strip()):
        sys.exit(f"project_id 형식이 잘못됐다: '{proj}'\n"
                 "  · UUID 36자여야 한다 (형태: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)\n"
                 "  · 콘솔의 'Project id' 옆 <복사 아이콘>을 눌러 전체 값을 가져올 것\n"
                 "  · 화면에 보이는 8자리는 잘린 표시다")
    # ★ 안내문에 등장한 예시 UUID 를 그대로 쓰면 여기서 막는다 (2026-08-14 실측:
    #   예시가 형식 검사를 통과해 서버까지 갔다가 404 로 돌아왔다)
    if proj.strip().lower() == "22f65172-3a1b-4c2d-9e8f-0123456789ab":
        sys.exit("이 값은 안내문에 쓰인 '예시' UUID 다. 실제 프로젝트가 아니다.\n"
                 "  콘솔의 복사 아이콘 또는 브라우저 주소창에서 진짜 값을 가져올 것")
    print(f"접속 중... (project {proj})")
    try:
        conn = PasqalCloud(username=user, password=pw, project_id=proj)
        devices = conn.fetch_available_devices()
    except Exception as e:
        sys.exit(f"접속 실패: {type(e).__name__}: {e}\n"
                 "  · 아이디/비밀번호/project_id 를 다시 확인할 것\n"
                 "  · project_id 는 콘솔 상단 'Project id' 옆의 값이다 (예: 22f65172)")
    print(f"사용 가능한 장비 {len(devices)}개:")
    for name, dev in devices.items():
        print(f"  {name:<16} 최대원자 {getattr(dev,'max_atom_num','?'):>4} "
              f"/ 최소간격 {getattr(dev,'min_atom_distance','?')}um "
              f"/ 최대반경 {getattr(dev,'max_radial_distance','?')}um")
    return conn, devices


def pick_device(devices, want):
    """이름에 want 가 들어간 장비를 찾는다. 대소문자 무시."""
    for name, dev in devices.items():
        if want.lower() in name.lower():
            return name, dev
    return None, None


# ============================================================================
# 문제 만들기 — 단계별
# ============================================================================
_FRIEND_CACHE = {}


def scan_friendliness(device, max_qubits, seeds=24):
    """
    격자 친화도로 인스턴스를 훑어 순위를 낸다.

    ★ 친화도란 (2026-08-14 실측에서 나온 개념)
      삼각격자(간격 5.0um)가 만들 수 있는 결합비는 1.0 / 0.037 / 0.016 ...
      뿐이다. 거리가 격자로 이산이고 결합은 거리의 6제곱에 반비례하기 때문이다.
      그 사이 값(0.5, 0.3 등)은 어떤 배치로도 만들 수 없다.
      따라서 '목표 결합 분포가 이 이산 집합에 얼마나 가까운가'가 곧 친화도이며,
      배치를 찾기 전에 문제만 보고 판정할 수 있다 (탐침의 성격).
    """
    key = (str(device), max_qubits, seeds)
    if key in _FRIEND_CACHE:
        return _FRIEND_CACHE[key]
    # 친화도는 '격자가 만들 수 있는 결합비 집합'으로 정해지므로
    # 실제 제출에 쓸 레이아웃과 같은 간격의 것을 써야 한다.
    picked, err = L.get_layout(device, n_atoms=max_qubits)
    if picked is None:
        return []
    layout = picked[1]

    rows = []
    for nb in (3, 4, 5, 6):
        for cf in (0.25, 0.5, 0.75, 1.0):
            for sd in range(seeds):
                Q, c0, i0, _ = B.make_instance(n_banks=nb, seed=sd,
                                               core_frac=cf, weights=WEIGHTS)
                if not (5 <= i0["n_qubits"] <= max_qubits):
                    continue
                Q2, f, r, c2, m = B.gauge_transform(Q, c0)
                if not m["all_removed"]:
                    continue                      # 제약1 에 먼저 걸리면 대상 아님
                sc, det = L.friendliness_score(Q2, layout)
                if not np.isfinite(sc):
                    continue
                rows.append(dict(score=sc, Q=Q2, const=c2, info=i0, detail=det))
    rows.sort(key=lambda r: r["score"])
    _FRIEND_CACHE[key] = rows
    return rows


def build_stage_problem(stage, device, max_qubits):
    """
    각 단계가 요구하는 QUBO 를 만든다.
    반환: (Q, const, info, note) — Q 는 step 규약
    """
    if stage in ("B1", "B2"):
        rows = scan_friendliness(device, max_qubits)
        if not rows:
            return None, None, None, "친화도 스캔 결과 없음"
        pick = rows[0] if stage == "B1" else rows[-1]
        d = pick["detail"]
        note = (f"친화도 {pick['score']:.3f} "
                f"(결합 {d['n_couplings']}개 중 격자 실현값 10% 이내 "
                f"{d['frac_within_10pct']*100:.0f}%) "
                f"— {'가장 친화적' if stage=='B1' else '가장 비친화적'}")
        return pick["Q"], pick["const"], pick["info"], note

    if stage in ("A", "B"):
        # 같은 문제를 변환 전(A) / 후(B) 로 낸다
        for nb in (3, 4, 5, 6):
            for cf in (0.25, 0.5, 0.75, 1.0):
                for sd in range(10):
                    Q, const, info, inst = B.make_instance(
                        n_banks=nb, seed=sd, core_frac=cf, weights=WEIGHTS)
                    if not (5 <= info["n_qubits"] <= max_qubits):
                        continue
                    _, gA = E.place(Q, min_dist=device.min_atom_distance)
                    if gA.get("impossible_pairs", 0) == 0:
                        continue                    # 변환 전에 이미 통과 = A 시연 불가
                    Q2, flips, resid, const2, meta = B.gauge_transform(Q, const)
                    X2, g2 = E.place(Q2, min_dist=device.min_atom_distance)
                    if X2 is None or g2["coupling_density"] < 0.05:
                        continue                    # 변환 후에도 막히면 B 시연 불가
                    if g2["max_radius"] > device.max_radial_distance:
                        continue
                    if stage == "A":
                        return Q, const, info, "게이지 변환 전"
                    return Q2, const2, info, f"게이지 변환 후 (뒤집은 변수 {int(flips.sum())}개)"
        return None, None, None, "조건에 맞는 인스턴스를 못 찾음"

    if stage in ("C", "D"):
        cf = 1.0 if stage == "C" else 0.25          # 고집중 / 저집중
        for nb in (4, 5, 6):
            for sd in range(12):
                q, c0, i0, _ = B.make_instance(n_banks=nb, seed=sd,
                                               core_frac=cf, weights=WEIGHTS)
                if not (5 <= i0["n_qubits"] <= max_qubits):
                    continue
                q2, f2, r2, c2, m2 = B.gauge_transform(q, c0)
                if stage == "D" and not m2["all_removed"]:
                    continue                        # D 는 기하 항만 보려는 것
                return q2, c2, i0, f"집중도 {i0['concentration']:.2f}"
        return None, None, None, "조건에 맞는 인스턴스를 못 찾음"

    if stage == "L":
        # 제약 1·2 는 통과하는데 격자에서만 막히는 사례를 찾는다.
        # 채움 한도(max_layout_filling)를 넘거나 구멍 수를 넘는 경우가 대표적이다.
        for nb in (5, 6, 7):
            for cf in (0.75, 1.0):
                for sd in range(14):
                    q, c0, i0, _ = B.make_instance(n_banks=nb, seed=sd,
                                                   core_frac=cf, weights=WEIGHTS)
                    if i0["n_qubits"] < 10:
                        continue
                    q2, f2, r2, c2, m2 = B.gauge_transform(q, c0)
                    if not m2["all_removed"]:
                        continue
                    X, g = E.place(q2, min_dist=device.min_atom_distance)
                    if X is None or g["max_radius"] > device.max_radial_distance:
                        continue
                    picked, err = L.get_layout(device, i0["n_qubits"])
                    if picked is None:
                        continue
                    lay = picked[1]
                    fill = i0["n_qubits"] / lay.number_of_traps
                    if fill > getattr(device, "max_layout_filling", 1.0):
                        return q2, c2, i0, f"채움 {fill:.2f} > 한도"
        return None, None, None, "격자에서만 막히는 사례를 못 찾음 (이 크기에서는 미발동)"

    if stage in ("E1", "E2"):
        if "E" in _PAIR_CACHE:
            return _PAIR_CACHE["E"]
        r = build_stage_problem("E", device, max_qubits)
        _PAIR_CACHE["E"] = r
        return r

    if stage == "E":
        # 실행 가능하면서 가장 큰 것 — 분포를 제대로 보려면 크기가 필요하다
        best = None
        for nb in (4, 5, 6):
            for cf in (0.25, 0.5, 0.75):
                for sd in range(12):
                    q, c0, i0, _ = B.make_instance(n_banks=nb, seed=sd,
                                                   core_frac=cf, weights=WEIGHTS)
                    if not (5 <= i0["n_qubits"] <= max_qubits):
                        continue
                    q2, f2, r2, c2, m2 = B.gauge_transform(q, c0)
                    if not m2["all_removed"]:
                        continue
                    X, g = E.place(q2, min_dist=device.min_atom_distance)
                    if X is None or g["coupling_density"] < 0.05:
                        continue
                    if g["max_radius"] > device.max_radial_distance:
                        continue
                    if best is None or i0["n_qubits"] > best[2]["n_qubits"]:
                        best = (q2, c2, i0, "최적 크기")
        if best:
            return best
        return None, None, None, "조건에 맞는 인스턴스를 못 찾음"

    if stage == "SHOCK":
        # 교착(장애) 인스턴스 - shock_instance.json 에서 만든 QUBO 를 그대로 싣는다.
        # 정본: build_shock_qubo.py 산출 shock_qubo.npz (게이지 변환 전 원본)
        # 검증치: 18큐빗 / 최적 -11.0 / 축퇴 2 / 간격 1.5 / 음수 결합 43.6%
        import os as _os
        _p = "shock_qubo.npz"
        if not _os.path.exists(_p):
            return None, None, None, "shock_qubo.npz 없음 - build_shock_qubo.py 먼저 실행"
        _z = np.load(_p)
        _Q0 = np.asarray(_z["Q"], dtype=float)
        _c0 = float(np.asarray(_z["const"]).ravel()[0])
        _Q0 = B.to_step_convention(_Q0)   
        _Q2, _fl, _rs, _c2, _m2 = B.gauge_transform(_Q0, _c0)
        if not _m2.get("all_removed", False):
            return None, None, None, "제약1 - 게이지 변환 후에도 음수 결합 잔존"
        _info = dict(n_qubits=int(_Q0.shape[0]), n_payments=8, n_banks=6,
                     seed="shock18", concentration=float("nan"),
                     source="shock_qubo.npz")
        return _Q2, _c2, _info, ("교착 인스턴스 18큐빗 (뒤집은 변수 %d개)" % int(np.sum(_fl)))

    if stage in ("FRIENDLY", "UNFRIENDLY"):
        # 장애 원장(09:00-12:00 창)에서 뽑은 실제 인스턴스를 그대로 싣는다.
        # 합성(make_instance)이 아니라는 점이 심사평 1번 대응의 핵심이다.
        #
        # ★ slack_layout 전역 패치를 하지 않는다.
        #   이 두 인스턴스는 원본 slack_layout 으로도 정답지(-2.5)와 큐빗(9)이
        #   정확히 재현된다(2026-08-22 확인). 전역 패치를 걸면 같은 실행 안의
        #   A/B1/B2/C/D/E 가 다른 QUBO 를 받아 8/15 측정과 비교가 깨진다.
        fn = STAGES[stage]["src"]
        if not os.path.exists(fn):
            return None, None, None, f"{fn} 없음 - shock_pair.py 를 먼저 실행할 것"
        raw = json.load(open(fn, encoding="utf-8"))
        pinst = C.Instance(list(raw["banks"]), [tuple(p) for p in raw["payments"]],
                           dict(raw["balances"]), set(raw["banks"]), dict(raw["meta"]))
        pW = tuple(raw["weights"])
        pQ, pc, pnpay, pn, _ = C.build_qubo(pinst, pW)

        # ★ 게이트 1 — 정답지 대조. ionq_launch.py 84줄과 같은 규약.
        #   불일치는 SKIP 이 아니라 즉시 중단이다. 샷을 태우기 전에 잡는다.
        pN = 1 << pn
        pX = ((np.arange(pN)[:, None] >> np.arange(pn)) & 1).astype(float)
        pE = np.einsum("si,si->s", pX @ pQ, pX) + pc
        e_calc = float(pE.min())
        e_aud = raw.get("audit", {}).get("e_best")
        if e_aud is None:
            sys.exit(f"  ★[{stage}] {fn} 에 audit.e_best 가 없다 — 중단")
        if abs(e_calc - float(e_aud)) > 1e-6:
            sys.exit(f"  ★[{stage}] 정답지 불일치: 계산 {e_calc:.6f} vs "
                     f"audit {e_aud} — 중단")
        if int(raw.get("n_qubits", pn)) != pn:
            sys.exit(f"  ★[{stage}] 큐빗 수 불일치: 계산 {pn} vs "
                     f"json {raw.get('n_qubits')} — 중단")
        deg = int((pE < e_calc + 1e-9).sum())

        # 규약 변환 -> 게이지 (json note 의 지시 순서. 함정 1)
        pQs = B.to_step_convention(pQ)
        pQ2, pfl, prs, pc2, pm2 = B.gauge_transform(pQs, pc)
        if not pm2.get("all_removed", False):
            return None, None, None, "제약1 - 게이지 변환 후에도 음수 결합 잔존"

        fscore = raw.get("friendliness", {}).get("score")
        info = dict(n_qubits=pn, n_payments=pnpay, n_banks=len(raw["banks"]),
                    seed=stage.lower(), concentration=None,  # 표준 JSON 유지 (NaN 회피)
                    source=fn, weights=list(pW), e_best=e_calc,
                    degeneracy=deg, p_random=deg / pN,
                    friendliness=fscore, window=raw.get("window"),
                    stress_level=raw.get("stress_level"),
                    gauge_flip=[int(v) for v in np.asarray(pfl).ravel()],
                    best_x_original=raw.get("audit", {}).get("best_x"))
        note = ("%s / 친화도 %.4f / 정답지 %.1f 일치(축퇴 %d) / 뒤집은 변수 %d개"
                % (fn, fscore if fscore is not None else float("nan"),
                   e_calc, deg, int(np.sum(pfl))))
        return pQ2, pc2, info, note

    return None, None, None, f"알 수 없는 단계 {stage}"


def build_sequence(Q, device, place="good", sweeps=8):
    """
    QUBO -> 원자 배치 -> 격자 스냅 -> 펄스 시퀀스.

    ★ 격자 스냅 단계는 2026-08-14 리허설에서 추가됐다.
      Fresnel 은 requires_layout=True 라 임의 좌표를 받지 않는다.
      보정된 삼각격자의 구멍 중 일부를 고르는 것만 가능하다.
    """
    X, g = E.place(Q, min_dist=device.min_atom_distance)
    if X is None:
        return None, g, f"제약1 — 음수 결합 {g['impossible_pairs']}쌍은 실현 거리 없음"

    if getattr(device, "requires_layout", False):
        picked, err = L.get_layout(device, n_atoms=Q.shape[0])
        if picked is None:
            return None, g, f"제약5(격자) — {err}"
        lay_name, layout = picked

        # (가) 단순 스냅 — 비교용. 자유 배치를 만든 뒤 가까운 구멍에 붙인다
        ids0, sn0, _ = L.snap_to_layout(X, layout, device)
        snap_d = L.coupling_distortion(Q, sn0) if ids0 is not None else {}

        # (나) 격자 직접 탐색 — 실제로 제출할 배치.
        #     처음부터 격자 위에서만 움직여 목표 결합비에 가장 가까운 배치를 찾는다.
        #     실측: 잡결합이 1.000 -> 0.016 으로 60배 줄었다.
        ids, coords, linfo = L.lattice_optimize(
            Q, layout, device, iters=3000, restarts=3, init_coords=X)
        if ids is None:
            return None, g, f"제약5(격자) — {linfo.get('error', linfo)}"
        try:
            reg = layout.define_register(*ids)
            device.validate_register(reg)
        except Exception as e:
            return None, g, f"제약5(격자) — 검증 실패: {type(e).__name__}: {e}"

        g["layout"] = {**linfo, "layout": str(lay_name),
                       "n_traps": int(layout.number_of_traps),
                       "filling": round(Q.shape[0] / layout.number_of_traps, 4)}
        g["coupling_distortion"] = L.coupling_distortion(Q, coords)
        g["coupling_distortion_snap"] = snap_d
    else:
        reg = Register.from_coordinates(X, prefix="q")
        try:
            device.validate_register(reg)
        except Exception as e:
            return None, g, f"제약2 — 배치 검증 실패: {type(e).__name__}: {e}"

    seq = Sequence(reg, device)
    ch = "rydberg_global"
    if ch not in device.channels:
        ch = list(device.channels)[0]
    seq.declare_channel("ryd", ch)
    dur = 2000
    try:
        seq.add(Pulse(InterpolatedWaveform(dur, [0, 10, 0]),
                      InterpolatedWaveform(dur, [-15, 0, 15]), 0), "ryd")
    except Exception as e:
        return None, g, f"펄스 생성 실패: {type(e).__name__}: {e}"
    return seq, g, None


# ============================================================================
# 제출
# ============================================================================
def submit(seq, conn, target, shots, device_name, emu_class, wait):
    """
    target: 'emu' | 'qpu'. 반환: (성공여부, 결과 또는 오류)

    ★ 두 백엔드의 샷 지정 방식이 다르다 (2026-08-14 경고로 확인)
      QPU  : job_params 의 'runs' 가 곧 샷 수다.
      에뮬 : "The 'runs' parameter is ignored on jobs executed on
             'EmuMPSBackend'" — 무시된다. 원하는 표본 수는
             BitStrings 관측량의 num_shots 으로 config 에 넣어야 한다.
      이걸 모르면 에뮬 결과의 표본 수가 의도와 달라진다.
    """
    n = max(int(shots), 1)
    try:
        if target == "qpu":
            bknd = QPUBackend(seq, connection=conn)
            res = bknd.run(job_params=[{"runs": n}], wait=wait)
        else:
            # mimic_qpu=True 로 QPU 와 동일한 제약 검사를 강제한다.
            # 이게 리허설의 핵심이다 — 실기에서 거부될 것을 여기서 미리 만난다.
            cfg = None
            try:
                from pulser.backend import EmulationConfig, BitStrings
                cfg = EmulationConfig(
                    observables=[BitStrings(num_shots=n, evaluation_times=[1.0])])
            except Exception:
                pass
            bknd = (emu_class(seq, connection=conn, mimic_qpu=True, config=cfg)
                    if cfg is not None
                    else emu_class(seq, connection=conn, mimic_qpu=True))
            res = bknd.run(wait=wait)
        return True, res
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def offline_check(args):
    """
    접속 없이 단계 로직만 점검한다.
    실제 Fresnel 사양이 아니라 Pulser 내장 예시(AnalogDevice)를 쓰므로
    여기서 나온 반경·원자 수는 발표 자료에 쓰면 안 된다.
    확인하려는 것은 '각 단계의 문제가 만들어지고 판정이 나오는가' 하나다.
    """
    from pulser.devices import AnalogDevice
    device = AnalogDevice
    print("\n[오프라인 점검] 장비: AnalogDevice (예시 — Fresnel 아님)")
    print("  ※ 실측된 FRESNEL_CAN1 사양은 최대반경 46um 이다 (AnalogDevice 는 38um).")
    print("    즉 여기서 '반경 초과로 거부'가 나온 문제도 실기에서는 통과할 수 있다.")
    print("    최종 판정은 --target emu 리허설로 확인할 것.")
    print(f"  최소간격 {device.min_atom_distance}um / "
          f"최대반경 {device.max_radial_distance}um / 최대원자 {device.max_atom_num}")
    rows = []
    for stage in args.stages:
        st = STAGES[stage]
        Q, const, info, note = build_stage_problem(stage, device, args.max_qubits)
        if Q is None:
            print(f"\n  [{stage}] 문제 생성 실패 — {note}")
            rows.append((stage, "SKIP", note))
            continue
        seq, geo, why = build_sequence(Q, device, place=st.get("place", "good"))
        if seq is None:
            got = "REJECT"
            detail = why
        else:
            got = "ACCEPT"
            cd = geo.get("coupling_distortion", {})
            sd = geo.get("coupling_distortion_snap", {})
            detail = (f"반경 {geo['max_radius']:.1f}um / 밀도 "
                      f"{geo['coupling_density']:.2f}")
            if cd:
                detail += (f"\n           격자 대가: 결합오차 "
                           f"{cd.get('rel_error_median')} / 잡결합 "
                           f"{cd.get('spurious_max_ratio')}"
                           f"   (단순스냅 대비: {sd.get('rel_error_median')} / "
                           f"{sd.get('spurious_max_ratio')})")
        mark = "일치" if got == st["expect"] else "불일치"
        print(f"\n  [{stage}] {st['desc']}")
        print(f"      문제: {note} / 큐빗 {info['n_qubits']} / 결제 {info['n_payments']}")
        print(f"      판정: {got} (예상 {st['expect']}) [{mark}] — {detail}")
        rows.append((stage, got, detail))

    print(f"\n{'='*76}")
    print("오프라인 점검 요약 — 실기 전에 여기서 예상과 맞는지 확인한다")
    for stg, got, _ in rows:
        print(f"  {stg}단계: {got:<8} (예상 {STAGES[stg]['expect']})")
    print("불일치가 나오면 실기에서도 그럴 가능성이 크다. 기획서 4-4 는")
    print("그 경우 'M(pi) 모형이 보수적이었다'로 보고하도록 이미 약속해 뒀다.")
    print("=" * 76)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user"); ap.add_argument("--password"); ap.add_argument("--project")
    ap.add_argument("--target", choices=["none", "emu", "qpu"], default="none",
                    help="none=연결확인만 / emu=에뮬레이터 / qpu=실기")
    ap.add_argument("--stages", nargs="+", default=["A", "B1", "B2", "C", "D"],
                    choices=list(STAGES) + list(STAGE_ALIAS))
    ap.add_argument("--device", default="FRESNEL_CAN1",
                    help="시퀀스를 올릴 장비 사양 (fetch_available_devices 의 이름)")
    ap.add_argument("--emu-shots", type=int, default=None,
                    help="에뮬 전용 표본 수 오버라이드. BitStrings(num_shots)로 들어간다. "
                         "QPU 경로에는 어떤 영향도 없다")
    ap.add_argument("--emu", default="MPS", choices=["MPS", "FREE"],
                    help="에뮬레이터 백엔드 (MPS 80큐빗 / FREE 12큐빗)")
    ap.add_argument("--max-qubits", type=int, default=12)
    ap.add_argument("--live", action="store_true",
                    help="실기 제출을 실제로 수행 (없으면 제출 직전에 멈춘다)")
    ap.add_argument("--confirm-shots", type=int, default=None,
                    help="소모 예정 샷 수. 계산값과 다르면 중단한다")
    ap.add_argument("--remaining", type=int, default=None,
                    help="콘솔에서 확인한 실제 잔여 샷. 실기 실행에 필수. "
                         "TOTAL_BUDGET(500)은 고정값이라 현재 잔여를 모른다")
    ap.add_argument("--wait", action="store_true", help="결과를 기다린다")
    ap.add_argument("--offline", action="store_true",
                    help="접속 없이 단계별 문제 생성·배치만 로컬에서 점검한다")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    expanded = []
    for st in args.stages:
        expanded.extend(STAGE_ALIAS.get(st, [st]))
    args.stages = expanded

    print("=" * 76)
    print("Pasqal 클라우드 — 표 4-4 단계 실행 (격자 제약 반영판)")
    print("=" * 76)

    if args.offline:
        return offline_check(args)

    # ★ 함정 6 — 결과 파일 덮어쓰기 금지.
    #   8/15 의 500샷 배치 결과가 8/16 SHOCK 실행에 덮여 분실된 전례가 있다.
    if args.target != "none" and os.path.exists(args.out):
        sys.exit(f"\n[중단] 결과 파일 '{args.out}' 이 이미 있다.\n"
                 f"       --out 을 다른 이름으로 줄 것 "
                 f"(예: --out pasqal_20260822_{{단계}}.json)")

    conn, devices = connect(args)
    if args.target == "none":
        print("\n연결 확인만 수행했다. 아무것도 제출하지 않았다.")
        print("에뮬레이터 리허설: --target emu --stages A B C D")
        return

    # ★ 에뮬레이터는 fetch_available_devices() 에 안 나온다.
    #   Pulser 구조상 '장비'는 QPU 사양이고, 에뮬레이터는 그 사양을 흉내내는
    #   백엔드 클래스다. 그래서 두 경우 모두 device 는 QPU 를 쓰고,
    #   제출할 백엔드만 바꾼다. (실측으로 확인: 목록에 FRESNEL 계열 2개만 존재)
    dev_name, device = pick_device(devices, args.device)
    if device is None:
        sys.exit(f"장비 '{args.device}' 를 목록에서 못 찾았다. 위 목록의 이름을 쓸 것")
    print(f"\n대상 장비: {dev_name} "
          f"(최대원자 {device.max_atom_num} / 최소간격 {device.min_atom_distance}um "
          f"/ 최대반경 {device.max_radial_distance}um)")
    if args.target == "emu":
        print(f"제출 백엔드: {args.emu} 에뮬레이터 (mimic_qpu=True — QPU 와 같은 제약 검사)")
    else:
        print("제출 백엔드: QPU (실기)")

    # ── 샷 예산 계산 ──────────────────────────────────────────────────────
    planned = sum(STAGES[s]["shots"] for s in args.stages)
    print(f"\n[샷 예산] 전체 {TOTAL_BUDGET}샷 중 이번 실행 계획:")
    for s in args.stages:
        st = STAGES[s]
        print(f"  {s:<3}{st['shots']:>4}샷  ({st['expect']} 예상)  {st['desc']}"
              f"   [{st.get('axis', '-')}]")
    print(f"  ── 합계 {planned}샷 / 실행 후 잔여 {TOTAL_BUDGET - planned}샷")

    if args.target == "qpu":
        # ★ 게이트 3 — 0샷 단계는 QPU 로 보내지 않는다.
        #   submit() 이 n = max(int(shots), 1) 로 올리기 때문에(390줄)
        #   '거부가 결과'인 A·C 가 로컬 배치를 통과하면 실제로 제출된다.
        #   Pasqal 의 최소 샷 정책을 우리가 확인하지 못했으므로
        #   (runs=1 을 서버가 최소값으로 올릴 가능성) 아예 막는다.
        #   거부 확인은 --target emu (mimic_qpu=True) 또는 --offline 으로 한다.
        zero = [s for s in args.stages if STAGES[s]["shots"] == 0]
        if zero:
            sys.exit(f"\n[중단] 0샷 단계 {zero} 는 QPU 로 보낼 수 없다.\n"
                     f"       submit() 이 runs=max(shots,1)=1 로 올려 실제 제출된다.\n"
                     f"       거부 확인은 --target emu 또는 --offline 으로 할 것")
        # ★ 게이트 2 — 실제 잔여 샷 대조
        if args.remaining is None:
            sys.exit("\n[중단] 실기 실행에는 --remaining <콘솔에서 확인한 잔여샷> 이 필요하다.\n"
                     "       TOTAL_BUDGET 은 500 고정이라 현재 잔여를 모른다.")
        if planned > args.remaining:
            sys.exit(f"\n[중단] 계획 {planned}샷 > 잔여 {args.remaining}샷. 초과 실행 금지")
        print(f"\n[잔여 대조] 계획 {planned}샷 <= 잔여 {args.remaining}샷 — 통과 "
              f"(실행 후 {args.remaining - planned}샷 남음)")
        if not args.live:
            print("\n[중단] 실기 제출은 --live 가 있어야 수행된다.")
            print(f"       실행하려면: --target qpu --stages {' '.join(args.stages)} "
                  f"--live --confirm-shots {planned}")
            return
        if args.confirm_shots != planned:
            sys.exit(f"\n[중단] --confirm-shots {args.confirm_shots} 가 "
                     f"계산값 {planned} 와 다르다. 의도한 값이 맞는지 확인할 것")
        print("\n[경고] 실기에 제출한다. 소모된 샷은 되돌릴 수 없다.")
        for i in range(5, 0, -1):
            print(f"  {i}초 후 시작... (중단하려면 Ctrl+C)", end="\r")
            time.sleep(1)
        print(" " * 50)

    emu_class = EmuMPSBackend if args.emu == "MPS" else EmuFreeBackend
    # ★ 게이트 4 — weights 출처.  모듈 상수를 'weights' 로 기록하면
    #   FRIENDLY/UNFRIENDLY(=json 의 (1.0,0.0,0.5))와 어긋난 값이 결과에 남는다.
    #   단계별 실제 값은 각 rec["instance"]["weights"] 에 들어간다.
    report = {"target": args.target, "device": dev_name, "stages": [],
              "weights_module_default": list(WEIGHTS), "planned_shots": planned,
              "remaining_declared": args.remaining,
              "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    used = 0

    for stage in args.stages:
        st = STAGES[stage]
        print(f"\n{'─'*76}\n[{stage}단계] {st['desc']} — 예상 {st['expect']}, "
              f"배정 {st['shots']}샷")
        rec = {"stage": stage, "expect": st["expect"], "budget": st["shots"]}

        Q, const, info, note = build_stage_problem(stage, device, args.max_qubits)
        if Q is None:
            print(f"    건너뜀 — {note}")
            rec.update(status="SKIP", reason=note)
            report["stages"].append(rec)
            continue
        print(f"    문제: {note} / 은행 {info['n_banks']} / 결제 {info['n_payments']} "
              f"/ 큐빗 {info['n_qubits']}")
        rec["instance"] = info

        seq, geo, why = build_sequence(Q, device, place=st.get("place", "good"))
        if seq is None:
            print(f"    로컬 판정: 올릴 수 없음 — {why}")
            print(f"    -> 소모 샷 0. 예상({st['expect']})과 "
                  f"{'일치' if st['expect']=='REJECT' else '불일치 — 모형 수정 대상'}")
            rec.update(status="REJECT_LOCAL", reason=why, shots_used=0,
                       matches_expectation=(st["expect"] == "REJECT"))
            report["stages"].append(rec)
            continue

        print(f"    배치: 반경 {geo['max_radius']:.1f}um / 최소간격 "
              f"{geo['min_pair_distance']:.1f}um / 결합밀도 {geo['coupling_density']:.2f}")
        if "layout" in geo and isinstance(geo["layout"], dict):
            li = geo["layout"]
            bits = [f"{li.get('layout')}"]
            for k, lbl in (("filling", "채움"), ("displaced_atoms", "밀린 원자"),
                           ("mean_shift_um", "평균 이동"), ("moves_accepted", "이동"),
                           ("cost_initial", "초기비용"), ("cost_final", "최종비용")):
                if li.get(k) is not None:
                    bits.append(f"{lbl} {li.get(k)}")
            print("    격자: " + " / ".join(bits))
        if "coupling_distortion" in geo:
            cd = geo["coupling_distortion"]
            sd = geo.get("coupling_distortion_snap", {})
            print(f"    격자 대가(직접탐색): 결합 상대오차 중앙값 "
                  f"{cd.get('rel_error_median')} / 원치않은 결합 "
                  f"{cd.get('spurious_max_ratio')}")
            if sd:
                print(f"    비교(단순스냅)   : 결합 상대오차 중앙값 "
                      f"{sd.get('rel_error_median')} / 원치않은 결합 "
                      f"{sd.get('spurious_max_ratio')}")
        if st["shots"] == 0:
            # 거부를 기대한 단계인데 로컬에서 통과했다 -> 실기에 올려 확인해야 한다
            print("    로컬에서는 통과했다. 이 단계는 거부를 기대했으므로,")
            print("    실기에 올려 실제로 거부되는지 확인한다 (거부되면 샷 0).")

        eff_shots = st["shots"]
        if args.target == "emu" and args.emu_shots:
            eff_shots = int(args.emu_shots)
            print(f"    에뮬 표본 오버라이드: {st['shots']} -> {eff_shots} (QPU 무영향)")
        ok, res = submit(seq, conn, args.target, eff_shots, dev_name,
                         emu_class, args.wait)
        if not ok:
            print(f"    제출 거부됨: {res}")
            print(f"    -> 소모 샷 0. 예상({st['expect']})과 "
                  f"{'일치' if st['expect']=='REJECT' else '불일치 — 모형 수정 대상'}")
            rec.update(status="REJECT_REMOTE", reason=str(res), shots_used=0,
                       matches_expectation=(st["expect"] == "REJECT"))
        else:
            used += st["shots"]
            bid = getattr(res, "batch_id", None) or str(res)[:60]
            print(f"    제출 성공. batch={bid}")
            print(f"    -> 소모 샷 {st['shots']} / 누적 {used} / "
                  f"잔여 {TOTAL_BUDGET - used}")
            rec.update(status="SUBMITTED", batch=str(bid), shots_used=st["shots"],
                       emu_shots_effective=(eff_shots if args.target == "emu" else None),
                       matches_expectation=(st["expect"] == "ACCEPT"))
            if args.wait:
                try:
                    r = res.results
                    counts = dict(r[0].bitstring_counts) if r else {}
                    top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
                    print(f"    상위 5: {top}")
                    rec["counts"] = counts
                except Exception as e:
                    print(f"    결과 회수 실패(나중에 batch id 로 조회): {e}")
        report["stages"].append(rec)

    report["shots_used"] = used
    # ★ TOTAL_BUDGET 은 500 고정이라 '현재 잔여'가 아니다. 이름으로 구분한다.
    report["shots_remaining_by_total_budget"] = TOTAL_BUDGET - used
    if args.remaining is not None:
        report["shots_remaining_actual"] = args.remaining - used
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n{'='*76}")
    if args.remaining is not None:
        print(f"소모 샷 {used} / 실제 잔여 {args.remaining - used}")
    else:
        print(f"소모 샷 {used}  (실제 잔여는 --remaining 을 준 경우에만 표시)")
    for r in report["stages"]:
        m = r.get("matches_expectation")
        mark = "일치" if m else ("불일치" if m is False else "-")
        print(f"  {r['stage']}단계: {r.get('status'):<14} 예상 {r['expect']:<7} [{mark}]")
    print(f"저장: {args.out}")
    print("=" * 76)


if __name__ == "__main__":
    main()