--- cloud1_pasqal.py.orig	2026-08-22 06:11:47.502812683 +0000
+++ cloud1_pasqal.py	2026-08-22 06:13:00.891860866 +0000
@@ -68,6 +68,16 @@
                axis="심사평1 - 문제 정의 교정"),
     "C":  dict(shots=0,   expect="REJECT", desc="집중도 3.5 이상 조각",
                axis="제약2 기하"),
+    # ── 2026-08-22 추가: 격자 친화도 통제쌍 (장애 원장 09:00-12:00 창) ──────
+    #   두 인스턴스는 큐빗 9 · 결제 5 · 최적 -2.5 · 축퇴 1 · 무작위 1/512 ·
+    #   다음 준위 간격 1.5 · 음수결합 0.25 · flip 5 가 전부 같고,
+    #   격자 친화도만 0.407 vs 0.852 (2.09배) 다르다.
+    #   Final 3 에서 IonQ 는 무차이였다 -> 파스칼에서 차이가 나면
+    #   "친화도는 하드웨어 특성" 이 완결된다.
+    "FRIENDLY":   dict(shots=100, expect="ACCEPT", desc="격자 친화 (원장 기반 통제쌍 A)",
+                       axis="심사평1 - 원장 기반 · 친화도 상", src="shock_friendly.json"),
+    "UNFRIENDLY": dict(shots=100, expect="ACCEPT", desc="격자 비친화 (원장 기반 통제쌍 B)",
+                       axis="심사평1 - 원장 기반 · 친화도 하", src="shock_unfriendly.json"),
     "D":  dict(shots=150, expect="ACCEPT", desc="집중도 1.2 이하 조각",
                axis="제약2 반대편"),
     "E":  dict(shots=200, expect="ACCEPT", desc="최적 크기에서 분포 확보",
@@ -309,6 +319,59 @@
                      source="shock_qubo.npz")
         return _Q2, _c2, _info, ("교착 인스턴스 18큐빗 (뒤집은 변수 %d개)" % int(np.sum(_fl)))
 
+    if stage in ("FRIENDLY", "UNFRIENDLY"):
+        # 장애 원장(09:00-12:00 창)에서 뽑은 실제 인스턴스를 그대로 싣는다.
+        # 합성(make_instance)이 아니라는 점이 심사평 1번 대응의 핵심이다.
+        #
+        # ★ slack_layout 전역 패치를 하지 않는다.
+        #   이 두 인스턴스는 원본 slack_layout 으로도 정답지(-2.5)와 큐빗(9)이
+        #   정확히 재현된다(2026-08-22 확인). 전역 패치를 걸면 같은 실행 안의
+        #   A/B1/B2/C/D/E 가 다른 QUBO 를 받아 8/15 측정과 비교가 깨진다.
+        import os as _os
+        fn = STAGES[stage]["src"]
+        if not _os.path.exists(fn):
+            return None, None, None, f"{fn} 없음 - shock_pair.py 를 먼저 실행할 것"
+        raw = json.load(open(fn, encoding="utf-8"))
+        pinst = C.Instance(list(raw["banks"]), [tuple(p) for p in raw["payments"]],
+                           dict(raw["balances"]), set(raw["banks"]), dict(raw["meta"]))
+        pW = tuple(raw["weights"])
+        pQ, pc, pnpay, pn, _ = C.build_qubo(pinst, pW)
+
+        # ★ 게이트 1 — 정답지 대조. ionq_launch.py 84줄과 같은 규약.
+        #   불일치는 SKIP 이 아니라 즉시 중단이다. 샷을 태우기 전에 잡는다.
+        pN = 1 << pn
+        pX = ((np.arange(pN)[:, None] >> np.arange(pn)) & 1).astype(float)
+        pE = np.einsum("si,si->s", pX @ pQ, pX) + pc
+        e_calc = float(pE.min())
+        e_aud = raw.get("audit", {}).get("e_best")
+        if e_aud is None:
+            sys.exit(f"  ★[{stage}] {fn} 에 audit.e_best 가 없다 — 중단")
+        if abs(e_calc - float(e_aud)) > 1e-6:
+            sys.exit(f"  ★[{stage}] 정답지 불일치: 계산 {e_calc:.6f} vs "
+                     f"audit {e_aud} — 중단")
+        if int(raw.get("n_qubits", pn)) != pn:
+            sys.exit(f"  ★[{stage}] 큐빗 수 불일치: 계산 {pn} vs "
+                     f"json {raw.get('n_qubits')} — 중단")
+        deg = int((pE < e_calc + 1e-9).sum())
+
+        # 규약 변환 -> 게이지 (json note 의 지시 순서. 함정 1)
+        pQs = B.to_step_convention(pQ)
+        pQ2, pfl, prs, pc2, pm2 = B.gauge_transform(pQs, pc)
+        if not pm2.get("all_removed", False):
+            return None, None, None, "제약1 - 게이지 변환 후에도 음수 결합 잔존"
+
+        fscore = raw.get("friendliness", {}).get("score")
+        info = dict(n_qubits=pn, n_payments=pnpay, n_banks=len(raw["banks"]),
+                    seed=stage.lower(), concentration=float("nan"),
+                    source=fn, weights=list(pW), e_best=e_calc,
+                    degeneracy=deg, p_random=deg / pN,
+                    friendliness=fscore, window=raw.get("window"),
+                    stress_level=raw.get("stress_level"))
+        note = ("%s / 친화도 %.4f / 정답지 %.1f 일치(축퇴 %d) / 뒤집은 변수 %d개"
+                % (fn, fscore if fscore is not None else float("nan"),
+                   e_calc, deg, int(np.sum(pfl))))
+        return pQ2, pc2, info, note
+
     return None, None, None, f"알 수 없는 단계 {stage}"
 
 
@@ -481,6 +544,9 @@
                     help="실기 제출을 실제로 수행 (없으면 제출 직전에 멈춘다)")
     ap.add_argument("--confirm-shots", type=int, default=None,
                     help="소모 예정 샷 수. 계산값과 다르면 중단한다")
+    ap.add_argument("--remaining", type=int, default=None,
+                    help="콘솔에서 확인한 실제 잔여 샷. 실기 실행에 필수. "
+                         "TOTAL_BUDGET(500)은 고정값이라 현재 잔여를 모른다")
     ap.add_argument("--wait", action="store_true", help="결과를 기다린다")
     ap.add_argument("--offline", action="store_true",
                     help="접속 없이 단계별 문제 생성·배치만 로컬에서 점검한다")
@@ -498,6 +564,13 @@
     if args.offline:
         return offline_check(args)
 
+    # ★ 함정 6 — 결과 파일 덮어쓰기 금지.
+    #   8/15 의 500샷 배치 결과가 8/16 SHOCK 실행에 덮여 분실된 전례가 있다.
+    if os.path.exists(args.out):
+        sys.exit(f"\n[중단] 결과 파일 '{args.out}' 이 이미 있다.\n"
+                 f"       --out 을 다른 이름으로 줄 것 "
+                 f"(예: --out pasqal_20260822_{{단계}}.json)")
+
     conn, devices = connect(args)
     if args.target == "none":
         print("\n연결 확인만 수행했다. 아무것도 제출하지 않았다.")
@@ -529,6 +602,25 @@
     print(f"  ── 합계 {planned}샷 / 실행 후 잔여 {TOTAL_BUDGET - planned}샷")
 
     if args.target == "qpu":
+        # ★ 게이트 3 — 0샷 단계는 QPU 로 보내지 않는다.
+        #   submit() 이 n = max(int(shots), 1) 로 올리기 때문에(390줄)
+        #   '거부가 결과'인 A·C 가 로컬 배치를 통과하면 실제로 제출된다.
+        #   Pasqal 의 최소 샷 정책을 우리가 확인하지 못했으므로
+        #   (runs=1 을 서버가 최소값으로 올릴 가능성) 아예 막는다.
+        #   거부 확인은 --target emu (mimic_qpu=True) 또는 --offline 으로 한다.
+        zero = [s for s in args.stages if STAGES[s]["shots"] == 0]
+        if zero:
+            sys.exit(f"\n[중단] 0샷 단계 {zero} 는 QPU 로 보낼 수 없다.\n"
+                     f"       submit() 이 runs=max(shots,1)=1 로 올려 실제 제출된다.\n"
+                     f"       거부 확인은 --target emu 또는 --offline 으로 할 것")
+        # ★ 게이트 2 — 실제 잔여 샷 대조
+        if args.remaining is None:
+            sys.exit("\n[중단] 실기 실행에는 --remaining <콘솔에서 확인한 잔여샷> 이 필요하다.\n"
+                     "       TOTAL_BUDGET 은 500 고정이라 현재 잔여를 모른다.")
+        if planned > args.remaining:
+            sys.exit(f"\n[중단] 계획 {planned}샷 > 잔여 {args.remaining}샷. 초과 실행 금지")
+        print(f"\n[잔여 대조] 계획 {planned}샷 <= 잔여 {args.remaining}샷 — 통과 "
+              f"(실행 후 {args.remaining - planned}샷 남음)")
         if not args.live:
             print("\n[중단] 실기 제출은 --live 가 있어야 수행된다.")
             print(f"       실행하려면: --target qpu --stages {' '.join(args.stages)} "
@@ -544,8 +636,13 @@
         print(" " * 50)
 
     emu_class = EmuMPSBackend if args.emu == "MPS" else EmuFreeBackend
+    # ★ 게이트 4 — weights 출처.  모듈 상수를 'weights' 로 기록하면
+    #   FRIENDLY/UNFRIENDLY(=json 의 (1.0,0.0,0.5))와 어긋난 값이 결과에 남는다.
+    #   단계별 실제 값은 각 rec["instance"]["weights"] 에 들어간다.
     report = {"target": args.target, "device": dev_name, "stages": [],
-              "weights": list(WEIGHTS), "planned_shots": planned}
+              "weights_module_default": list(WEIGHTS), "planned_shots": planned,
+              "remaining_declared": args.remaining,
+              "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
     used = 0
 
     for stage in args.stages: