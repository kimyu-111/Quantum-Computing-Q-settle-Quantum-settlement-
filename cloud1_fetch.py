"""
cloud1_fetch.py — 제출한 배치의 결과를 회수한다

2026-08-14 에뮬 리허설에서 배치 4개(B1·B2·D·E)가 접수됐다.
--wait 없이 제출했으므로 결과는 이 스크립트로 따로 가져온다.
대기열(제출 당시 344개)이 있으므로 몇 시간 걸릴 수 있다 — 여러 번 돌려도 된다.
조회는 크레딧을 쓰지 않는다.

하는 일
  1. cloud1_pasqal_result.json 에서 batch id 를 읽는다 (또는 --batch 로 직접)
  2. 상태를 조회한다 (PENDING / RUNNING / DONE / ERROR)
  3. DONE 이면 측정 분포를 회수하고, 제출 때와 같은 인스턴스를 재구성해
     에너지점수·성공확률을 계산한다 (재구성 일치 여부를 seed 로 검증)
  4. cloud1_fetch_result.json 으로 저장 — 덱의 '측정 분포' 그림 원자료

사용법
  python cloud1_fetch.py                       # 결과 파일의 배치 전부 조회
  python cloud1_fetch.py --watch 600           # 10분 간격으로 완료까지 반복 조회
  python cloud1_fetch.py --batch <id>          # 특정 배치만
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# ── 제출 스크립트의 문제 생성 로직을 그대로 재사용한다 ──────────────────────
#   같은 코드가 같은 순서로 탐색하므로 같은 인스턴스가 나온다 (결정론).
#   그래도 seed 를 대조해 정말 같은 문제인지 확인한다.
import cloud1_pasqal as CP
import qs_toy as T

from pasqal_cloud import SDK

IN_DEFAULT = "cloud1_pasqal_result.json"
OUT_DEFAULT = "cloud1_fetch_result.json"


def connect_sdk(args):
    user = args.user or os.environ.get("PASQAL_USER", "")
    pw = args.password or os.environ.get("PASQAL_PASS", "")
    proj = args.project or os.environ.get("PASQAL_PROJECT", "")
    if not (user and pw and proj):
        sys.exit("자격증명이 없다. PASQAL_USER/PASQAL_PASS/PASQAL_PROJECT 설정할 것")
    return SDK(username=user, password=pw, project_id=proj)


def load_submissions(path):
    if not os.path.exists(path):
        sys.exit(f"제출 기록 {path} 이 없다. --batch 로 id 를 직접 주거나 "
                 "cloud1_pasqal_result.json 이 있는 폴더에서 실행할 것")
    d = json.load(open(path, encoding="utf-8"))
    subs = [s for s in d.get("stages", []) if s.get("status") == "SUBMITTED"]
    return d, subs


def job_counts(job):
    """Job 에서 비트열 카운트를 최대한 관대하게 꺼낸다 (SDK 버전 차이 방어)."""
    for attr in ("result", "full_result"):
        r = getattr(job, attr, None)
        if r is None:
            continue
        if isinstance(r, dict):
            # full_result 는 {'counter': {...}, 'raw': [...]} 형태일 수 있다
            if "counter" in r and isinstance(r["counter"], dict):
                return dict(r["counter"])
            if all(isinstance(v, (int, float)) for v in r.values()):
                return dict(r)
    return None


def rebuild_problem(stage, device, max_qubits, want_seed):
    """제출 때와 같은 인스턴스를 재구성하고 seed 로 검증한다."""
    Q, const, info, note = CP.build_stage_problem(stage, device, max_qubits)
    if Q is None:
        return None, None, None, f"재구성 실패: {note}"
    if want_seed is not None and info.get("seed") != want_seed:
        return None, None, None, (f"재구성 불일치: 기대 seed {want_seed}, "
                                  f"실제 {info.get('seed')} — 탐색 순서가 바뀌었다")
    return Q, const, info, None


def score_counts(counts, Q, const):
    """측정 분포 -> 에너지점수·성공확률. Pulser 비트열은 원자 순서대로 '1'=여기."""
    n = Q.shape[0]
    es = [T.qubo_energy(Q, np.array([(k >> i) & 1 for i in range(n)], float),
                        const) for k in range(1 << n)]
    e_best, e_worst = min(es), max(es)
    total = sum(counts.values())
    acc = hit = 0.0
    bad_len = 0
    for bits, c in counts.items():
        b = str(bits).replace(" ", "")
        if len(b) != n:
            bad_len += int(c)
            continue
        x = np.array([int(ch) for ch in b], dtype=float)
        e = T.qubo_energy(Q, x, const)
        acc += e * c
        if abs(e - e_best) < 1e-9:
            hit += c
    used = total - bad_len
    if used <= 0:
        return {"error": f"비트열 길이가 전부 {n} 과 다르다 (총 {total}표본)"}
    span = (e_worst - e_best) or 1.0
    return {"energy_score": round((e_worst - acc / used) / span, 4),
            "success_prob": round(hit / used, 4),
            "samples": int(used), "dropped": int(bad_len),
            "best_energy": e_best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user"); ap.add_argument("--password"); ap.add_argument("--project")
    ap.add_argument("--in", dest="infile", default=IN_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--batch", help="특정 batch id 하나만 조회")
    ap.add_argument("--max-qubits", type=int, default=12,
                    help="제출 때 값과 같아야 재구성이 일치한다")
    ap.add_argument("--watch", type=int, default=0,
                    help="초 단위 간격으로 전부 끝날 때까지 반복 조회")
    args = ap.parse_args()

    sdk = connect_sdk(args)

    if args.batch:
        subs = [{"stage": "?", "batch": args.batch}]
        submitted_doc = None
    else:
        submitted_doc, subs = load_submissions(args.infile)
        if not subs:
            sys.exit("SUBMITTED 상태의 배치가 없다")

    # 재구성용 장비 (실 사양)
    devices = None
    try:
        from pulser_pasqal import PasqalCloud
        conn = PasqalCloud(username=args.user or os.environ["PASQAL_USER"],
                           password=args.password or os.environ["PASQAL_PASS"],
                           project_id=args.project or os.environ["PASQAL_PROJECT"])
        devices = conn.fetch_available_devices()
    except Exception as e:
        print(f"[경고] 장비 사양 조회 실패({type(e).__name__}) — "
              "점수 계산은 재구성 가능한 경우에만 수행")

    device = None
    if devices:
        for name, dev in devices.items():
            if "FRESNEL_CAN1".lower() in name.lower():
                device = dev
                break

    while True:
        print("=" * 74)
        print(time.strftime("%H:%M:%S"), "배치 상태 조회")
        print("=" * 74)
        out = {"fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"), "batches": []}
        n_done = n_err = 0

        for s in subs:
            bid = s["batch"]
            stage = s.get("stage", "?")
            tgt = s.get("target", "?")
            rec = {"stage": stage, "target": tgt, "batch": bid}
            try:
                b = sdk.get_batch(id=bid, fetch_results=True)
            except Exception as e:
                print(f"  [{stage}/{tgt}] {bid[:8]}…  조회 실패: {type(e).__name__}: {e}")
                rec["error"] = f"{type(e).__name__}: {e}"
                out["batches"].append(rec)
                continue

            jobs = getattr(b, "ordered_jobs", None) or getattr(b, "jobs", []) or []
            if isinstance(jobs, dict):
                jobs = list(jobs.values())
            statuses = [str(getattr(j, "status", "?")) for j in jobs]
            rec["status"] = statuses
            print(f"  [{stage}/{tgt}] {bid[:8]}…  job {len(jobs)}개  상태 {statuses}")

            done_jobs = [j for j in jobs
                         if str(getattr(j, "status", "")).upper() == "DONE"]
            err_jobs = [j for j in jobs
                        if str(getattr(j, "status", "")).upper() in
                        ("ERROR", "CANCELED")]
            n_err += len(err_jobs)
            for j in err_jobs:
                msg = getattr(j, "errors", None) or getattr(j, "error", None)
                print(f"      오류 상세: {msg}")
                rec["job_error"] = str(msg)

            if not done_jobs:
                out["batches"].append(rec)
                continue
            n_done += 1

            counts = job_counts(done_jobs[0])
            if counts is None:
                print("      결과 형식을 못 읽었다 — full_result 원본을 저장한다")
                rec["raw_result"] = str(getattr(done_jobs[0], "full_result",
                                                None))[:2000]
                out["batches"].append(rec)
                continue

            total = sum(counts.values())
            top = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
            print(f"      표본 {total}개 / 상위 5: {top}")
            rec["counts"] = {str(k): int(v) for k, v in counts.items()}

            # 점수 계산 (재구성 검증 포함)
            if device is not None and submitted_doc is not None:
                want_seed = (s.get("instance") or {}).get("seed")
                Q, const, info, why = rebuild_problem(
                    stage, device, args.max_qubits, want_seed)
                if Q is None:
                    print(f"      점수 생략 — {why}")
                    rec["score_skipped"] = why
                else:
                    m = score_counts(counts, Q, const)
                    rec["metrics"] = m
                    if "error" in m:
                        print(f"      점수 실패 — {m['error']}")
                    else:
                        print(f"      에너지점수 {m['energy_score']} / "
                              f"성공확률 {m['success_prob']} "
                              f"(표본 {m['samples']}, 제외 {m['dropped']})")
            out["batches"].append(rec)

        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n완료 {n_done}/{len(subs)} / 오류 job {n_err} / 저장: {args.out}")

        if n_done >= len(subs) or not args.watch:
            break
        print(f"{args.watch}초 후 재조회 (중단: Ctrl+C)")
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()