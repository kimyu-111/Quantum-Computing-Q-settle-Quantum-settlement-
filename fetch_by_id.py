# FETCH_BY_ID_V1
# fetch_by_id.py - 배치 ID 로 직접 조회한다 (cloud1_fetch 목록에서 누락된 배치용)
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\fetch_by_id.py > .\fetch_by_id_log.txt 2>&1
# 결과: fetch_by_id_result.json (counts 포함) — 이 파일을 채팅에 올릴 것

import os, sys, json, inspect
from collections import Counter

TARGETS = {
    "d4b54720-5bdd-4d8a-8566-729de947338b": "SHOCK_EMU_MPS",
    "feb6977e-10dc-4a3f-b889-cc07d70f37e8": "SHOCK_QPU",
    "1a962e21-4b7d-430c-819e-39492d4aa846": "B2_REPRO_QPU",
}

def safe(x):
    return str(x).encode("ascii", "backslashreplace").decode()

u = os.environ.get("PASQAL_USER")
p = os.environ.get("PASQAL_PASS")
pr = os.environ.get("PASQAL_PROJECT") or "e9212600-0399-4fde-8eb7-af6e65d3572e"
print("creds:", bool(u), bool(p), "| project:", pr)
if not (u and p):
    print("FAIL: PASQAL_USER / PASQAL_PASS 환경변수 필요")
    sys.exit(1)

from pulser_pasqal import PasqalCloud
conn = PasqalCloud(username=u, password=p, project_id=pr)

# SDK 핸들 찾기
sdk = None
for attr in ("_sdk_connection", "sdk", "_sdk", "connection", "_connection"):
    o = getattr(conn, attr, None)
    if o is not None and hasattr(o, "get_batch"):
        sdk = o
        print("sdk handle:", attr)
        break
if sdk is None and hasattr(conn, "get_batch"):
    sdk = conn
    print("sdk handle: conn itself")
if sdk is None:
    print("conn members:", [m for m in dir(conn) if not m.startswith("__")])
    print("FAIL: get_batch 경로를 못 찾음. 위 목록을 붙여줄 것")
    sys.exit(1)

out = {"batches": []}
for bid, label in TARGETS.items():
    print("=" * 60)
    print(label, bid)
    try:
        b = sdk.get_batch(bid)
    except Exception as e:
        print("  조회 실패:", safe(repr(e))[:200])
        continue
    st = getattr(b, "status", None)
    print("  batch status:", safe(st))
    jobs = getattr(b, "jobs", None)
    if isinstance(jobs, dict):
        jobs = list(jobs.values())
    jobs = jobs or []
    print("  jobs:", len(jobs))
    total = Counter()
    for j in jobs:
        js = getattr(j, "status", None)
        res = getattr(j, "result", None) or getattr(j, "full_result", None)
        print("    job status=%s result_type=%s" % (safe(js), type(res).__name__))
        if isinstance(res, dict):
            # {'counter': {...}} 또는 {'bitstring': n} 형태 모두 대응
            inner = res.get("counter") if "counter" in res else res
            if isinstance(inner, dict):
                for k, v in inner.items():
                    if isinstance(k, str) and set(k) <= {"0", "1"}:
                        total[k] += int(v)
    print("  합계 샷:", sum(total.values()), "| 고유상태:", len(total))
    if total:
        top = total.most_common(5)
        print("  상위 5:", [(k, v) for k, v in top])
    out["batches"].append(dict(label=label, batch=bid, status=safe(st),
                               counts=dict(total), samples=sum(total.values())))

json.dump(out, open("fetch_by_id_result.json", "w"), indent=1)
print("=" * 60)
print("saved fetch_by_id_result.json")