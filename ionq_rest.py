# IONQ_REST_V1
# ionq_rest.py — qiskit-ionq 를 거치지 않고 IonQ API 에 직접 물어본다.
#
# 왜: SDK 가 400 을 던지는데 본문이 비어 있어(body=) 원인을 못 본다.
#     REST 로 직접 쏘면 API 가 실제 오류 메시지를 돌려준다.
#     이걸로 "SDK 문제"인지 "계정/권한 문제"인지 갈린다.
#
# GET 두 개는 조회만, POST 는 시뮬레이터라 무료다.
#
# 실행:
#   & C:\Users\kimyo\miniconda3\envs\qsettle\python.exe -X utf8 -u .\ionq_rest.py > .\ionq_rest_log.txt 2>&1

import os, sys, json, urllib.request, urllib.error

KEY = os.environ.get("IONQ_API_KEY")
if not KEY:
    print("FAIL: IONQ_API_KEY 필요"); sys.exit(1)
BASE = "https://api.ionq.co/v0.3"

def call(method, path, payload=None):
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "apiKey " + KEY)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return -1, repr(e)

def show(tag, code, body, limit=600):
    b = body.encode("ascii", "backslashreplace").decode()
    print("  %-28s HTTP %s" % (tag, code))
    print("    %s" % b[:limit])

print("=" * 72)
print("[1] 인증 확인 (조회만)")
show("GET /backends", *call("GET", "/backends"))
print()
show("GET /jobs?limit=3", *call("GET", "/jobs?limit=3"))

print("=" * 72)
print("[2] 최소 회로 제출 — 시뮬레이터 (무료)")
job = {
    "target": "simulator",
    "shots": 50,
    "name": "qsettle-diag",
    "input": {
        "format": "ionq.circuit.v0",
        "qubits": 2,
        "circuit": [
            {"gate": "h", "target": 0},
            {"gate": "cnot", "control": 0, "target": 1},
        ],
    },
}
code, body = call("POST", "/jobs", job)
show("POST /jobs (2큐빗 h+cnot)", code, body, 900)

if code in (200, 201):
    try:
        jid = json.loads(body).get("id")
        print("\n  제출 성공. job id:", jid)
        print("  -> SDK 경로만의 문제다. qiskit-ionq 버전/페이로드 확인으로 좁혀진다.")
    except Exception:
        pass
else:
    print("\n  제출 실패. 위 본문에 실제 사유가 있다.")
    print("  자주 나오는 사유: 프로젝트 미지정 / 예산 미배정 / 조직 정책 / target 이름")

print("=" * 72)
print("[3] target 이름 변형 시험")
for t in ("simulator", "qpu.forte-1", "qpu.aria-1"):
    j = dict(job); j["target"] = t; j["name"] = "qsettle-diag-" + t
    if t.startswith("qpu"):
        print("  %-14s -> QPU 는 건너뜀(과금)" % t); continue
    c, b = call("POST", "/jobs", j)
    show("target=" + t, c, b, 300)
print("=" * 72)