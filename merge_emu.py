import json
def load(p):
    return json.loads(open(p, encoding="utf-8").read().replace("NaN", "null"))
p = load("pasqal_20260822_emu_pair.json")
f = load("pasqal_20260822_emu_fetched.json")
m = {b["stage"]: b["counts"] for b in f["batches"]}
for s in p["stages"]:
    s["counts"] = m[s["stage"]]
    s["target"] = "emu"
open("pasqal_20260822_emu_merged.json", "w", encoding="utf-8").write(
    json.dumps(p, ensure_ascii=False, indent=2))
print("병합 완료 — 단계", [s["stage"] for s in p["stages"]],
      "샷", [sum(s["counts"].values()) for s in p["stages"]])
