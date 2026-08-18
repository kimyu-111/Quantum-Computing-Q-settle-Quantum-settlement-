# DUMP_PASQAL_V1
import inspect, re
import cloud1_pasqal as P
out = [inspect.getsource(P.build_stage_problem)]
for n, f in inspect.getmembers(P, inspect.isfunction):
    if re.search(r"run|submit|place|seq|layout|friend|stage", n, re.I) and n != "build_stage_problem":
        out.append("#===== " + n + " =====\n" + inspect.getsource(f))
open("bsp_dump.txt", "w", encoding="utf-8").write("\n\n".join(out))
print("dumped", len(out), "functions")