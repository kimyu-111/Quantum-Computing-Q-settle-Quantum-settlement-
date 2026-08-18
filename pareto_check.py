# PARETO_CHECK_V1  -> pareto_check.py 로 저장
import json, sys, itertools
import qs_core as C
def load(fn):
    r=json.load(open(fn,encoding='utf-8'))
    return C.Instance(list(r['banks']),[tuple(p) for p in r['payments']],
                      dict(r['balances']),set(r['banks']),dict(r['meta'])), tuple(r['weights'])
for fn in sys.argv[1:]:
    inst,W=load(fn); npay=len(inst.payments)
    feas=[]
    for x in itertools.product([0,1],repeat=npay):
        if C.feasible(inst,list(x)):
            feas.append((list(x),C.raw_objectives(inst,list(x))))
    print('='*60); print(fn,'| 실행가능',len(feas),'/',2**npay)
    def dom(a,b):
        ge=a['settle']>=b['settle'] and a['delay']<=b['delay'] and a['liq_used']<=b['liq_used'] and a['imbalance']<=b['imbalance']
        gt=a['settle']>b['settle'] or a['delay']<b['delay'] or a['liq_used']<b['liq_used'] or a['imbalance']<b['imbalance']
        return ge and gt
    pf=[(x,o) for x,o in feas if not any(dom(o2,o) for _,o2 in feas)]
    print(' 파레토 최적 %d개'%len(pf))
    for x,o in pf:
        print('  %s settle %.1f delay %.1f liq %.1f imb %.1f'%(''.join(map(str,x)),o['settle'],o['delay'],o['liq_used'],o['imbalance']))
    print(' 가중치 민감도:')
    for w in [(1.,0.,0.),(1.,0.,0.5),(1.,0.5,0.),(1.,0.,2.),(1.,1.,1.)]:
        best=min(feas,key=lambda t:-t[1]['settle']+w[1]*t[1]['imbalance']+w[2]*t[1]['delay'])
        print('   w=%s -> %s (성사 %d건)'%(w,''.join(map(str,best[0])),sum(best[0])))