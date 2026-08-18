import time, json, qs_core as C, qs_data as D, numpy as np
from qs_ablation import qubits_A, qubits_cond
df = D.load_csv('합성데이터_은행거래_202606.csv')
PAYS=(8,14,20,26,32); BANKS=(5,9,14,20)
rows=[]
print(f"{'결제':>4}{'은행':>4}{'A':>6}{'B2':>5}{'밀도':>7}{'음수%':>7}{'뒤집후%':>8}{'세기폭':>9}{'결제/은행':>9}", flush=True)
for p in PAYS:
    for mb in BANKS:
        try:
            i0=D.slice_instance(df,n_pay_target=p,seed=0,alpha=0.25,min_banks=mb,max_levels=None,verbose=False)
            i7=D.slice_instance(df,n_pay_target=p,seed=0,alpha=0.25,min_banks=mb,max_levels=7,verbose=False)
        except Exception as e:
            print(f'{p:>4}{mb:>4}  실패', flush=True); continue
        P,B=len(i0.payments),len(i0.banks)
        a,b2=qubits_A(i0),qubits_cond(i7)
        Q,c,_,n,_=C.build_qubo(i7); U=C.sym_to_upper(Q); E=C.offdiag(U)
        dens=len(E)/(n*(n-1)/2)
        mags=[abs(w) for _,_,w in E]
        neg=sum(abs(w) for _,_,w in E if w<0)/max(sum(mags),1e-9)
        dyn=max(mags)/min(mags) if mags else 1
        Q2,c2,inf=C.flip_qubo(Q,c); neg2=C.neg_weight_ratio(Q2)
        rows.append(dict(npay=P,nbank=B,qA=a,qB2=b2,density=dens,neg=neg,neg_flip=neg2,
                         dyn=dyn,ppb=P/B,all_removed=bool(inf['all_removed'])))
        print(f'{P:>4}{B:>4}{a:>6}{b2:>5}{dens:>7.3f}{neg*100:>7.1f}{neg2*100:>8.1f}{dyn:>9.1f}{P/B:>9.2f}', flush=True)
json.dump(rows, open('results/grid2d.json','w'), ensure_ascii=False, indent=1)
R=rows
P=np.array([r['npay'] for r in R],float); B=np.array([r['nbank'] for r in R],float)
print()
for lab,key in (('A(quantum only)','qA'),('B2(AI+양자)','qB2')):
    Y=np.array([r[key] for r in R],float)
    X=np.column_stack([np.ones_like(P),P,B]); beta,*_=np.linalg.lstsq(X,Y,rcond=None)
    pred=X@beta; r2=1-((Y-pred)**2).sum()/((Y-Y.mean())**2).sum()
    print(f'{lab:<16} 큐빗 = {beta[1]:.2f}x결제 + {beta[2]:.2f}x은행 + {beta[0]:.2f}  R2={r2:.3f} 최대잔차={np.abs(Y-pred).max():.1f}', flush=True)
d=np.array([r['density'] for r in R]); ppb=np.array([r['ppb'] for r in R])
cc=np.corrcoef(ppb,d)[0,1]; cp=np.corrcoef(P,d)[0,1]; cb=np.corrcoef(B,d)[0,1]
print(f'\n밀도 상관: 은행당결제수 {cc:+.3f} / 결제수 {cp:+.3f} / 은행수 {cb:+.3f}', flush=True)
print(f'밀도 범위 {d.min():.3f}~{d.max():.3f}', flush=True)
print(f'게이지 완전제거 {sum(r["all_removed"] for r in R)}/{len(R)}칸', flush=True)