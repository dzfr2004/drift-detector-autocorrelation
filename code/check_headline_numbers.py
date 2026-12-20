"""Recomputes every number of the abstract and the headline numbers of the article from the files in raw/ and results/. Needs numpy, pandas, scipy.
Run from the repository folder: python code/check_headline_numbers.py"""
import numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata
H=2000
d=pd.read_csv('raw/e2_streams.csv.gz'); d['hit']=d.delay>0
NINE=sorted(set(d.det)-{'GMA'}); TEN=sorted(set(d.det))
def score(g):  # composite score per detector
    n=len(g)/g.det.nunique(); q=g.groupby('det').agg(h=('hit','sum'),fa=('fa','sum')); dl=g[g.hit].groupby('det').delay.sum().reindex(q.index).fillna(0)
    h=q.h.astype(float); return (h/n)*(h/(h+q.fa).clip(lower=1))*(1-np.where(h>0,dl/h.clip(lower=1),H)/H)
S={k:score(g) for k,g in d.groupby(['arm','cond'])}
conds=sorted(d.cond.unique()); dep=[c for c in conds if not c.startswith('ID')]; ind=lambda c:'ID_'+c.split('_')[1]+'_k1'
def tau(x,y,D): return np.mean([kendalltau(S[x,ind(c)][D],S[y,c][D])[0] for c in dep])
far=d[d.variant==0].groupby(['cond','arm','det']).fa.mean()
print('E2 median false alarms, dependent:',{a:round(far[far.index.isin(dep,level=0)].xs(a,level=1).pipe(lambda s:s if a!='A' else s[s.index.get_level_values(1)!='GMA']).median(),2) for a in 'ABC'})
print('E2 median false alarms, independent:',{(c,a):round(far[c,a].median(),2) for c in conds if c not in dep for a in 'BC'})
for D,n in ((NINE,'nine'),(TEN,'ten')): print('E2 tau,',n,{f'{x} ind, {y} dep':round(tau(x,y,D),2) for x,y in ('AA','BB','CC','AC')})
for a in 'AC': print('E2 loss when the winner on independent errors is picked in arm',a,round(np.mean([1-S['C',c][S[a,ind(c)][NINE].idxmax()]/S['C',c].max() for c in dep]),2))
det=d[d.cond.isin(dep)&(d.det!='GMA')].groupby(['arm','det']).hit.mean(); print('E2 detection rate, nine:',det.groupby('arm').mean().round(2).to_dict())
s=pd.read_csv('results/E3_scores.csv'); s=s[s.det.isin(NINE)]
mr=lambda a,o:(-s[(s.arm==a)&(s.order==o)].pivot(index='det',columns='ds',values='M')).rank().mean(axis=1)
print('E3 tau shuffled (P) against original (O), nine:',{a:round(kendalltau(mr(a,'P'),mr(a,'O'))[0],2) for a in 'ABC'})
h=pd.read_csv('results/E1_horizon_choice.csv'); print('E1 prediction factors, median over detectors: chosen horizon %.2f, 1,000 instances %.2f'%(h.f_own.median(),h.f_1000.median()))
p=pd.read_csv('results/E4_positive_control.csv',keep_default_na=False); p['sig']=(p.n_ge+1)/60<=.05; print('E4 positive control, % flagged'); print((100*p.groupby(['rho','pattern','baseline']).sig.mean()).round(1).unstack())

# Comparison at exactly 1 false alarm per 10,000 (from the operating curves)
v=pd.read_csv('raw/e2_operating_curves.csv.gz'); dc=[f'd{i}' for i in range(6)]; v['far']=(v.fc+v.fa)/2; v['tp']=(v[dc]>0).sum(axis=1); v['ds']=v[dc].clip(lower=0).sum(axis=1)
def at_one(x):
    x=x.sort_values('g'); f=np.minimum.accumulate(x.far.values/100); t=x.tp.values/600; dl=np.where(x.tp>0,x.ds/x.tp.clip(lower=1),H)
    if f.min()>1: return 0,0
    j=int(np.argmax(f<=1))
    if j==0: a,b=t[0],dl[0]
    else: lo,hi=max(f[j],.005),f[j-1]; w=np.log(hi)/(np.log(hi)-np.log(lo)); a,b=t[j-1]*(1-w)+t[j]*w,dl[j-1]*(1-w)+dl[j]*w
    return a,a*a/(a+1)*(1-b/H)
Q={k:at_one(x) for k,x in v.groupby(['cond','det','g'])[['far','tp','ds']].sum().reset_index().groupby(['cond','det'])}
T,M=[pd.DataFrame({c:{n:Q[c,n][i] for n in NINE} for c in conds}) for i in (0,1)]
print('Equal rates: first place by composite',M[dep].idxmax().value_counts().to_dict(),'and by detection',T[dep].idxmax().value_counts().to_dict())
print('Equal rates: tau independent and dependent %.2f'%np.mean([kendalltau(M[ind(c)],M[c])[0] for c in dep]))
pk={c:S['A',ind(c)][NINE].idxmax() for c in dep}; print('Equal rates: loss of the default choice, composite %.2f, detection %.2f'%tuple(np.mean([1-X[c][pk[c]]/X[c].max() for c in dep]) for X in (M,T)))
h=pd.read_csv('results/E1_horizon_test.csv'); g=h[h.h!=1000]; print('Horizon test: frozen better than 1,000 in',(g.frozen<g.long).sum(),'of',len(g),'| median factors',(2**h[['frozen','long','common']].median()).round(2).to_dict())

# E1 rates quoted in the abstract
a=pd.read_csv('raw/e1_sequences.csv.gz'); a['far']=a.alarms/5; a=a.groupby(['cond','det']).far.mean(); print('E1, error rate 0.2, independent and Markov with ratio 4:',{d:(round(a['ID_p0.2_k1',d],2),round(a['MK_p0.2_k4',d],1)) for d in ('HDDM-A','CUSUM')})
# Horizon test: factors by detector, and frozen horizons against one common horizon of 30
f=h.set_index('det')[['frozen','long','common']]; print('Horizon test factors'); print((2**f).round(1).T.to_string())
near=(f.frozen-f.common).abs()<1e-9; print('Frozen against common 30: better',((f.frozen<f.common)&~near).sum(),'equal',near.sum(),'worse',((f.frozen>f.common)&~near).sum())
# Kinds of change at exactly equal rates (Table of Section 5.2 and Table S9)
def hits(path,dur):
    v=pd.read_csv(path); v['far']=(v.fc+v.fa)/2
    for i in range(6): v[f'h{i}']=((v[f'd{i}']>0)&(v[f'd{i}']<=dur[i])).astype(int)
    return v.groupby(['cond','det','g'])[['far']+[f'h{i}' for i in range(6)]].sum().reset_index()
def equal(v,sel):
    o={}
    for (c,d),x in v[v.det.isin(NINE)].groupby(['cond','det']):
        x=x.sort_values('g'); q=np.minimum.accumulate(x.far.values/100); t=x[[f'h{i}' for i in sel]].sum(axis=1).values/(100*len(sel))
        if q.min()>1: o[c,d]=0; continue
        j=int(np.argmax(q<=1))
        if j==0: o[c,d]=t[0]
        else: lo,hi=max(q[j],.005),q[j-1]; w=np.log(hi)/(np.log(hi)-np.log(lo)); o[c,d]=t[j-1]*(1-w)+t[j]*w
    return pd.Series(o).unstack()[NINE]
old=hits('raw/e2_operating_curves.csv.gz',[H]*6); new=hits('raw/e2_operating_curves_further_changes.csv.gz',[500,1000,500,1000,H,H]); print('Kinds of change at equal rates')
for n,v,sel in (('lasting 25-100%',old,range(6)),('lasting 10%',new,[4,5]),('temporary 1,000',new,[1,3]),('temporary 500',new,[0,2]),('+100% for 500',new,[0]),('+100% for 1,000',new,[1]),('+50% for 500',new,[2]),('+50% for 1,000',new,[3]),('+10% abrupt',new,[4]),('+10% gradual',new,[5])):
    X=equal(v,sel); Y=X.loc[dep]; oth=Y.drop(columns='CUSUM').max(axis=1); l=lambda p:np.mean([1-X.loc[c,p(c)]/X.loc[c].max() for c in dep])
    print(f"  {n}: CUSUM first in {(Y.idxmax(axis=1)=='CUSUM').sum()}, ADWIN in {(Y.idxmax(axis=1)=='ADWIN').sum()}, lead {100*(Y.CUSUM-oth).median():.1f} points, tau {np.mean([kendalltau(X.loc[ind(c)],X.loc[c])[0] for c in dep]):.2f}, loss at defaults {l(lambda c:'SEED'):.2f}, at equal rates {l(lambda c:X.loc[ind(c)].idxmax()):.2f}")
o=pd.read_csv('raw/e2_overshoot_diagnostic.csv.gz'); o=o[o.cond.isin(dep)&o.det.isin(TEN)].groupby(['cond','det'])[['fresh','resampled']].sum()/500; print('Arm C thresholds, median rate on new sequences %.2f, on block resamples %.2f, median ratio %.2f'%(o.fresh.median(),o.resampled.median(),(o.fresh/o.resampled).median()))
# E3 stream order, three temporal datasets (Online Resource 1)
TD=[x for x in s.ds.unique() if x!='Covtype']; m3=lambda a,o,D:(-s[(s.arm==a)&(s.order==o)&s.ds.isin(D)].pivot(index='det',columns='ds',values='M')).rank().mean(axis=1)
print('E3 tau of mean ranks, three temporal datasets:',{n:round(kendalltau(m3(*x,TD),m3(*y,TD))[0],2) for n,x,y in (('A',('A','P'),('A','O')),('B',('B','P'),('B','O')),('C',('C','P'),('C','O')),('C, blocks',('C','P'),('C','B')),('A shuffled, C original',('A','P'),('C','O')))})
k=pd.read_csv('results/E4_block_permutation_cusum.csv',keep_default_na=False); print('Change test, % flagged'); print(k.pivot(index=['rho','pattern'],columns='block',values='flagged').to_string())

# Round 3 additions
# Agreement at exactly equal rates by variance ratio (Fig. 4b); unreachable detectors score 0
q=pd.read_csv('results/E2_equal_false_alarm_rate.csv'); q=q[q.det.isin(NINE)].copy(); q.loc[q.unreach,['TDR','M']]=0
Q=q.pivot(index='cond',columns='det',values='M')[NINE]; dd=[c for c in Q.index if not c.startswith('ID')]
tk=pd.Series({c:kendalltau(Q.loc['ID_'+c.split('_')[1]+'_k1'],Q.loc[c])[0] for c in dd}); print('Equal rates: tau by variance ratio',tk.groupby([int(c.split('_k')[1]) for c in tk.index]).mean().round(2).to_dict())
# Detection-rate loss when choosing on independent errors with the thresholds of each arm
fd=pd.read_csv('results/E2_false_alarms_detection.csv'); fd=fd[fd.det.isin(NINE)]; T=fd.pivot_table(index=['cond','arm'],columns='det',values='TDR')
for arm in 'ABC':
    L=[];P=[]
    for c in dd: p=T.loc[('ID_'+c.split('_')[1]+'_k1',arm)].idxmax(); v=T.loc[(c,arm)]; L.append(1-v[p]/v.max()); P.append(p)
    print(f'Arm {arm}, choice by detection rate: picks {pd.Series(P).value_counts().to_dict()}, loss mean {np.mean(L):.3f} median {np.median(L):.3f} max {np.max(L):.3f}')
# Monte Carlo error of the arm summaries: resample the 100 streams of each condition, thresholds fixed
st=pd.read_csv('raw/e2_streams.csv.gz'); st=st[st.det.isin(NINE)&st.cond.isin(dd)].copy(); st['hit']=(st.delay>0).astype(float)
g=st.groupby(['cond','arm','det','rep']).agg(fa=('fa','mean'),hit=('hit','mean')).reset_index()
F=g.pivot_table(index=['cond','rep'],columns=['arm','det'],values='fa'); Hh=g.pivot_table(index=['cond','rep'],columns=['arm','det'],values='hit'); rg=np.random.default_rng(31); B=[]
for _ in range(1000):
    ix=[(c,r) for c in dd for r in rg.integers(0,100,100)]; f_=F.loc[ix].groupby(level=0).mean(); h_=Hh.loc[ix].groupby(level=0).mean()
    B.append({**{f'FAR median {a}':np.median(f_[a].values) for a in 'ABC'},**{f'TDR mean {a}':h_[a].values.mean() for a in 'ABC'}})
print('Monte Carlo 95% intervals'); print(pd.DataFrame(B).quantile([.025,.975]).round(3).T.to_string())
