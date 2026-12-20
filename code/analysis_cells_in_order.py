# Note: the paths in this file (/tmp/..., WORK/...) are from the original environment. They will not exist on your computer.
# Code of every analysis cell, in the order it was run. A record, not a one-click script.

# ==== recorded cell 1 ====


import river, numpy as np, time, os, inspect
from river import drift
from river.drift import binary
print(river.__version__, [n for n in dir(binary) if n[0].isupper()], [n for n in dir(drift) if n[0].isupper()])
rng=np.random.default_rng(0)
def markov(n,p,rho,rng):
    # stationary 2-state chain, marginal p, lag-1 autocorr rho: keep state w.p. rho, else redraw
    u=rng.random(n); v=(rng.random(n)<p).astype(np.int8)
    keep=u<rho; keep[0]=False
    idx=np.where(keep,0,np.arange(n)); idx=np.maximum.accumulate(idx)
    return v[idx]
x=markov(200000,.2,.6,rng); print('mean',x.mean(),'acf1',np.corrcoef(x[:-1],x[1:])[0,1])
D={'ADWIN':lambda:drift.ADWIN(),'PageHinkley':lambda:drift.PageHinkley(mode='up'),'DDM':lambda:binary.DDM(),'EDDM':lambda:binary.EDDM(),
 'HDDM_A':lambda:binary.HDDM_A(),'HDDM_W':lambda:binary.HDDM_W(),'FHDDM':lambda:binary.FHDDM(),'KSWIN':lambda:drift.KSWIN(seed=1)}
for k,f in D.items():
    d=f(); t=time.time(); c=0; n=20000 if k!='KSWIN' else 2000
    for v in x[:n].tolist():
        d.update(v); c+=d.drift_detected
    print(k,round((time.time()-t)/n*1e6,2),'us/upd alarms',c, {a:b for a,b in d._get_params().items()} if hasattr(d,'_get_params') else '')
print(os.cpu_count())


# ==== recorded cell 2 ====


code = r'''
import numpy as np, sys, json, os
from multiprocessing import Pool
from river import drift
from river.drift import binary
def markov(n,p,rho,rng):
    u=rng.random(n); v=(rng.random(n)<p).astype(np.int8)
    keep=u<rho; keep[0]=False
    idx=np.maximum.accumulate(np.where(keep,0,np.arange(n)))
    return v[idx]
D={'ADWIN':lambda:drift.ADWIN(),'PageHinkley':lambda:drift.PageHinkley(mode='up'),'DDM':lambda:binary.DDM(),'EDDM':lambda:binary.EDDM(),
   'HDDM_A':lambda:binary.HDDMA(),'HDDM_W':lambda:binary.HDDMW(),'FHDDM':lambda:binary.FHDDM()}
def run(d,xs):
    c=0
    for v in xs:
        d.update(v); c+=d.drift_detected
    return c
def job(a):
    rho,rep=a
    rng=np.random.default_rng([11,int(rho*100),rep])
    xs=markov(20000,.2,rho,rng).tolist()
    return rho,rep,{k:run(f(),xs) for k,f in D.items()}
if __name__=='__main__':
    R=200
    with Pool(2) as p: out=p.map(job,[(r,i) for r in (0,.2,.4,.6,.8,.9) for i in range(R)],chunksize=10)
    json.dump(out,open(sys.argv[1],'w'))
'''
import os,subprocess,json,time,sys,pandas as pd,numpy as np
W=os.environ['CS_WORKDIR']; os.makedirs(W+'/.cache',exist_ok=True)
open(W+'/.cache/null_pilot.py','w').write(code)
t=time.time(); r=subprocess.run([sys.executable,W+'/.cache/null_pilot.py',W+'/.cache/null.json'],capture_output=True,text=True); print(r.stderr[-500:],round(time.time()-t),'s')
out=json.load(open(W+'/.cache/null.json'))
df=pd.DataFrame([dict(rho=a,rep=b,**c) for a,b,c in out])
m=df.drop(columns='rep').groupby('rho').mean()/2   # per 10k
print('false alarms per 10,000 instances (mean of 200 streams of 20,000)'); print(m.round(2))
s=df.drop(columns='rep').groupby('rho').std()/2/np.sqrt(200); print('SE'); print(s.round(3))


# ==== recorded cell 3 ====


codeB = r'''
import numpy as np, sys, json
from multiprocessing import Pool
from river import drift
from river.drift import binary
from null_pilot import markov
G={ # detector: (constructor of threshold value, grid from lenient to strict, default)
 'ADWIN':(lambda v:drift.ADWIN(delta=v),[.3,.1,.03,.01,.002,5e-4,1e-4,1e-5,1e-7,1e-9,1e-12,1e-16,1e-22],.002),
 'PageHinkley':(lambda v:drift.PageHinkley(mode='up',threshold=v),[5,8,12,17,23,30,40,50,65,85,110,150,200],50),
 'DDM':(lambda v:binary.DDM(drift_threshold=v,warning_threshold=min(2.0,v-.1)),[2.2,2.6,3,3.5,4,4.6,5.3,6.2,7.3,8.6,10.5,13,17],3),
 'HDDM_A':(lambda v:binary.HDDMA(drift_confidence=v,warning_confidence=max(.005,v)),[.1,.03,.01,.001,1e-4,1e-5,1e-7,1e-9,1e-12,1e-16,1e-21,1e-28,1e-40],.001),
 'HDDM_W':(lambda v:binary.HDDMW(drift_confidence=v,warning_confidence=max(.005,v)),[.01,.001,1e-4,1e-5,1e-7,1e-9,1e-12,1e-16,1e-21,1e-28,1e-38,1e-52,1e-75],.001),
 'FHDDM':(lambda v:binary.FHDDM(confidence_level=v),[1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-9,1e-12,1e-16,1e-21,1e-28,1e-38,1e-52],1e-6)}
N0,N1=10000,1000
def job(a):
    rho,rep=a; rng=np.random.default_rng([23,int(rho*100),rep])
    pre=markov(N0,.2,rho,rng); post=markov(N1,.3,rho,rng); xs=np.concatenate([pre,post]).tolist()
    o={}
    for k,(f,g,dv) in G.items():
        L=[]
        for v in g:
            d=f(v); fa=0; det=None
            for i,x in enumerate(xs):
                d.update(x)
                if d.drift_detected:
                    if i<N0: fa+=1
                    elif det is None: det=i-N0+1; break
            L.append((fa,det))
        o[k]=L
    return rho,rep,o
if __name__=='__main__':
    R=int(sys.argv[2])
    with Pool(2) as p: out=p.map(job,[(r,i) for r in (0,.3,.6,.8) for i in range(R)],chunksize=5)
    json.dump(dict(grid={k:(g,dv) for k,(f,g,dv) in G.items()},out=out),open(sys.argv[1],'w'))
'''
codeC = r'''
import numpy as np, pandas as pd, sys, json
from multiprocessing import Pool
from river import naive_bayes, tree, linear_model, preprocessing
from null_pilot import D,run
C=sys.argv[1]
def errs(a):
    name,ln=a
    df=pd.read_csv(f'{C}/{name}.csv',nrows=60000); X=df.iloc[:,:-1]; y=df.iloc[:,-1].tolist()
    m={'NB':lambda:naive_bayes.GaussianNB(),'HT':lambda:tree.HoeffdingTreeClassifier(),'LR':lambda:preprocessing.StandardScaler()|linear_model.LogisticRegression()}[ln]()
    cols=list(X.columns); e=[]
    for row,t in zip(X.to_numpy().tolist(),y):
        x=dict(zip(cols,row)); p=m.predict_one(x); e.append(int(p!=t)); m.learn_one(x,t)
    return name,ln,e[1000:]
def surr(a):
    name,ln,e,kind,b,rep=a; e=np.array(e); n=len(e); rng=np.random.default_rng([5,rep,b])
    if kind=='block':
        s=int(rng.integers(b)); r=np.roll(e,s); k=n//b
        blocks=[r[i*b:(i+1)*b] for i in range(k)]+([r[k*b:]] if n%b else []); e=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    return name,ln,kind,b,rep,{k:run(f(),e.tolist()) for k,f in D.items()}
if __name__=='__main__':
    with Pool(2) as p:
        E=p.map(errs,[(n,l) for n in ('elec','weather','airlines') for l in ('NB','HT','LR')])
        jobs=[(n,l,e,'orig',0,0) for n,l,e in E]+[(n,l,e,'block',b,r) for n,l,e in E for b in (1,50,200,1000) for r in range(40)]
        S=p.map(surr,jobs,chunksize=4)
    json.dump(dict(E=E,S=S),open(sys.argv[2],'w'))
'''
open(W+'/.cache/rank_pilot.py','w').write(codeB); open(W+'/.cache/real_pilot.py','w').write(codeC)
t=time.time()
r=subprocess.run([sys.executable,'real_pilot.py',W+'/.cache',W+'/.cache/real.json'],capture_output=True,text=True,cwd=W+'/.cache'); print('C',r.stderr[-800:],round(time.time()-t),'s',flush=True)
t=time.time()
r=subprocess.run([sys.executable,'rank_pilot.py',W+'/.cache/rank.json','150'],capture_output=True,text=True,cwd=W+'/.cache'); print('B',r.stderr[-800:],round(time.time()-t),'s',flush=True)


# ==== recorded cell 4 ====


m.to_csv('pilot_A_null_false_alarms.csv'); s.to_csv('pilot_A_se.csv')
hdr="import sys; sys.path.insert(0,%r)\n"%(W+'/.cache')
open(W+'/.cache/rank_pilot.py','w').write(hdr+codeB); open(W+'/.cache/real_pilot.py','w').write(hdr+codeC)
t=time.time()
r=subprocess.run([sys.executable,'real_pilot.py',W+'/.cache',W+'/.cache/real.json'],capture_output=True,text=True,cwd=W+'/.cache'); print('C',r.stderr[-800:],round(time.time()-t),'s',flush=True)
J=json.load(open(W+'/.cache/real.json'))
R=pd.DataFrame([dict(stream=a,learner=b,kind=k,b=bb,rep=rep,**c) for a,b,k,bb,rep,c in J['S']])
st=[]
for n,l,e in J['E']:
    e=np.array(e,float); z=e-e.mean(); v=z.var(); ac=[(z[:-k]*z[k:]).mean()/v for k in (1,10,48,100)]
    st.append(dict(stream=n,learner=l,n=len(e),err=e.mean(),ac1=ac[0],ac10=ac[1],ac48=ac[2],ac100=ac[3]))
st=pd.DataFrame(st); print(st.round(3).to_string())
g=R.groupby(['stream','learner','kind','b'])[list(m.columns)].mean().round(1); print(g.to_string())
st.to_csv('pilot_C_error_autocorrelation.csv',index=False); g.to_csv('pilot_C_real_stream_alarms.csv')
t=time.time()
r=subprocess.run([sys.executable,'rank_pilot.py',W+'/.cache/rank.json','60'],capture_output=True,text=True,cwd=W+'/.cache'); print('B',r.stderr[-800:],round(time.time()-t),'s',flush=True)


# ==== recorded cell 5 ====


dets=list(m.columns); rows=[]
for (s_,l_),gg in R.groupby(['stream','learner']):
    o=gg[gg.kind=='orig'].iloc[0]
    for b in (1,50,200,1000):
        sb=gg[(gg.kind=='block')&(gg.b==b)]
        for k in dets: rows.append(dict(stream=s_,learner=l_,b=b,det=k,orig=o[k],mean=sb[k].mean(),p95=np.quantile(sb[k],.95),exceeds=o[k]>np.quantile(sb[k],.95)))
X=pd.DataFrame(rows); X.to_csv('pilot_C_exceedance.csv',index=False)
print(X.groupby('b').exceeds.agg(['sum','count'])); print(X.pivot_table(index='det',columns='b',values='exceeds',aggfunc='sum'))
tot=X.groupby('b')[['orig','mean']].sum(); print((tot['mean']/tot['orig']).round(3))
# lag-1 autocorr range, weather & airlines are weak
# ---- pilot B analysis
from scipy.stats import kendalltau
B=json.load(open(W+'/.cache/rank.json')); G=B['grid']; N0=10000;N1=1000
rec=[]
for rho,rep,o in B['out']:
    for k,L in o.items():
        for i,(fa,det) in enumerate(L): rec.append((rho,rep,k,i,fa,det))
Z=pd.DataFrame(rec,columns=['rho','rep','det','i','fa','delay'])
Z['hit']=Z.delay.notna(); Z['d']=Z.delay.fillna(N1)
A=Z.groupby(['rho','det','i']).agg(fa=('fa','mean'),tdr=('hit','mean'),d=('d','mean'),mtd=('delay','mean')).reset_index()
# composite M1 (Iovine et al.): TDR*(1-FAR)*(1-MTDnorm), FAR = false/(false+true)
def M1(q): 
    far=q.fa/(q.fa+q.tdr) if (q.fa+q.tdr)>0 else 0
    return 0 if q.tdr==0 else q.tdr*(1-far)*(1-q.mtd/N1)
A['M1']=A.apply(M1,axis=1)
A['default']=[G[k][0].index(G[k][1]) if G[k][1] in G[k][0] else -1 for k in A.det]
D0=A[A.i==A.default]
piv=D0.pivot(index='det',columns='rho',values='M1'); print('DEFAULT M1'); print(piv.round(3)); print(D0.pivot(index='det',columns='rho',values='fa').round(2)); print(D0.pivot(index='det',columns='rho',values='tdr').round(2))
# matched: strictness needed for mean false alarms per 10k <= target, calibrated at rho_c, evaluated at rho
def pick(rc,target):
    out={}
    for k,q in A[A.rho==rc].groupby('det'):
        ok=q[q.fa<=target].sort_values('i'); out[k]=int(ok.i.iloc[0]) if len(ok) else None
    return out
T=.5
rowsB=[]
for rho in sorted(A.rho.unique()):
    for arm,pk in (('default',{k:G[k][0].index(G[k][1]) for k in G}),('iid-matched',pick(0,T)),('dep-matched',pick(rho,T))):
        for k,i in pk.items():
            if i is None: rowsB.append((rho,arm,k,None,np.nan,np.nan,np.nan,np.nan)); continue
            q=A[(A.rho==rho)&(A.det==k)&(A.i==i)].iloc[0]; rowsB.append((rho,arm,k,G[k][0][i],q.fa,q.tdr,q.d,q.M1))
BB=pd.DataFrame(rowsB,columns=['rho','arm','det','thr','fa','tdr','delay_cens','M1']); BB.to_csv('pilot_B_rankings.csv',index=False)
for arm in ('default','iid-matched','dep-matched'):
    print('##',arm); q=BB[BB.arm==arm]
    for c in ('thr','fa','tdr','delay_cens','M1'): print(c); print(q.pivot(index='det',columns='rho',values=c).round(3).to_string())
base=BB[(BB.arm=='default')&(BB.rho==0)].set_index('det').M1
for rho in sorted(A.rho.unique()):
    for arm in ('default','iid-matched','dep-matched'):
        v=BB[(BB.arm==arm)&(BB.rho==rho)].set_index('det').M1.reindex(base.index); print(rho,arm,'tau vs default@rho=0',round(kendalltau(base,v,nan_policy='omit')[0],2))


# ==== recorded cell 6 ====


codeD=hdr+r'''
import numpy as np, json
from multiprocessing import Pool
from null_pilot import D,run,markov
W=%r
def f(a):
    s,l,n,p,rho,rep=a; rng=np.random.default_rng([77,rep,int(p*1e4)]); e=markov(n,p,rho,rng).tolist()
    return s,l,rep,{k:run(g(),e) for k,g in D.items()}
if __name__=='__main__':
    E=json.load(open(W+'real.json'))['E']; J=[]
    for s,l,e in E:
        x=np.array(e,float); z=x-x.mean(); r=float((z[:-1]*z[1:]).mean()/z.var())
        J+=[(s,l,len(x),float(x.mean()),r,i) for i in range(40)]
    with Pool(2) as p: json.dump(p.map(f,J,chunksize=4),open(W+'mk.json','w'))
'''%(W+'/.cache/')
open(W+'/.cache/mk_pilot.py','w').write(codeD)
r=subprocess.run([sys.executable,'mk_pilot.py'],capture_output=True,text=True,cwd=W+'/.cache'); print(r.stderr[-400:])
K=pd.DataFrame([dict(stream=a,learner=b,rep=c,**d) for a,b,c,d in json.load(open(W+'/.cache/mk.json'))])
rows=[]
for (s_,l_),gg in K.groupby(['stream','learner']):
    o=R[(R.stream==s_)&(R.learner==l_)&(R.kind=='orig')].iloc[0]
    for k in dets: rows.append(dict(stream=s_,learner=l_,det=k,orig=o[k],markov_mean=gg[k].mean(),p95=np.quantile(gg[k],.95),exceeds=o[k]>np.quantile(gg[k],.95)))
Y=pd.DataFrame(rows); Y.to_csv('pilot_C_markov_baseline.csv',index=False)
print(Y.groupby('stream')[['orig','markov_mean','exceeds']].agg({'orig':'sum','markov_mean':'sum','exceeds':['sum','count']})); print(Y.round(1).to_string())


# ==== recorded cell 7 ====

import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
_helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-lit-review/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
_helper = pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found")
LITREV_DIR = str(_helper.parent)
exec(_helper.read_text())
import json
qs={
 'A':'"drift detection" AND (autocorrelation OR autocorrelated OR "temporal dependence" OR "serial dependence" OR "temporally dependent")',
 'B':'"concept drift" AND ("false alarm rate" OR "false positive rate" OR "average run length") AND (benchmark OR comparison OR evaluation) AND detectors',
 'C':'"concept drift" AND (threshold OR hyperparameter) AND (calibration OR aligned OR tuning) AND detectors',
 'D':'"drift detectors" AND (bootstrap OR surrogate OR permutation) AND stream',
 'E':'("ADWIN" OR "Page-Hinkley" OR "HDDM") AND (autocorrelation OR dependence OR dependent) AND ("false alarms" OR "false positives")',
}
hits={}
for k,q in qs.items():
    try:
        r=search_openalex(q,n=100,filters='from_publication_date:2012-01-01')
        hits[k]=r; print(k,len(r))
    except Exception as e:
        print(k,'ERR',str(e)[:600]); break
try:
    c=expand_citations('10.1109/tkde.2022.3153349',n_backward=60,n_forward=100,forward_sort='publication_date:desc')
    print('Liu refs',len(c['references']),'citing',len(c['cited_by']))
    for x in c['references']: print('  R',x['year'],x['title'])
    hits['liu_refs']=c['references']; hits['liu_citing']=c['cited_by']
except Exception as e: print('ERR',str(e)[:600])
os.makedirs(os.environ.get('CS_WORKDIR','.')+'/.cache',exist_ok=True)
json.dump(hits,open(os.environ.get('CS_WORKDIR','.')+'/.cache/openalex_key_sweep.json','w'))
seen={}
for k,r in hits.items():
    if k=='liu_refs': continue
    for x in r: seen.setdefault(x['doi'] or x['title'],dict(x,q=[]))['q'].append(k)
print('unique',len(seen))
import re
pat=re.compile(r'drift|change.?point|change detect|stream|autocorrel|depend|false (alarm|positive)|monitor',re.I)
for d,x in seen.items():
    if pat.search(x['title'] or ''): print(x['year'],'|',(x['title'] or '')[:130],'|',d[:45],'|',''.join(q[0] for q in x['q']))


# ==== recorded cell 8 ====

core=re.compile(r'drift|change.?point|change detect|detect changes|data stream',re.I)
key=re.compile(r'depend|correlat|time.?series|false|alarm|evaluat|benchmark|compar|calibrat|threshold|bootstrap|surrogate|permutation|illusion|reliab|control|pitfall|rank|statistic|significan|markov|run length',re.I)
old=open('WORK/lit/refs_final.md').read().lower()
sel=[x for x in seen.values() if core.search(x['title'] or '') and key.search(x['title'])]
print(len(seen),sum(bool(core.search(x['title'] or '')) for x in seen.values()),len(sel))
for x in sorted(sel,key=lambda x:-(x['year'] or 0)):
    inref='*' if (x['doi'] or '~').lower() in old or (x['title'] or '~').lower()[:60] in old else ' '
    print(inref,x['year'],x['title'][:118],'|',(x['doi'] or '')[:40],'|',''.join(q[0] for q in x['q']))


# ==== recorded cell 9 ====

v=verify_dois(['10.5281/zenodo.18445587','10.1007/s10489-018-1254-7'],full=True)
for d,x in v.items(): print(d,{k:x.get(k) for k in('ok','title','year','journal','volume','issue','page','retracted','registry','error','author_names')})
kw=[x for k in 'ABCDE' for x in hits[k]]
print('keyed queries rows',len(kw),'unique',len({x['doi'] or x['title'] for x in kw}),'with citing',len(seen))

# ==== recorded cell 10 ====

import os,sys,textwrap,json,subprocess,time
C='WORK/.cache'
open(C+'/liu_pilot.py','w').write(textwrap.dedent('''
import sys; sys.path.insert(0,'WORK/.cache')
import numpy as np, json
from multiprocessing import Pool
from river import drift
from river.drift import binary
from null_pilot import markov
# (constructor, strict end, lenient end), searched on a log scale
G={'ADWIN':(lambda v:drift.ADWIN(delta=v),1e-3,10.),
 'PageHinkley':(lambda v:drift.PageHinkley(mode='up',threshold=v),100.,.5),
 'DDM':(lambda v:binary.DDM(drift_threshold=v,warning_threshold=v),10.,.5),
 'EDDM':(lambda v:binary.EDDM(alpha=max(v,.95),beta=v),.02,1.5),
 'HDDM_A':(lambda v:binary.HDDMA(drift_confidence=v,warning_confidence=max(v,.005)),1e-4,.9),
 'HDDM_W':(lambda v:binary.HDDMW(drift_confidence=v,warning_confidence=max(v,.005)),1e-4,.9)}
NV,NT=80,200
def stream(p0,p1,rho,seed):
    rng=np.random.default_rng(seed); n=NV+NT
    u=rng.random(n); fresh=rng.random(n); keep=u<rho; keep[0]=False
    # at the change point start from a fresh draw, so the new error rate applies at once
    keep[NV]=False if p1!=p0 else keep[NV]
    v=np.where(np.arange(n)<NV,fresh<p0,fresh<p1).astype(int)
    return v[np.maximum.accumulate(np.where(keep,0,np.arange(n)))].tolist()
def delay(det,v,xs):
    d=G[det][0](v)
    for x in xs[:NV]: d.update(x)
    for j,x in enumerate(xs[NV:],1):
        d.update(x)
        if d.drift_detected: return j,1
    return NT,0
def ddi(det,v,p0,p1,rho,R,tag):
    r=np.array([delay(det,v,stream(p0,p1,rho,[tag,int(100*rho),int(100*p1),i])) for i in range(R)],float)
    x=r[:,0]/NT
    return x.mean(),x.std()/R**.5,r[:,1].mean()
def align(a):
    det,w=a; s,l=np.log(G[det][1]),np.log(G[det][2])
    for _ in range(11):
        m=(s+l)/2
        if ddi(det,float(np.exp(m)),.15,.15,0,1000,71)[0]>w: s=m
        else: l=m
    return det,w,float(np.exp(s))
def ev(a):
    det,w,v,rho,p1=a
    return (det,w,v,rho,p1)+ddi(det,v,.15,p1,rho,2000,72)
if __name__=='__main__':
    with Pool(2) as p:
        A=p.map(align,[(d,w) for d in G for w in (.95,.99)],chunksize=1)
        E=p.map(ev,[(d,w,v,r,q) for d,w,v in A for r in (0,.3,.6,.8) for q in (.15,.35)],chunksize=1)
    json.dump([[float(y) if not isinstance(y,str) else y for y in e] for e in E],open(sys.argv[1],'w'))
'''))
t=time.time()
r=subprocess.run([sys.executable,C+'/liu_pilot.py',C+'/liu_out.json'],capture_output=True,text=True)
print(r.returncode,r.stderr[-1500:],round(time.time()-t))
import pandas as pd
df=pd.DataFrame(json.load(open(C+'/liu_out.json')),columns='detector omega threshold rho eps_after DDI DDI_se alarm_frac'.split())
df.to_csv('pilot_D_iid_alignment_under_dependence.csv',index=False)
for w in (.95,.99):
    for q in (.15,.35):
        s=df[(df.omega==w)&(df.eps_after==q)]
        print('omega',w,'error after',q); print(s.pivot(index='detector',columns='rho',values='DDI').round(3).to_string()); print(s.pivot(index='detector',columns='rho',values='alarm_frac').round(3).to_string())
print(df.DDI_se.max()); print(df[['detector','omega','threshold']].drop_duplicates().to_string())


# ==== recorded cell 11 ====

import pandas as pd, numpy as np, os, io
X='WORK/ext/'; C=os.environ.get('CS_WORKDIR','WORK')+'/.cache/e/d/'; os.makedirs(C,exist_ok=True)
def save(n,F,y,cap=None):
    F=pd.DataFrame(F).reset_index(drop=True).copy()
    for c in F.columns:
        if not pd.api.types.is_numeric_dtype(F[c]): F[c]=pd.factorize(F[c])[0]
    F=F.astype(float).fillna(F.median(numeric_only=True)); yy=pd.factorize(pd.Series(np.asarray(y)),sort=True)[0]
    F['y']=yy; 
    if cap: F=F.iloc[:cap]
    F.to_csv(C+n+'.csv',header=False,index=False); print(n,F.shape,'classes',F['y'].nunique(), 'majority %.2f'%F['y'].value_counts(normalize=True).max())
R=X+'driftDatasets/realWorld/'; S=X+'concept-drift-datasets-scikit-multiflow/real-world/'
e=pd.read_csv(R+'Elec2/elec2_data.dat',sep=r'\s+',header=None); l=pd.read_csv(R+'Elec2/elec2_label.dat',header=None)[0]; save('Electricity',e,l)
w=pd.read_csv(R+'weather/NEweather_data.csv',header=None); l=pd.read_csv(R+'weather/NEweather_class.csv',header=None)[0]; save('NOAA',w,l)
r=pd.read_csv(R+'rialto/rialto.data',sep=' ',header=None).dropna(axis=1,how='all'); l=pd.read_csv(R+'rialto/rialto.labels',header=None)[0]; save('Rialto',r,l)
print(os.listdir(S))
for n,f in [('Covtype','covtype'),('Airlines','airlines2'),('Poker','poker'),('Spam','spam'),('Outdoor','outdoorStream')]:
    p=[q for q in os.listdir(S) if q.lower().startswith(f.lower())and q.endswith('.csv')]
    d=pd.read_csv(S+p[0]); print(p,list(d.columns)[:4],list(d.columns)[-1]); save(n,d.iloc[:,:-1],d.iloc[:,-1])
def arff(f,cap=None):
    cols=[];rows=[]
    with open(f,errors='replace') as h:
        for s in h:
            if s.lower().startswith('@attribute'): cols.append(s.split()[1])
            elif s.lower().startswith('@data'): break
        for s in h:
            if s.strip() and s[0]!='%': rows.append(s)
            if cap and len(rows)>=cap: break
    return pd.read_csv(io.StringIO(''.join(rows)),header=None),cols
d,c=arff(X+'arf/GMSC.arff'); print(c); save('GMSC',d.iloc[:,:-1],d.iloc[:,-1])
d,c=arff(X+'arf/kdd99.arff',200000); print(d.iloc[:,-1].value_counts().head()); save('KDD99',d.iloc[:,:-1],d.iloc[:,-1])
d=pd.read_csv(X+'THU-Concept-Drift-Datasets-v1.0/Datasets_in_CADM+/Jiaolong_DSMS_V2.csv'); print(list(d.columns)[-2:], d.iloc[:,-1].value_counts().to_dict()); save('Jiaolong',d.iloc[:,:-1],d.iloc[:,-1])

# ==== recorded cell 12 ====

cd WORK/.cache/e; unset JAVA_TOOL_OPTIONS _JAVA_OPTIONS; mkdir -p o; ls d
java -Xmx4g -cp moa.jar:. E e3 d/Electricity.csv Electricity PBO 50 2500 0 100000 o/e3_Electricity_A.csv
java -Xmx4g -cp moa.jar:. E e3 d/NOAA.csv NOAA PBO 50 1500 0 100000 o/e3_NOAA_A.csv
wc -l o/*

# ==== recorded cell 13 ====

import numpy as np, os, json, pandas as pd
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq
E='WORK/.cache/e/'; os.makedirs(E+'s1',exist_ok=True); os.makedirs(E+'s2',exist_ok=True)
xg,wg=np.polynomial.legendre.leggauss(40)
def bincorr(r,p):   # correlation of 1(Z>z) for latent correlation r (Plackett integral)
    r=np.atleast_1d(np.clip(r,-.999999,.999999)); z=norm.isf(p); th=np.arcsin(r); t=(xg+1)/2*th[:,None]
    return (np.exp(-z*z/(1+np.sin(t)))*wg).sum(1)*th/2/(2*np.pi)/(p*(1-p))
M=1000;k=np.arange(1,M); w=2*(1-k/M)
def lat(form,a): return a**k if form=='AR' else .5*(np.abs(k+1.)**(2*a)-2*np.abs(k*1.)**(2*a)+np.abs(k-1.)**(2*a))
def kap(form,a,p): return 1+(w*(a**k if form=='MK' else bincorr(lat(form,a),p))).sum()
def solve(form,K,p): return brentq(lambda a:kap(form,a,p)-K, .5 if form=='LM' else 1e-9, .995)
def gen(form,a,P,R,rng):   # P: (n,) error-rate path; returns R x n uint8
    n=len(P)
    if form=='MK' or form=='ID':
        a=0. if form=='ID' else a; fresh=(rng.random((R,n))<P); keep=rng.random((R,n))<a; keep[:,0]=False
        idx=np.where(keep,0,np.arange(n)); np.maximum.accumulate(idx,axis=1,out=idx); return np.take_along_axis(fresh,idx,1).astype(np.uint8)
    z=norm.isf(P); 
    if form=='AR':
        from scipy.signal import lfilter
        e=rng.standard_normal((R,n))*np.sqrt(1-a*a); e[:,0]/=np.sqrt(1-a*a); x=lfilter([1],[1,-a],e,axis=1)
    else:
        j=np.arange(n+1.); g=.5*((j+1)**(2*a)-2*j**(2*a)+np.abs(j-1)**(2*a)); c=np.r_[g,g[-2:0:-1]]; lam=np.clip(np.fft.fft(c).real,0,None); m=len(c); x=np.empty((R,n),np.float32)
        for i in range(0,R,2):
            q=np.fft.fft(np.sqrt(lam/m)*(rng.standard_normal(m)+1j*rng.standard_normal(m)))[:n]; x[i]=q.real
            if i+1<R: x[i+1]=q.imag
    return (x>z).astype(np.uint8)
par=[]; L1=open(E+'list1.txt','w')
# E1
for ip,p in enumerate([.05,.1,.2,.4]):
    for form in ['ID','MK','AR','LM']:
        for K in ([1] if form=='ID' else [2,4,9,19]):
            a=0. if form=='ID' else solve(form,K,p); rng=np.random.default_rng([11,ip,'ID MK AR LM'.split().index(form),K]); n=50000;R=200
            x=gen(form,a,np.full(n,p),R,rng); tag=f'{form}_p{p}_k{K}'; x.tofile(E+'s1/'+tag+'.bin'); L1.write(f's1/{tag}.bin {n} {tag}\n')
            bm=x.reshape(R,-1,M).mean(2); par.append(dict(exp='E1',tag=tag,form=form,p=p,kappa=K,par=a,r1=float(0 if form=='ID' else (a if form=='MK' else bincorr(lat(form,a)[:1],p)[0])),pobs=x.mean(),kobs=M*bm.var()/(p*(1-p))))
L1.close()
# E2: calib 10000 + pre 10000 + 6 post segments of 2000 that branch from the same history
nc,n0,H=10000,10000,2000; L2=open(E+'list2.txt','w')
for ip,p in enumerate([.1,.2]):
    for form in ['ID','MK','AR','LM']:
        for K in ([1] if form=='ID' else [2,4,9,19]):
            a=0. if form=='ID' else solve(form,K,p); R=100; s=[21,ip,'ID MK AR LM'.split().index(form),K]; post=[]
            for d in [.25,.5,1.]:
                for wd in [0,1000]:
                    t=np.arange(H); P=np.r_[np.full(nc+n0,p), p*(1+d*(np.minimum(1,(t+1)/wd) if wd else 1))*np.ones(H)]
                    x=gen(form,a,P,R,np.random.default_rng(s)); 
                    if not post: base=x[:,:nc+n0]
                    assert (x[:,:nc+n0]==base).all(); post.append(x[:,nc+n0:])
            tag=f'{form}_p{p}_k{K}'; X=np.concatenate([base]+post,1); X.tofile(E+'s2/'+tag+'.bin'); L2.write(f's2/{tag}.bin 6 {tag}\n'); par.append(dict(exp='E2',tag=tag,form=form,p=p,kappa=K,par=a,pobs=base.mean(),post=X[:,-1000:].mean()))
L2.close(); d=pd.DataFrame(par); d.to_csv(E+'params.csv',index=False); print(d.round(3).to_string())

# ==== recorded cell 14 ====

cd WORK/.cache/e; unset JAVA_TOOL_OPTIONS _JAVA_OPTIONS; bash run1.sh 2>&1 | tee run1.log

# ==== recorded cell 15 ====

import pandas as pd, numpy as np, glob, os
E='WORK/.cache/e/'; PUBD='WORK/ext/experiments-drift_evaluation/assets/results/real/'
MD=dict(Electricity=2500,NOAA=1500,Rialto=2500,Covtype=2500,RialtoT=2500,CovtypeT=2500); TY={1:'x_exceed_skip',2:'x_permutations',3:'y_prior_skip',4:'y_swaps'}
def load(f):
    d=pd.read_csv(f); d['al']=[np.fromstring(s,sep=' ',dtype=int) if isinstance(s,str) else np.array([int(s)]) if s==s else np.array([],int) for s in d.alarms]; return d
def score(d):
    H=d.data.map(MD).values; tp=[];fp=[];dl=[]
    for a,o,h in zip(d['al'],d.onset,H):
        k=(a>=o)&(a<=o+h); tp.append(k.sum()); fp.append((~k).sum()); dl.append(a[k][0]-o if k.any() else np.nan)
    d['tp']=tp;d['fp']=fp;d['dl']=dl;d['hit']=d.tp>0;return d
def f1(g): 
    tp,fp,fn=g.tp.sum(),g.fp.sum(),(~g.hit).sum(); return pd.Series(dict(F1=2*tp/(2*tp+fp+fn) if tp else 0.,rec=g.hit.mean(),fp=g.fp.mean()))
print(pd.read_csv(PUBD+'Electricity,y_swaps,ABRUPT,hypertuned,results.csv').head(3).to_string()); 
def pub(ds,t,m):
    r=pd.read_csv(PUBD+f'{ds},{TY[t]},{m},hypertuned,results.csv',index_col=0); return r
def compare(ds,m):
    d=score(load(E+f'o/e3_{ds}_{m[0]}.csv')); d=d[(d.order=='P')&d.arm.isin(['pubcorrect','puberror'])]
    s=d.groupby(['type','det','arm']).apply(f1,include_groups=False)['F1'].unstack('arm').reset_index(); s['ds']=ds;s['mode']=m; return s
res=pd.concat([compare(a,b) for a in ['Electricity','NOAA'] for b in ['ABRUPT']]); print(res.pivot_table(index=['ds','type'],columns='det',values='pubcorrect').round(2).to_string()); print(res.pivot_table(index=['ds','type'],columns='det',values='puberror').round(2).to_string())
for ds in ['Electricity','NOAA']:
    for t in TY: 
        r=pub(ds,t,'ABRUPT'); print(ds,t, r.iloc[:,:].round(2).to_string() if t==1 and ds=='Electricity' else '')

# ==== recorded cell 16 ====

import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
E='WORK/.cache/e/'
a=pd.read_csv(E+'o/e1.csv'); P=pd.read_csv(E+'params.csv'); P=P[P.exp=='E1'][['tag','form','p','kappa','r1']]
a=a.merge(P,left_on='cond',right_on='tag'); a['r']=a.alarms/5.   # per 10,000
t=a.pivot_table(index=['p','form','kappa'],columns='det',values='r'); print(t.round(2).to_string())
import sys
try:
    import statsmodels; print('sm',statsmodels.__version__)
except Exception as e: print(e)

# ==== recorded cell 17 ====

from scipy.stats import spearmanr, kendalltau
NM={'EWMAChart':'EWMA','GeometricMovingAverage':'GMA','HDDMAverage':'HDDM-A','HDDMWeighted':'HDDM-W','PageHinkley':'PH'}
res=pd.concat([compare(a,b) for a in ['Electricity','NOAA','Rialto','Covtype'] for b in ['ABRUPT','GRADUAL'] if os.path.exists(E+f'o/e3_{a}_{b[0]}.csv') and sum(1 for _ in open(E+f'o/e3_{a}_{b[0]}.csv'))>10000])
res['pub']=[pub(r.ds,r.type,r['mode']).rename(index=NM).loc[r.det,'f1'] for r in res.itertuples(index=False) for r in [r._asdict() if 0 else pd.Series(r._asdict())]] if 0 else [pub(d,t,m).rename(index=NM).loc[x,'f1'] for d,t,m,x in zip(res.ds,res.type,res['mode'],res.det)]
print(len(res)); g=res.groupby(['mode','det'])[['pub','pubcorrect','puberror']].mean(); print(g.round(3).to_string())
for c in ['pubcorrect','puberror']: print(c,'MAD',(res[c]-res['pub']).abs().mean().round(3),'r',np.corrcoef(res[c],res['pub'])[0,1].round(3), 'tau of mean ranks', {m:round(kendalltau(g.loc[m,c],g.loc[m,'pub'])[0],2) for m in g.index.levels[0]})
print(res.assign(e=(res.pubcorrect-res['pub']).abs()).groupby('det').e.mean().round(3).to_dict())

# ==== recorded cell 18 ====

from scipy.stats import kendalltau, rankdata
Dn=['ADWIN','CUSUM','DDM','GMA','HDDM-A','HDDM-W','PH','RDDM','SEED','STEPD']
def get(ds):
    f=[load(E+f'o/e3_{ds}_A.csv')]+([load(E+f'o/e3_{ds}T_A.csv')] if os.path.exists(E+f'o/e3_{ds}T_A.csv') else []); d=score(pd.concat(f,ignore_index=True)); d['data']=ds; return d
e3={ds:get(ds) for ds in ['Electricity','NOAA','Rialto','Covtype']}
def sc(g,ds,H=None):   # one row per detector; composite, F1, FAR, TDR. pre-onset and post-window alarms are false
    H=MD[ds]; out={}
    for x,h in g.groupby('det'):
        tdr=h.hit.mean(); ap=h.hit.sum()/(h.hit.sum()+h.fp.sum()) if h.hit.sum() else 0; mtd=h.dl.mean() if h.hit.any() else H
        n=(h.n-(h.n*.45).astype(int)).sum(); out[x]=dict(M=tdr*ap*(1-mtd/H),F1=f1(h)['F1'],FAR=h.fp.sum()/n*1e4,TDR=tdr,thr=h.thr.median())
    return pd.DataFrame(out).T
rows=[]
for ds,d in e3.items():
    for o in 'PBO':
        for arm in ['A','B','C','pubcorrect','puberror']:
            g=d[(d.order==o)&(d.arm==arm)]
            for t in [0,1,2,3,4]:
                q=g if t==0 else g[g.type==t]; s=sc(q,ds); s['ds']=ds;s['order']=o;s['arm']=arm;s['type']=t; rows.append(s.rename_axis('det').reset_index())
S=pd.concat(rows,ignore_index=True)
A=S[S.type==0]
for m in ['FAR','TDR','M']: print(m); print(A[A.arm.isin(list('ABC'))].pivot_table(index=['ds','order','arm'],columns='det',values=m)[Dn].round(3 if m=='M' else 2).to_string())

# ==== recorded cell 19 ====

import numpy as np
from scipy.stats import norm
E='WORK/.cache/e/'; nc,n0,H,V,R=10000,10000,2000,6,100
L={k:[] for k in ['blk','nc5000','nc2500','con']}
for tag in ['ID_p0.2_k1','MK_p0.2_k4','MK_p0.2_k9','LM_p0.2_k9']:
    x=np.fromfile(E+f's2/{tag}.bin',np.uint8).reshape(R,-1)
    if tag[0]!='I': L['blk'].append(f's2/{tag}.bin 6 {tag}')
    for c in [5000,2500]:
        x[:,nc-c:].tofile(E+f's2/{tag}_nc{c}.bin'); L[f'nc{c}'].append(f's2/{tag}_nc{c}.bin 6 {tag}')
    # contaminated calibration: last 2000 of the window replaced by that stream's own post-change errors, size +25% / +100%
    for v,nm in [(0,'25'),(4,'100')]:
        y=x.copy(); s=nc+n0+v*H; y[:,nc-H:nc]=x[:,s:s+H]; y.tofile(E+f's2/{tag}_con{nm}.bin'); L['con'].append(f's2/{tag}_con{nm}.bin 6 {tag}_con{nm}')
for k,v in L.items(): open(E+f'l_{k}.txt','w').write('\n'.join(v)+'\n')
open(E+'run2.sh','w').write('''while pgrep -f run1.sh >/dev/null; do sleep 5; done
J="java -Xmx5g -cp moa.jar:. E"; set -x
java -Xmx5g -cp moa.jar:. F e3 d/Electricity.csv Electricity P 50 2500 0 100000 o/f_Electricity.csv
java -Xmx5g -cp moa.jar:. F e3 d/NOAA.csv NOAA P 50 1500 0 100000 o/f_NOAA.csv
for s in Electricity NOAA Rialto Covtype Airlines Poker GMSC KDD99 Jiaolong Spam Outdoor; do $J e4 d/$s.csv $s 100000 400 o/e4_$s.csv; done
$J e2 l_blk.txt o/e2_blk.csv 10000 10000 2000 1 25,100,400,1600 30
$J e2 l_nc5000.txt o/e2_nc5000.csv 5000 10000 2000 1 - 60
$J e2 l_nc2500.txt o/e2_nc2500.csv 2500 10000 2000 1 - 120
$J e2 l_con.txt o/e2_con.csv 10000 10000 2000 1 - 30
$J e2 l_blk.txt o/e2_t5.csv 10000 10000 2000 5 - 30
''')

# ==== recorded cell 20 ====

cd WORK/.cache/e; unset JAVA_TOOL_OPTIONS _JAVA_OPTIONS; bash run2.sh 2>&1 | tee run2.log

# ==== recorded cell 21 ====

import numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata
D2=[x for x in Dn if x!='GMA']
def cube(ds,arm,o,dets):   # arrays trial x type x det of hit, fp, dl
    d=e3[ds]; g=d[(d.order==o)&(d.arm==arm)].set_index(['trial','type','det']); 
    f=lambda c:g[c].unstack('det')[dets].values.reshape(50,4,len(dets)).astype(float)
    return f('hit'),f('fp'),f('dl'),f('tp')
def M_(c,ix,H):
    h,fp,dl,tp=[z[ix].reshape(-1,z.shape[2]) for z in c]; H_=h.sum(0); td=h.mean(0); ap=np.where(H_>0,H_/np.maximum(H_+fp.sum(0),1),0); mt=np.where(H_>0,np.nansum(dl,0)/np.maximum(H_,1),H); return td*ap*(1-mt/H)
def F_(c,ix,H):
    h,fp,dl,tp=[z[ix].reshape(-1,z.shape[2]) for z in c]; t=tp.sum(0); return 2*t/(2*t+fp.sum(0)+(1-h).sum(0))
rng=np.random.default_rng(5); out=[]; B=2000; DS=['Electricity','NOAA','Rialto','Covtype']
for arm in 'ABC':
    dets=D2 if arm=='A' else Dn
    C={(ds,o):cube(ds,arm,o,dets) for ds in DS for o in 'PBO'}
    for nm,fn in [('M',M_),('F1',F_)]:
        full=np.arange(50)
        def avg(o,ixs): return np.mean([rankdata(-fn(C[ds,o],ixs[ds],MD[ds])) for ds in DS],0)
        for ds in DS+['mean rank']:
            for a,b in [('P','B'),('P','O')]:
                def T(i1,i2): return kendalltau(avg(a,i1),avg(b,i2))[0] if ds=='mean rank' else kendalltau(fn(C[ds,a],i1[ds],MD[ds]),fn(C[ds,b],i2[ds],MD[ds]))[0]
                fx={d:full for d in DS}; bs=[T(*(2*[{d:rng.integers(0,50,50) for d in DS}])) for _ in range(B)]
                sp=[]
                for _ in range(300):
                    p={d:rng.permutation(50) for d in DS}; i1={d:p[d][:25] for d in DS}; i2={d:p[d][25:] for d in DS}
                    sp.append(kendalltau(avg('P',i1),avg('P',i2))[0] if ds=='mean rank' else kendalltau(fn(C[ds,'P'],i1[ds],MD[ds]),fn(C[ds,'P'],i2[ds],MD[ds]))[0])
                out.append(dict(arm=arm,score=nm,ds=ds,pair=a+b,tau=T(fx,fx),lo=np.nanpercentile(bs,2.5),hi=np.nanpercentile(bs,97.5),split_half=np.nanmean(sp)))
tau3=pd.DataFrame(out); print(tau3[tau3.score=='M'].round(2).to_string()); print(tau3[(tau3.score=='F1')&(tau3.ds=='mean rank')].round(2).to_string())

# ==== recorded cell 22 ====

from scipy import stats
RES='WORK/results/'
W=a[a.det!='GMA']; 
g=a.groupby(['p','form','kappa','det']).r.agg(['mean','sem']).reset_index(); g['lo']=g['mean']-1.96*g['sem'];g['hi']=g['mean']+1.96*g['sem']
out=g.rename(columns={'mean':'FAR_per_10k','sem':'SE'}); out.to_csv('E1_false_alarm_rates.csv',index=False)
print('max rel SE where FAR>=1:',(g[g['mean']>=1]['sem']/g[g['mean']>=1]['mean']).max())
# H1 heterogeneity: Hotelling test that the change from kappa 1 to 4 is equal across detectors (independent samples, shared sequences within condition)
dets=[d for d in sorted(a.det.unique()) if d!='GMA']
def mat(p,f,k): return a[(a.p==p)&(a.form==f)&(a.kappa==k)].pivot(index='rep',columns='det',values='r')[dets].values
for p in [.05,.1,.2,.4]:
    X,Y=mat(p,'MK',4),mat(p,'ID',1); C_=np.eye(len(dets))[:-1]-np.eye(len(dets))[1:]; dlt=C_@(X.mean(0)-Y.mean(0)); V=C_@(np.cov(X.T)/200+np.cov(Y.T)/200)@C_.T; q=len(dlt); W2=dlt@np.linalg.pinv(V)@dlt; print(p,'Wald chi2',round(W2),'df',q, 'p<',stats.chi2.sf(W2,q))
# monotone in kappa?
pv=g.pivot_table(index=['p','det','form'],columns='kappa',values='mean')
idr=g[g.form=='ID'].set_index(['p','det'])['mean']
nm=[];
for (p,d,f),r in pv.drop('ID',level=2).iterrows():
    v=[idr[p,d]]+list(r[[2,4,9,19]]); nm.append((p,d,f,all(np.diff(v)>=-1e-9),v[-1]>v[0]))
nm=pd.DataFrame(nm,columns=['p','det','form','mono','up']); print(nm[nm.det!='GMA'].groupby('det')[['mono','up']].sum().T.to_string(), 'of 12')
# H2: ratios between forms at equal kappa
q=g.pivot_table(index=['p','kappa','det'],columns='form',values='mean').drop(columns='ID').dropna(); q=q[(q.max(axis=1)>=1)&(q.index.get_level_values('det')!='GMA')]
for x,y in [('MK','AR'),('MK','LM')]: r=q[x]/q[y]; print(x,y,r.describe(percentiles=[.1,.5,.9]).round(2).to_dict()); print((r.groupby('det').median()).round(1).to_dict())
# does r1 order alarms better than kappa? spearman within p
c=a.groupby(['p','form','kappa','r1','det']).r.mean().reset_index(); z=[(d,p,stats.spearmanr(h.r1,h.r)[0],stats.spearmanr(h.kappa,h.r)[0]) for (d,p),h in c[c.det!='GMA'].groupby(['det','p'])]
z=pd.DataFrame(z,columns=['det','p','rho_r1','rho_kappa']); print(z.groupby('det')[['rho_r1','rho_kappa']].mean().round(2).T.to_string())
try:
    from river import drift; from river.drift import binary as bn
    RV={'ADWIN':lambda:drift.ADWIN(delta=.002),'DDM':lambda:bn.DDM(warm_start=30,warning_threshold=2,drift_threshold=3),'EDDM':lambda:bn.EDDM(),'HDDM-A':lambda:bn.HDDM_A(drift_confidence=.001,two_sided_test=True),'HDDM-W':lambda:bn.HDDM_W(drift_confidence=.001,lambda_val=.05,two_sided_test=True),'PH':lambda:drift.PageHinkley(min_instances=30,delta=.005,threshold=50,alpha=.9999,mode='up')}
    rr=[]
    for tag in ['ID_p0.2_k1','MK_p0.2_k4','LM_p0.2_k4']:
        X=np.fromfile(E+f's1/{tag}.bin',np.uint8).reshape(200,-1)[:40]; 
        for n,f in RV.items():
            c=0
            for x in X:
                d=f()
                for v in x.tolist(): 
                    d.update(v); c+=d.drift_detected
            m=a[(a.cond==tag)&(a.det==n)&(a.rep<40)].alarms.sum(); rr.append((tag,n,c/200,m/200))
    xc=pd.DataFrame(rr,columns=['cond','det','River','MOA']); xc.to_csv('E1_library_crosscheck.csv',index=False); print(xc.to_string())
except ImportError as e: print(e)

# ==== recorded cell 23 ====

from scipy import stats
a=pd.read_csv(E+'o/e1.csv'); P_=pd.read_csv(E+'params.csv'); P_=P_[P_.exp=='E1'][['tag','form','p','kappa','r1']]
a=a.merge(P_,left_on='cond',right_on='tag'); a['r']=a.alarms/5.; e1=a
g=e1.groupby(['p','form','kappa','det']).r.agg(['mean','sem']).reset_index(); g['lo']=g['mean']-1.96*g['sem'];g['hi']=g['mean']+1.96*g['sem']
g.rename(columns={'mean':'FAR_per_10k','sem':'SE'}).to_csv('E1_false_alarm_rates.csv',index=False)
print('max rel SE where FAR>=1:',(g[g['mean']>=1]['sem']/g[g['mean']>=1]['mean']).max())
dets=[d for d in sorted(e1.det.unique()) if d!='GMA']
def mat(p,f,k): return e1[(e1.p==p)&(e1.form==f)&(e1.kappa==k)].pivot(index='rep',columns='det',values='r')[dets].values
for p in [.05,.1,.2,.4]:
    X,Y=mat(p,'MK',4),mat(p,'ID',1); C_=np.eye(len(dets))[:-1]-np.eye(len(dets))[1:]; dlt=C_@(X.mean(0)-Y.mean(0)); V=C_@(np.cov(X.T)/200+np.cov(Y.T)/200)@C_.T; W2=dlt@np.linalg.pinv(V)@dlt; print(p,'Wald chi2',round(W2),'df',len(dlt),stats.chi2.sf(W2,len(dlt)))
pv=g.pivot_table(index=['p','det','form'],columns='kappa',values='mean'); idr=g[g.form=='ID'].set_index(['p','det'])['mean']; nm=[]
for (p,d,f),r in pv.drop('ID',level=2).iterrows():
    v=[idr[p,d]]+list(r[[2,4,9,19]]); nm.append((p,d,f,all(np.diff(v)>=-1e-9),v[-1]>v[0]))
nm=pd.DataFrame(nm,columns=['p','det','form','mono','up']); print(nm[nm.det!='GMA'].groupby('det')[['mono','up']].sum().T.to_string(),'of 12')
q=g.pivot_table(index=['p','kappa','det'],columns='form',values='mean').drop(columns='ID').dropna(); q=q[(q.max(axis=1)>=1)&(q.index.get_level_values('det')!='GMA')]
for x,y in [('MK','AR'),('MK','LM')]: r=q[x]/q[y]; print(x,y,len(r),r.describe(percentiles=[.1,.5,.9]).round(2).to_dict()); print((r.groupby('det').median()).round(1).to_dict())
c=e1.groupby(['p','form','kappa','r1','det']).r.mean().reset_index(); z=pd.DataFrame([(d,p,stats.spearmanr(h.r1,h.r)[0],stats.spearmanr(h.kappa,h.r)[0]) for (d,p),h in c[c.det!='GMA'].groupby(['det','p'])],columns=['det','p','rho_r1','rho_kappa']); print(z.groupby('det')[['rho_r1','rho_kappa']].mean().round(2).T.to_string())
from river import drift; from river.drift import binary as bn
RV={'ADWIN':lambda:drift.ADWIN(delta=.002),'DDM':lambda:bn.DDM(warm_start=30,warning_threshold=2,drift_threshold=3),'EDDM':lambda:bn.EDDM(),'HDDM-A':lambda:bn.HDDM_A(drift_confidence=.001,two_sided_test=True),'HDDM-W':lambda:bn.HDDM_W(drift_confidence=.001,lambda_val=.05,two_sided_test=True),'PH':lambda:drift.PageHinkley(min_instances=30,delta=.005,threshold=50,alpha=.9999,mode='up')}
rr=[]
for tag in ['ID_p0.2_k1','MK_p0.2_k4','LM_p0.2_k4']:
    X=np.fromfile(E+f's1/{tag}.bin',np.uint8).reshape(200,-1)[:40]
    for n,f in RV.items():
        k=0
        for x in X:
            d=f()
            for v in x.tolist(): d.update(v); k+=d.drift_detected
        rr.append((tag,n,k/200,e1[(e1.cond==tag)&(e1.det==n)&(e1.rep<40)].alarms.sum()/200))
xc=pd.DataFrame(rr,columns=['cond','det','River','MOA']); xc.to_csv('E1_library_crosscheck.csv',index=False); print(xc.to_string())

# ==== recorded cell 24 ====

from river.drift import binary as bn; print([x for x in dir(bn) if 'D' in x])
DET=['ADWIN','CUSUM','DDM','GMA','HDDM-A','HDDM-W','PH','RDDM','SEED','STEPD']; HI=dict(ADWIN=1e-60,CUSUM=3000,DDM=40,GMA=.9,PH=3000,RDDM=40,SEED=1e-60,STEPD=1e-15); HI['HDDM-A']=1e-100;HI['HDDM-W']=1e-60
def rd2(f):
    d=pd.read_csv(E+'o/'+f); d['hit']=d.delay>0; s=d.det.map(HI); inc=d.det.isin(['CUSUM','DDM','GMA','PH','RDDM']); d['unreach']=(d.arm!='A')&np.where(inc,d.thr>s*1.0001,d.thr<s*.9999); return d
e2=rd2('e2.csv')
def cub(d,arm,dets,var=range(6)):   # cond -> arrays rep x variant x det ; fa is per stream (shared by variants)
    o={}
    for c,h in d[d.arm==arm].groupby('cond'):
        u=h.set_index(['rep','variant','det']); f=lambda k:u[k].unstack('det')[dets].values.reshape(-1,6,len(dets)).astype(float)
        o[c]=(f('hit'),f('fa'),f('delay'))
    return o
def comp(c,ix,H=2000,var=slice(None)):
    h,fa,dl=[z[ix][:,var] for z in c]; n=h.shape[0]*h.shape[1]; H_=h.sum((0,1)); td=H_/n; ap=np.where(H_>0,H_/np.maximum(H_+fa.sum((0,1)),1),0); mt=np.where(H_>0,(dl*h).sum((0,1))/np.maximum(H_,1),H); return td*ap*(1-mt/H)
C2={arm:cub(e2,arm,DET) for arm in 'ABC'}
conds=sorted(C2['A'],key=lambda s:(s.split('_')[1],['ID','MK','AR','LM'].index(s[:2]),int(s.split('_k')[1])))
T=e2[e2.variant==0].groupby(['cond','arm','det']).fa.mean().unstack('det')[DET]
D_=e2.groupby(['cond','arm','det']).hit.mean().unstack('det')[DET]
for nme,t in [('FAR per 10k',T),('detection rate',D_)]:
    print(nme); print(t.loc[[c for c in conds if 'p0.2' in c]].round(2).to_string())
print('unreachable share'); print(e2[(e2.variant==0)&(e2.arm!='A')].groupby(['cond','arm','det']).unreach.mean().unstack('det')[DET].loc[lambda t:t.sum(axis=1)>0].round(2).to_string())
print('summary: median |log2(FAR/target)| and range over detectors'); ss=T.stack().reset_index(name='far'); ss['p']=ss.cond.str.split('_').str[1]; print(ss.groupby(['cond','arm']).far.agg(['min','median','max']).unstack('arm').loc[conds].round(2).to_string())

# ==== recorded cell 25 ====

i9=[i for i,d in enumerate(DET) if d!='GMA']; dep=[c for c in conds if c[:2]!='ID']; rng=np.random.default_rng(8); kt=lambda x,y:kendalltau(x,y)[0]
idc=lambda c:'ID_'+c.split('_')[1]+'_k1'
def allt(ix):  # ix: cond-> resample
    S={(arm,c):comp(C2[arm][c],ix[c]) for arm in 'ABC' for c in conds}; o={}
    for c in dep:
        o[c,'A vs C']=kt(S['A',c][i9],S['C',c][i9]); o[c,'A vs B']=kt(S['A',c][i9],S['B',c][i9]); o[c,'B vs C']=kt(S['B',c],S['C',c])
        for arm in 'ABC': 
            j=i9 if arm=='A' else slice(None); o[c,f'{arm}: indep vs dep']=kt(S[arm,idc(c)][j],S[arm,c][j])
        o[c,'indep C vs dep A']=kt(S['C',idc(c)][i9],S['A',c][i9])
    return pd.Series(o),S
f0={c:np.arange(100) for c in conds}; t0,S0=allt(f0)
bt=pd.DataFrame([allt({c:rng.integers(0,100,100) for c in conds})[0] for _ in range(1000)])
def ce(): 
    r=[]
    for _ in range(200):
        p={c:rng.permutation(100) for c in conds}; r.append({(arm,c):kt(*[comp(C2[arm][c],p[c][s])[i9 if arm=='A' else slice(None)] for s in (slice(0,50),slice(50,100))]) for arm in 'ABC' for c in conds})
    return pd.DataFrame(r).mean()
cei=ce(); print('split-half tau', cei.groupby(level=0).agg(['mean','min']).round(2).to_string())
R=pd.DataFrame(dict(tau=t0,lo=bt.quantile(.025),hi=bt.quantile(.975))); R.index.names=['cond','cmp']; R=R.reset_index(); R.to_csv('E2_rank_agreement.csv',index=False)
for k,h in R.groupby('cmp'):
    m=bt[[(c,k) for c in dep]].mean(axis=1); print(k,'mean tau %.2f [%.2f, %.2f]'%(h.tau.mean(),m.quantile(.025),m.quantile(.975)),'range %.2f..%.2f'%(h.tau.min(),h.tau.max()),'CI wholly above .8:',(h.lo>.8).sum(),'CI wholly below .8:',(h.hi<.8).sum(),'of',len(h))
    z=h.assign(form=h.cond.str[:2],k=h.cond.str.split('_k').str[1].astype(int)); print('   by form',z.groupby('form').tau.mean().round(2).to_dict(),'by kappa',z.groupby('k').tau.mean().round(2).to_dict())
sh=pd.DataFrame({(arm,c):S0[arm,c] for arm in 'ABC' for c in conds},index=DET).T; print(sh.loc[[(x,c) for c in conds if 'p0.2' in c and c[:2]!='AR' for x in 'ABC']].round(3).to_string())
b=sh.idxmax(axis=1).unstack(0).loc[conds]; print(b.to_string())
sh.to_csv('E2_scores.csv')
reg=[]
for c in dep:
    w=sh.loc[('A',idc(c))].idxmax(); wc=sh.loc[('C',c)]; reg.append((c,w,wc[w],wc.idxmax(),wc.max()))
reg=pd.DataFrame(reg); reg['loss']=1-reg[2]/reg[4]; print('relative loss in Arm C score if picking default winner on independent:',reg.loss.describe().round(2).to_dict())

# ==== recorded cell 26 ====

import inspect; print(inspect.signature(bn.HDDMA),inspect.signature(bn.HDDMW),inspect.signature(bn.EDDM))
RV={'ADWIN':lambda:drift.ADWIN(delta=.002),'DDM':lambda:bn.DDM(warm_start=30,warning_threshold=2,drift_threshold=3),'EDDM':lambda:bn.EDDM(),'HDDM-A':lambda:bn.HDDMA(drift_confidence=.001,two_sided_test=True),'HDDM-W':lambda:bn.HDDMW(drift_confidence=.001,lambda_val=.05,two_sided_test=True),'PH':lambda:drift.PageHinkley(min_instances=30,delta=.005,threshold=50,alpha=.9999,mode='up')}
rr=[]
for tag in ['ID_p0.2_k1','MK_p0.2_k4','LM_p0.2_k4']:
    X=np.fromfile(E+f's1/{tag}.bin',np.uint8).reshape(200,-1)[:40]
    for n,f in RV.items():
        k=0
        for x in X:
            d=f()
            for v in x.tolist(): d.update(v); k+=d.drift_detected
        rr.append((tag,n,k/200,e1[(e1.cond==tag)&(e1.det==n)&(e1.rep<40)].alarms.sum()/200))
xc=pd.DataFrame(rr,columns=['cond','det','River','MOA']); xc.to_csv('E1_library_crosscheck.csv',index=False); print(xc.to_string())

# ==== recorded cell 27 ====

print(pd.read_csv('E1_library_crosscheck.csv').to_string())
res=pd.concat([compare(x,b) for x in ['Electricity','NOAA','Rialto','Covtype'] for b in ['ABRUPT','GRADUAL']])
res['published']=[pub(d,t,m).rename(index=NM).loc[x,'f1'] for d,t,m,x in zip(res.ds,res.type,res['mode'],res.det)]
res.to_csv('E3_reproduction_F1.csv',index=False); print(len(res)); g3=res.groupby(['mode','det'])[['published','pubcorrect','puberror']].mean()
rk=g3.groupby(level=0).rank(ascending=False); print(pd.concat([g3.round(2),rk],axis=1).to_string())
rng=np.random.default_rng(3); cells=res[['ds','type']].drop_duplicates().values
for m in ['ABRUPT','GRADUAL']:
    w=res[res['mode']==m].set_index(['ds','type','det']); A_={c:w[c].unstack('det').values for c in ['published','pubcorrect','puberror']}
    # mean ranks over 16 dataset x drift cells, bootstrap over cells
    from scipy.stats import rankdata
    R_={c:np.apply_along_axis(lambda v:rankdata(-v),1,v) for c,v in A_.items()}
    for c in ['pubcorrect','puberror']:
        f=lambda ix:kendalltau(R_[c][ix].mean(0),R_['published'][ix].mean(0))[0]; b=[f(rng.integers(0,16,16)) for _ in range(2000)]
        print(m,c,'tau vs published ranks %.2f [%.2f,%.2f]'%(f(np.arange(16)),*np.percentile(b,[2.5,97.5])),'MAD %.3f r %.3f'%(np.abs(A_[c]-A_['published']).mean(),np.corrcoef(A_[c].ravel(),A_['published'].ravel())[0,1]))
print('by type, mean F1'); print(res.groupby(['type'])[['published','pubcorrect','puberror']].mean().round(3))
for ds in ['Electricity','NOAA']:
    d=load(E+f'o/f_{ds}.csv'); d=score(d); d=d[d.det.isin(['HDDM-W','HDDM-W2'])&(d.arm=='pubcorrect')]; s=d.groupby(['type','det']).apply(f1,include_groups=False).F1.unstack(); s['published']=[pub(ds,t,'ABRUPT').loc['HDDMWeighted','f1'] for t in s.index]; print(ds); print(s.round(3).to_string())

# ==== recorded cell 28 ====

cd WORK/.cache/e; unset JAVA_TOOL_OPTIONS _JAVA_OPTIONS; bash run3.sh 2>&1 | tee run3.log

# ==== recorded cell 29 ====

import os,glob; os.makedirs(E+'m',exist_ok=True)
for f in glob.glob(E+'oh/*.csv'):
    b=os.path.basename(f)
    if not os.path.exists(E+'o/'+b) or b=='e2_t5.csv' or b=='e2_con.csv': continue
    x=pd.read_csv(E+'o/'+b); y=pd.read_csv(f); n=(x.det=='HDDM-W').sum(); assert n==len(y),(b,n,len(y))
    pd.concat([x[x.det!='HDDM-W'],y]).to_csv(E+'m/'+b,index=False)
def load(f):
    d=pd.read_csv(f.replace('/o/','/m/') if '/f_' not in f else f,dtype={'alarms':str}); d['al']=[np.array(s.split(),int) if isinstance(s,str) else np.array([],int) for s in d.alarms]; return d
e1=pd.read_csv(E+'m/e1.csv').merge(P_,left_on='cond',right_on='tag'); e1['r']=e1.alarms/5.
g=e1.groupby(['p','form','kappa','det']).r.agg(['mean','sem']).reset_index(); g['lo']=g['mean']-1.96*g['sem'];g['hi']=g['mean']+1.96*g['sem']
g.rename(columns={'mean':'FAR_per_10k','sem':'SE'}).to_csv('E1_false_alarm_rates.csv',index=False)
print('E1 HDDM-W'); print(g[(g.det=='HDDM-W')].pivot_table(index=['p','form'],columns='kappa',values='mean').round(2).to_string())
t=g[g.p==.2].copy(); t['s']=t.apply(lambda r:'%.2f [%.2f, %.2f]'%(r['mean'],max(0,r.lo),r.hi),axis=1); t['c']=t.form+t.kappa.astype(str); print(t[t.c.isin(['ID1','MK4','AR4','LM4','MK9'])].pivot(index='det',columns='c',values='s').to_string())
print('max rel SE FAR>=1',(g[g['mean']>=1]['sem']/g[g['mean']>=1]['mean']).max())
for p in [.05,.1,.2,.4]:
    X,Y=mat(p,'MK',4),mat(p,'ID',1); C_=np.eye(len(dets))[:-1]-np.eye(len(dets))[1:]; dl=C_@(X.mean(0)-Y.mean(0)); V=C_@(np.cov(X.T)/200+np.cov(Y.T)/200)@C_.T; W2=dl@np.linalg.pinv(V)@dl; print(p,'Wald',round(W2),'df',len(dl))
q=g.pivot_table(index=['p','kappa','det'],columns='form',values='mean').drop(columns='ID').dropna(); q=q[(q.max(axis=1)>=1)&(q.index.get_level_values('det')!='GMA')]
for x,y in [('MK','AR'),('MK','LM')]: r=q[x]/q[y]; print(x,y,len(r),r.describe(percentiles=[.1,.5,.9]).round(2).to_dict(), r.groupby('det').median().round(1).to_dict())
pv=g.pivot_table(index=['p','det','form'],columns='kappa',values='mean'); idr=g[g.form=='ID'].set_index(['p','det'])['mean']
print('kappa19 above kappa1 in all?',all(r[19]>idr[p,d] for (p,d,f),r in pv.drop('ID',level=2).iterrows() if d!='GMA'))
nm=pd.Series({(p,d,f):all(np.diff([idr[p,d]]+list(r[[2,4,9,19]]))>=-1e-9) for (p,d,f),r in pv.drop('ID',level=2).iterrows()}); print(nm.groupby(level=1).sum().to_dict(),'monotone of 12')
xc=pd.read_csv('E1_library_crosscheck.csv'); xc['MOA']=[e1[(e1.cond==c)&(e1.det==d)&(e1.rep<40)].alarms.sum()/200 for c,d in zip(xc.cond,xc.det)]; xc.to_csv('E1_library_crosscheck.csv',index=False); print(xc.pivot(index='det',columns='cond').round(2).to_string())
# E3
res=pd.concat([compare(x,b) for x in ['Electricity','NOAA','Rialto','Covtype'] for b in ['ABRUPT','GRADUAL']])
res['published']=[pub(d,t,m).rename(index=NM).loc[x,'f1'] for d,t,m,x in zip(res.ds,res.type,res['mode'],res.det)]
res.to_csv('E3_reproduction_F1.csv',index=False); g3=res.groupby(['mode','det'])[['published','pubcorrect','puberror']].mean(); print(pd.concat([g3.round(3),g3.groupby(level=0).rank(ascending=False).astype(int)],axis=1).to_string())
rng=np.random.default_rng(3)
for m in ['ABRUPT','GRADUAL']:
    w=res[res['mode']==m].set_index(['ds','type','det']); A_={c:w[c].unstack('det').values for c in ['published','pubcorrect','puberror']}; R_={c:np.apply_along_axis(lambda v:rankdata(-v),1,v) for c,v in A_.items()}
    for c in ['pubcorrect','puberror']:
        f=lambda ix:kendalltau(A_[c][ix].mean(0),A_['published'][ix].mean(0))[0]; b=[f(rng.integers(0,16,16)) for _ in range(2000)]
        print(m,c,'tau of mean F1 vs published %.2f [%.2f,%.2f]'%(f(np.arange(16)),*np.percentile(b,[2.5,97.5])),'MAD %.3f r %.3f'%(np.abs(A_[c]-A_['published']).mean(),np.corrcoef(A_[c].ravel(),A_['published'].ravel())[0,1]))
print('all cells MAD %.3f r %.3f max %.2f'%((res.pubcorrect-res.published).abs().mean(),res.pubcorrect.corr(res.published),(res.pubcorrect-res.published).abs().max()), 'HDDM-W MAD',(res.pubcorrect-res.published).abs()[res.det=='HDDM-W'].mean().round(3)); print('error coding MAD %.3f r %.3f'%((res.puberror-res.published).abs().mean(),res.puberror.corr(res.published)))

# ==== recorded cell 30 ====

def rd2(f):
    d=pd.read_csv(E+'m/'+f); d['hit']=d.delay>0; s=d.det.map(HI); inc=d.det.isin(['CUSUM','DDM','GMA','PH','RDDM']); d['unreach']=(d.arm!='A')&np.where(inc,d.thr>s*1.0001,d.thr<s*.9999); return d
e2=rd2('e2.csv'); C2={arm:cub(e2,arm,DET) for arm in 'ABC'}; rng=np.random.default_rng(8)
t0,S0=allt(f0); bt=pd.DataFrame([allt({c:rng.integers(0,100,100) for c in conds})[0] for _ in range(1000)]); cei=ce()
print('split-half mean', {k:round(cei[[(k,c) for c in conds]].mean(),2) for k in 'ABC'}, {k:round(cei[[(k,c) for c in conds]].min(),2) for k in 'ABC'})
R=pd.DataFrame(dict(tau=t0,lo=bt.quantile(.025),hi=bt.quantile(.975))); R.index.names=['cond','cmp']; R=R.reset_index(); R.to_csv('E2_rank_agreement.csv',index=False)
for k,h in R.groupby('cmp'):
    m=bt[[(c,k) for c in dep]].mean(axis=1); z=h.assign(form=h.cond.str[:2],k=h.cond.str.split('_k').str[1].astype(int)); print(k,'mean tau %.2f [%.2f, %.2f]'%(h.tau.mean(),m.quantile(.025),m.quantile(.975)),'range %.2f..%.2f'%(h.tau.min(),h.tau.max()),'above .8:',(h.lo>.8).sum(),'below .8:',(h.hi<.8).sum(),'of',len(h),z.groupby('form').tau.mean().round(2).to_dict(),z.groupby('k').tau.mean().round(2).to_dict())
sh=pd.DataFrame({(arm,c):S0[arm,c] for arm in 'ABC' for c in conds},index=DET).T; sh.index.names=['arm','condition']; sh.to_csv('E2_scores.csv'); b=sh.idxmax(axis=1).unstack(0); print(b.apply(pd.Series.value_counts).to_string()); print(sh.loc[[(x,c) for c in ['ID_p0.2_k1','MK_p0.2_k4','LM_p0.2_k4'] for x in 'ABC']].round(3).to_string())
T=e2[e2.variant==0].groupby(['cond','arm','det']).fa.mean().unstack('det')[DET]; D_=e2.groupby(['cond','arm','det']).hit.mean().unstack('det')[DET]
far=T.stack().reset_index(name='FAR'); far['TDR']=[D_.loc[(c,a_),d] for c,a_,d in zip(far.cond,far.arm,far.det)]; far['unreachable']=[e2q for e2q in e2[e2.variant==0].groupby(['cond','arm','det']).unreach.mean().unstack('det')[DET].stack()]; far.to_csv('E2_false_alarms_detection.csv',index=False)
x=far[far.cond.isin(dep)]; 
for a_ in 'BC': y=x[x.arm==a_]; print(a_,'all det: median %.2f min %.2f max %.2f'%(y.FAR.median(),y.FAR.min(),y.FAR.max()),'excl STEPD: max %.2f'%y[y.det!='STEPD'].FAR.max(),'within .5-2:',((y.FAR>=.5)&(y.FAR<=2)).sum(),'of',len(y)); print('  by form',y.groupby(y.cond.str[:2]).FAR.median().round(2).to_dict())
print(T.loc[[c for c in conds if c in('MK_p0.2_k4','LM_p0.2_k4')]].round(2).to_string()); print(D_.loc[['ID_p0.2_k1','MK_p0.2_k4','LM_p0.2_k4']].round(2).to_string())
fl=x[x.arm.isin(['A','C'])].pivot_table(index=['cond','det'],columns='arm',values='TDR').drop(index='GMA',level=1); print('TDR A->C mean',fl.mean().round(2).to_dict()); print(fl.groupby('det').mean().round(2).T.to_string())
# regret with CI
def regret(S): 
    o=[]
    for c in dep: w=np.argmax(S['A',idc(c)][:]); wc=S['C',c]; o.append(1-wc[w]/wc.max())
    return np.mean(o),np.median(o)
print('default winner',{c:DET[np.argmax(S0['A',c])] for c in conds if c[:2]=='ID'},'mean/median loss',np.round(regret(S0),2)); rb=[regret(allt({c:rng.integers(0,100,100) for c in conds})[1])[0] for _ in range(300)]; print('boot',np.percentile(rb,[2.5,97.5]).round(2))

# ==== recorded cell 31 ====

SRC=['Electricity','NOAA','Rialto','Airlines','KDD99','Jiaolong','Covtype','Poker','GMSC','Spam','Outdoor']; MAIN=['Electricity','NOAA','Rialto','Airlines','KDD99','Jiaolong']
e4=pd.concat([pd.read_csv(E+f'm/e4_{s}.csv') for s in SRC]); 
obs=e4[e4.base=='obs'].set_index(['data','learner','det']).alarms; null=e4[e4.base!='obs']
G=null.groupby(['data','learner','det','base']).alarms; T4=G.agg(med='median',q95=lambda v:np.quantile(v,.95)).reset_index(); T4['obs']=[obs[k] for k in zip(T4.data,T4.learner,T4.det)]
pvv=null.join(obs.rename('o'),on=['data','learner','det']); T4=T4.merge((pvv.alarms>=pvv.o).groupby([pvv.data,pvv.learner,pvv.det,pvv.base]).sum().rename('ge').reset_index(),on=['data','learner','det','base']); T4['pval']=(T4.ge+1)/401
meta=e4.groupby(['data','learner'])[['n','k']].first(); 
for (d_,l_) in meta.index:
    x=np.fromfile(E+f'o/e4_{d_}.csv.{l_}.err',np.uint8).astype(float); z=x-x.mean(); meta.loc[(d_,l_),['err','r1','r50']]=[x.mean(),(z[1:]*z[:-1]).mean()/z.var() if z.var()>0 else 0,(z[50:]*z[:-50]).mean()/z.var() if z.var()>0 else 0]; bm=x[:len(x)//1000*1000].reshape(-1,1000).mean(1); meta.loc[(d_,l_),'k1000']=1000*bm.var()/(x.mean()*(1-x.mean()))
meta.to_csv('E4_error_sequences.csv'); print(meta.round(3).unstack('learner')[['n','k','err','r1','k1000']].loc[SRC].to_string())
U=T4[(T4.det!='GMA')].copy()
def bh(p): p=np.asarray(p); o=np.argsort(p); q=p[o]*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; r=np.empty_like(q); r[o]=q; return r
U['main']=U.data.isin(MAIN); U['q']=np.nan
for (m,b),i in U.groupby(['main','base']).groups.items(): U.loc[i,'q']=bh(U.loc[i,'pval'])
U['sig']=U.q<.05; U['share']=np.where(U.obs>0,np.minimum(1,U.med/U.obs.clip(lower=1)),np.nan); U.to_csv('E4_audit.csv',index=False)
for m in [True,False]:
    h=U[U.main==m]; print('MAIN' if m else 'OTHER','cells',len(h)//5,'cells with obs>0',(h[h.base=='perm1'].obs>0).sum()); print(h.groupby('base').agg(sig=('sig','sum'),median_share=('share','median'),below=('obs',lambda o:(o<h.loc[o.index,'med']).sum())).to_string())
    print((h.groupby(['data','base']).sig.sum().unstack('base')).to_string()); print(h.groupby(['det','base']).sig.sum().unstack('base').to_string())
h=U[(U.main)]; print('total alarms: observed vs median baseline'); tt=h.groupby(['data','base'])[['obs','med']].sum(); print((tt.med/tt.obs).unstack('base').round(2).to_string())
cnt=U[U.main].pivot_table(index=['data','learner','det'],columns='base',values='sig'); print('excess over all block lengths and markov',(cnt[['perm50','perm200','perm1000','markov']].all(axis=1)).sum(),'over full shuffle but not over any of perm200/markov',((cnt.perm1>0)&(cnt.perm200==0)&(cnt.markov==0)).sum())
hl=U[U.main].groupby(['learner','base']).sig.sum().unstack('base'); print(hl)

# ==== recorded cell 32 ====

e3={ds:get(ds) for ds in ['Electricity','NOAA','Rialto','Covtype']}; rows=[]
for ds,d in e3.items():
    for o in 'PBO':
        for arm in 'ABC':
            q=d[(d.order==o)&(d.arm==arm)]; pre=q.assign(fpre=[((a_<o_)).sum() for a_,o_ in zip(q['al'],q.onset)],npre=q.onset-(q.n*.45).astype(int)); s=sc(q,ds); s['FAR_pre']=pre.groupby('det').fpre.sum()/pre.groupby('det').npre.sum()*1e4; s['ds']=ds;s['order']=o;s['arm']=arm; rows.append(s.rename_axis('det').reset_index())
S3=pd.concat(rows); S3.to_csv('E3_scores.csv',index=False); print(S3.groupby(['order','arm'])[['FAR','FAR_pre','TDR']].median().round(2).to_string()); print(S3.pivot_table(index=['ds','order','arm'],values='FAR',aggfunc=['min','median','max']).round(2).to_string())
rng=np.random.default_rng(5); out=[]; DS=list(e3)
for arm in 'ABC':
    dd=[x for x in DET if x!='GMA'] if arm=='A' else DET; C={(ds,o):cube(ds,arm,o,dd) for ds in DS for o in 'PBO'}; full=np.arange(50)
    def avg(o,ix,fn): return np.mean([rankdata(-fn(C[ds,o],ix[ds],MD[ds])) for ds in DS],0)
    for nm,fn in [('M',M_),('F1',F_)]:
        for a,b in [('P','B'),('P','O')]:
            fx={d:full for d in DS}; T=lambda i:kendalltau(avg(a,i,fn),avg(b,i,fn))[0]; per=lambda i:[kendalltau(fn(C[ds,a],i[ds],MD[ds]),fn(C[ds,b],i[ds],MD[ds]))[0] for ds in DS]
            bs=[(T(i),np.mean(per(i))) for i in ({d:rng.integers(0,50,50) for d in DS} for _ in range(1000))]
            sp=[]
            for _ in range(200):
                p={d:rng.permutation(50) for d in DS}; i1={d:p[d][:25] for d in DS}; i2={d:p[d][25:] for d in DS}; sp.append((kendalltau(avg('P',i1,fn),avg('P',i2,fn))[0],np.mean([kendalltau(fn(C[ds,'P'],i1[ds],MD[ds]),fn(C[ds,'P'],i2[ds],MD[ds]))[0] for ds in DS])))
            bs=np.array(bs); out.append(dict(arm=arm,score=nm,pair=a+b,tau_meanrank=T(fx),lo=np.percentile(bs[:,0],2.5),hi=np.percentile(bs[:,0],97.5),split=np.mean(sp,0)[0],tau_avg=np.mean(per(fx)),lo2=np.percentile(bs[:,1],2.5),hi2=np.percentile(bs[:,1],97.5),split2=np.mean(sp,0)[1],per=np.round(per(fx),2)))
    if arm in'ABC': print(arm,{o:dict(zip(dd,avg(o,{d:full for d in DS},M_).round(1))) for o in 'PBO'})
tau3=pd.DataFrame(out); tau3.to_csv('E3_rank_agreement.csv',index=False); print(tau3.round(2).to_string())
# sensitivity
def farT(d): d=d[d.variant==0]; return d.groupby(['cond','arm','det']).fa.mean()
def summ(d,nm):
    f=farT(d).unstack('det'); t=d.groupby(['cond','arm','det']).hit.mean().unstack('det'); r=pd.DataFrame(dict(med=f.median(axis=1),lo=f.min(axis=1),hi=f.drop(columns='STEPD').max(axis=1),TDR=t.mean(axis=1))); r['set']=nm; return r
ss=[summ(e2[e2.cond.isin(['ID_p0.2_k1','MK_p0.2_k4','MK_p0.2_k9','LM_p0.2_k9'])],'main')]+[summ(rd2(f),f) for f in ['e2_blk.csv','e2_nc5000.csv','e2_nc2500.csv']]
for b in ['e2_con.csv','e2_t5.csv']:
    if b=='e2_t5.csv' and open(E+'run2.log').read().count('e2 ')<5: print('t5 pending'); continue
    x=pd.read_csv(E+'o/'+b); y=pd.read_csv(E+'oh/'+b); n=(x.det=='HDDM-W').sum(); print(b,n,len(y)); assert n==len(y); pd.concat([x[x.det!='HDDM-W'],y]).to_csv(E+'m/'+b,index=False); ss.append(summ(rd2(b),b))
ss=pd.concat(ss).reset_index(); ss.to_csv('E2_sensitivity.csv',index=False); print(ss[ss.arm!='A'].round(2).to_string())
print('auto block length', e2[(e2.variant==0)&(e2.arm=='C')&(e2.det=='ADWIN')].groupby('cond').block.describe()[['25%','50%','75%']].loc[conds].T.to_string())

# ==== recorded cell 33 ====

T4=G.agg(med='median',q95=lambda v:np.quantile(v,.95)).reset_index(); T4['obs']=[obs[k] for k in zip(T4.data,T4.learner,T4.det)]
pvv=null.join(obs.rename('o'),on=['data','learner','det']); T4=T4.merge((pvv.alarms>=pvv.o).groupby([pvv.data,pvv.learner,pvv.det,pvv.base]).sum().rename('nge').reset_index(),on=['data','learner','det','base']); T4['pval']=(T4.nge+1)/401
meta=e4.groupby(['data','learner'])[['n','k']].first()
for (d_,l_) in meta.index:
    x=np.fromfile(E+f'o/e4_{d_}.csv.{l_}.err',np.uint8).astype(float); z=x-x.mean(); v=z.var(); bm=x[:len(x)//1000*1000].reshape(-1,1000).mean(1); meta.loc[(d_,l_),['err','r1','k1000']]=[x.mean(),(z[1:]*z[:-1]).mean()/v if v>0 else 0,1000*bm.var()/v if v>0 else 0]
meta.to_csv('E4_error_sequences.csv'); print(meta.round(3).unstack('learner').loc[SRC].to_string())
U=T4[(T4.det!='GMA')].copy()
def bh(p): p=np.asarray(p); o=np.argsort(p); q=p[o]*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; r=np.empty_like(q); r[o]=q; return r
U['main']=U.data.isin(MAIN); U['q']=np.nan
for (m,b),i in U.groupby(['main','base']).groups.items(): U.loc[i,'q']=bh(U.loc[i,'pval'])
U['sig']=U.q<.05; U.to_csv('E4_audit.csv',index=False)
for m in [True,False]:
    h=U[U.main==m]; print('MAIN' if m else 'OTHER','cells',len(h)//5,'with obs>0',(h[h.base=='perm1'].obs>0).sum()); print(h.groupby('base').agg(sig=('sig','sum')).T.to_string()); print('obs below baseline median',(h.obs<h.med).groupby(h.base).sum().to_dict())
    print((h.groupby(['data','base']).sig.sum().unstack('base')).to_string()); print(h.groupby(['det','base']).sig.sum().unstack('base').to_string()); tt=h.groupby(['data','base'])[['obs','med']].sum(); print((tt.med/tt.obs).unstack('base').round(2).to_string())
cnt=U[U.main].pivot_table(index=['data','learner','det'],columns='base',values='sig'); print('excess over every dependent baseline',(cnt[['perm50','perm200','perm1000','markov']].all(axis=1)).sum(),'over shuffle only (not perm200, not markov)',((cnt.perm1>0)&(cnt.perm200==0)&(cnt.markov==0)).sum())
print(U[U.main].groupby(['learner','base']).sig.sum().unstack('base'))

# ==== recorded cell 34 ====

h=U[U.main].copy(); h['ex']=h.obs>h.q95; h['minp']=h.nge==0
print(h.groupby('base')[['ex','minp']].sum().T.to_string()); print((h.pval<=.05).groupby(h.base).sum().to_dict(),'expected by chance',198*.05)
print(h[(h.base.isin(['perm50','perm200','perm1000']))&(h.pval<=.05)].groupby(['base','data']).size().unstack(0).to_string())
z=h[(h.base.isin(['perm50','perm200','perm1000']))&h.minp][['data','learner','det','base','obs','med','q95','q']]; print(z.to_string())
ex=h.pivot_table(index=['data','learner','det'],columns='base',values='ex'); print('exceeds all dependent baselines uncorrected',ex[['perm50','perm200','perm1000','markov']].all(axis=1).sum(), ex.index[ex[['perm50','perm200','perm1000','markov']].all(axis=1)].tolist()); print('exceeds none of dependent',(~ex[['perm50','perm200','perm1000','markov']].astype(bool).any(axis=1)).sum())
tot=h.groupby(['learner','data','base'])[['obs','med']].sum(); tot['ratio']=tot.med/tot.obs; rr_=tot.ratio.unstack('base'); print('per stream-learner median/range of baseline share'); print(rr_.describe().loc[['min','50%','max']].round(2).to_string())
dd=[x for x in DET if x!='GMA']
for o in 'PBO':
    CA={ds:cube(ds,'A',o,dd) for ds in DS}; CC={ds:cube(ds,'C',o,dd) for ds in DS}
    f=lambda i:(np.mean([kendalltau(M_(CA[d],i[d],MD[d]),M_(CC[d],i[d],MD[d]))[0] for d in DS]), kendalltau(*[np.mean([rankdata(-M_(C_[d],i[d],MD[d])) for d in DS],0) for C_ in (CA,CC)])[0])
    b=np.array([f({d:rng.integers(0,50,50) for d in DS}) for _ in range(1000)]); print(o,'A vs C: avg tau %.2f, mean-rank tau %.2f'%f({d:np.arange(50) for d in DS}),np.percentile(b,[2.5,97.5],axis=0).round(2).T.tolist())
# published-style ranks, full table of mean rank on E3 for manuscript
print(tau3[['arm','score','pair','per']].to_string() if 'tau3' in globals() else '')

# ==== recorded cell 35 ====

cd WORK/.cache/e; unset JAVA_TOOL_OPTIONS _JAVA_OPTIONS; mkdir -p ox hx
sed 's/for(int b=0;b<6;b++)for(int r0=0;r0<(b==0?1:S);r0++)/for(int b:new int[]{0,2,3})for(int r0=0;r0<(b==0?1:S);r0++)/' h/E.java > hx/E.java; javac -cp moa.jar -d hx hx/E.java 2>&1 | grep -A3 error
for q in "NOAA HDDM-A" "NOAA SEED" "Rialto ADWIN" "Airlines ADWIN"; do set -- $q; java -Xmx5g -Donly=$2 -cp moa.jar:hx E e4 d/$1.csv $1 100000 10000 ox/$1_$2.csv; done

# ==== recorded cell 36 ====

ss=[summ(e2[e2.cond.isin(['ID_p0.2_k1','MK_p0.2_k4','MK_p0.2_k9','LM_p0.2_k9'])],'main')]+[summ(rd2(f),f) for f in ['e2_blk.csv','e2_nc5000.csv','e2_nc2500.csv']]
for b in ['e2_con.csv','e2_t5.csv']:
    x=pd.read_csv(E+'o/'+b); y=pd.read_csv(E+'oh/'+b); assert (x.det=='HDDM-W').sum()==len(y); pd.concat([x[x.det!='HDDM-W'],y]).to_csv(E+'m/'+b,index=False); ss.append(summ(rd2(b),b))
ss=pd.concat(ss).reset_index(); ss.to_csv('E2_sensitivity.csv',index=False); print(ss[ss.arm!='A'].round(2).to_string())
bl=e2[(e2.variant==0)&(e2.arm=='C')&(e2.det=='ADWIN')].groupby('cond').block.median().loc[conds]; print(bl.to_dict())
# max excluding STEPD at block levels; rank agreement between auto and fixed blocks
d=rd2('e2_blk.csv'); 
for c in d.cond.unique():
    S={}
    for a_ in ['C','C25','C100','C400','C1600']:
        q=cub(d[d.cond==c],a_,DET)[c]; S[a_]=comp(q,np.arange(100))
    print(c,{a_:round(kendalltau(S['C'],S[a_])[0],2) for a_ in S})
print('thresholds (median) A vs C at MK k4'); print(e2[(e2.variant==0)&e2.cond.isin(['ID_p0.2_k1','MK_p0.2_k4','MK_p0.2_k9'])].groupby(['cond','arm','det']).thr.median().unstack('det')[DET].to_string())
z=e2[(e2.variant==0)&(e2.arm=='C')&e2.det.isin(['DDM','RDDM'])]; print('share of matched DDM/RDDM thresholds above MOA limit 5:', z[z.cond.isin(dep)].assign(o=z.thr>5).groupby('det').o.mean().round(2).to_dict())

# ==== recorded cell 37 ====

import os
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded"); apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7))
# ---- Fig 3
t=g[(g.p==.2)&(g.det!='GMA')].copy(); t['c']=t.form+t.kappa.astype(str); w=t.pivot(index='det',columns='c',values='mean'); order=w.MK4.sort_values().index; fl=.01
fig,ax=plt.subplots(figsize=(5.2,3.7)); y=np.arange(len(order))
for c,lab,mk,col,fc in [('ID1','Independent','o','#444444','white'),('LM4','Long memory','D','#0072B2','#0072B2'),('AR4','Autoregressive','^','#E69F00','#E69F00'),('MK4','Markov','o','#D55E00','#D55E00')]:
    v=w.loc[order,c].clip(lower=fl); ax.scatter(v,y+{'MK4':.12,'AR4':-.12}.get(c,0),marker=mk,s=26,facecolor=fc,edgecolor=col,label=lab+(' (variance ratio 4)' if c!='ID1' else ''),zorder=3)
for i,d_ in enumerate(order): ax.plot([max(fl,w.loc[d_,'ID1']),w.loc[d_,'MK4']],[i,i],color='#cccccc',lw=1,zorder=1)
ax.set_xscale('log'); ax.set_xlim(.007,250); ax.set_xticks([.01,.1,1,10,100]); ax.set_xticklabels(['≤0.01','0.1','1','10','100']); ax.set_yticks(y); ax.set_yticklabels(order); ax.set_ylim(-.6,len(order)-.4); ax.set_xlabel('False alarms per 10,000 instances, default threshold'); ax.legend(loc='upper center',bbox_to_anchor=(.45,-.17),ncol=2)
# Shows: fig3_null_inflation.png: Dot plot; false alarms per 10,000 (log) across, 11 detectors up; independent, Markov, autoregressive and long-memory errors. HDDM-A goes from 0.06 to 54.36 under Markov errors but 2.29 under long memory.
# Methods: fig3_null_inflation.png
# 1. 200 drift-free sequences of 50,000 errors per condition, error rate 0.2.
# 2. The three dependent forms share one variance ratio at 1,000 instances (4); independent errors have ratio 1.
# 3. Each detector ran once per sequence at its default threshold; points are means over sequences.
# 4. Rates at or below 0.01 are drawn at 0.01; GMA is left out because it raised no alarm at its default threshold.
fig.savefig('fig3_null_inflation.png'); check_figure(fig,'fig3_null_inflation.png',final_width_in=5.2,min_pt=7); plt.close(fig)
# ---- Fig 4
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.1),gridspec_kw=dict(wspace=.32)); r_=np.random.default_rng(0)
COL={'A':'#777777','B':'#E69F00','C':'#0072B2'}; NA={'A':'A: default','B':'B: shuffle-matched','C':'C: block-matched'}; MKK={'A':'s','B':'^','C':'o'}
for i,a_ in enumerate('ABC'):
    v=x_.FAR if 0 else far[far.cond.isin(dep)&(far.arm==a_)&((far.det!='GMA')|(a_!='A'))].FAR.clip(lower=.02); a1.scatter(i+r_.uniform(-.22,.22,len(v)),v,s=7,color=COL[a_],alpha=.45,marker=MKK[a_],lw=0); a1.plot([i-.3,i+.3],[v.median()]*2,color='k',lw=2)
a1.axhline(1,color='#009E73',ls='--',lw=1); a1.text(2.42,1.1,'target',color='#00694D',fontsize=7,ha='right',va='bottom') if 0 else None
a1.set_yscale('log'); a1.set_yticks([.1,1,10,100]); a1.set_yticklabels(['0.1','1 (target)','10','100']); a1.set_xticks(range(3)); a1.set_xticklabels(['A\ndefault','B\nshuffle-\nmatched','C\nblock-\nmatched']); a1.set_ylabel('False alarms per 10,000'); a1.set_ylim(.015,250)
for a_ in 'ABC':
    h=R[R.cmp==f'{a_}: indep vs dep']; k_=h.cond.str.split('_k').str[1].astype(int); m=h.groupby(k_).tau.mean(); a2.plot(range(4),m.values,color=COL[a_],marker=MKK[a_],label=NA[a_]); a2.plot([3.35,3.75],[cei[[(a_,c) for c in conds]].mean()]*2,color=COL[a_],lw=2.2)
a2.text(3.55,1.0,'same-data\nceiling',fontsize=7,ha='center',va='bottom'); a2.set_xticks(range(4)); a2.set_xticklabels([2,4,9,19]); a2.set_xlim(-.2,3.95); a2.set_ylim(0,1.16); a2.set_yticks([0,.2,.4,.6,.8,1]); a2.set_xlabel('Variance ratio of the dependent errors'); a2.set_ylabel("Kendall's τ with independent ranking"); a2.legend(loc='upper left',bbox_to_anchor=(0,.99),fontsize=7)
panel_letter(a1,'a'); panel_letter(a2,'b')
# Shows: fig4_matching_and_ranks.png: (a) strip plot of false alarms per 10,000 by arm, medians 13.57 for B and 1.38 for C against a target of 1; (b) line plot of Kendall's tau with the independent ranking by variance ratio, three arms.
# Methods: fig4_matching_and_ranks.png
# 1. 100 simulated streams in each of 24 dependent conditions; thresholds set on the first 10,000 errors, false alarms counted on the next 10,000.
# 2. Panel a: one point per detector and condition, bar at the median, dashed line at the target; GMA left out of arm A because it raises no alarm at its default.
# 3. Panel b: composite score per detector over six kinds of change, then Kendall's tau between the ranking on independent and on dependent streams, averaged over three dependence forms and two error rates.
# 4. Short bars: mean tau between rankings from two random halves of the same streams, the highest agreement to expect.
fig.savefig('fig4_matching_and_ranks.png'); check_figure(fig,'fig4_matching_and_ranks.png',final_width_in=7.2,min_pt=7); plt.close(fig)
# ---- Fig 5
fig,ax=plt.subplots(figsize=(5.2,3.6)); w=g3.loc['ABRUPT'].sort_values('published'); y=np.arange(len(w))
for i,(d_,r) in enumerate(w.iterrows()): ax.plot([r.pubcorrect,r.puberror],[i,i],color='#cccccc',lw=1,zorder=1)
ax.scatter(w.published,y,marker='|',s=110,color='k',lw=1.6,label='Published',zorder=4); ax.scatter(w.pubcorrect,y,marker='o',s=26,facecolor='white',edgecolor='#0072B2',label='Our rerun, input 1 = correct',zorder=3); ax.scatter(w.puberror,y,marker='^',s=28,color='#D55E00',label='Our rerun, input 1 = error',zorder=2)
ax.set_yticks(y); ax.set_yticklabels(w.index); ax.set_xlim(0,.52); ax.set_ylim(-.6,len(w)-.4); ax.set_xlabel('Mean F1, abrupt drift'); ax.legend(loc='upper center',bbox_to_anchor=(.45,-.17),ncol=2)
# Shows: fig5_input_coding.png: Dot plot; mean F1 across, 11 detectors up; published, rerun with correct=1, rerun with error=1. EWMA goes from 0.020 to 0.305 and ADWIN from 0.246 to 0.469 when errors are passed in.
# Methods: fig5_input_coding.png
# 1. Published F1 taken from the benchmark's released result files for Electricity, NOAA, Rialto and Covertype.
# 2. Rerun: 50 trials for each dataset and each of four drift types, Hoeffding tree, the benchmark's tuned settings.
# 3. The same prediction sequences were passed to each detector twice, coded 1 for a correct prediction or 1 for an error.
# 4. Points are means over 16 combinations of dataset and drift type.
fig.savefig('fig5_input_coding.png'); check_figure(fig,'fig5_input_coding.png',final_width_in=5.2,min_pt=7); plt.close(fig)

# ==== recorded cell 38 ====

U2=U.copy(); chg=[]
for f in ['NOAA_HDDM-A','NOAA_SEED','Rialto_ADWIN','Airlines_ADWIN']:
    d=pd.read_csv(E+f'ox/{f}.csv'); o=d[d.base=='obs'].set_index('learner').alarms
    for (l,b),h_ in d[d.base!='obs'].groupby(['learner','base']):
        i=U2.index[(U2.data==f.split('_')[0])&(U2.det==f.split('_',1)[1])&(U2.learner==l)&(U2.base==b)]; assert len(i)==1 and U2.loc[i[0],'obs']==o[l]
        U2.loc[i,'pval']=((h_.alarms>=o[l]).sum()+1)/(len(h_)+1); chg.append((f,l,b,len(h_),float(U2.loc[i[0],'pval'])))
for (m,b),i in U2.groupby(['main','base']).groups.items(): U2.loc[i,'q']=bh(U2.loc[i,'pval'])
U2['sig']=U2.q<.05; U2['exceeds_q95']=U2.obs>U2.q95; U2.to_csv('E4_audit.csv',index=False); h=U2[U2.main]
print([c for c in chg if c[4]<.01]); print(h.groupby('base')[['sig','exceeds_q95']].sum().T.to_string()); print(h.groupby(['data','base']).sig.sum().unstack('base').to_string())
print(h[h.sig&h.base.isin(['perm50','perm200','perm1000'])][['data','learner','det','base','obs','med','q']].to_string())
print(h.groupby(['data','base'])[['obs','med']].sum().assign(r=lambda d:d.med/d.obs).r.unstack('base').round(2).to_string()); tt=h.groupby('base')[['obs','med']].sum(); print((tt.med/tt.obs).round(2).to_dict())
c=h.pivot_table(index=['data','learner','det'],columns='base',values='sig').astype(bool); print('sig vs shuffle',c.perm1.sum(),'of which not vs any block',(c.perm1&~c[['perm50','perm200','perm1000']].any(axis=1)).sum(),'nor markov',(c.perm1&~c[['perm50','perm200','perm1000','markov']].any(axis=1)).sum())
# E3 table
s=S3[S3.arm.isin(['B','C'])].groupby(['order','arm','det']).FAR.agg(['median','min','max']); print(S3.groupby(['order','arm']).FAR.agg(['median','min','max']).round(2).to_string())
mr=S3.assign(rank=S3.groupby(['ds','order','arm']).M.rank(ascending=False)).groupby(['det','arm','order'])['rank'].mean().unstack(['arm','order']).round(1); print(mr.to_string())
print('best detector by M'); print(S3.loc[S3.groupby(['ds','order','arm']).M.idxmax()].pivot(index='ds',columns=['arm','order'],values='det').to_string())
print(rd2('e2_blk.csv').groupby('arm').thr.count())

# ==== recorded cell 39 ====

z=S3[S3.arm.isin(['A','B','C'])].groupby(['det','arm','order']).FAR.median().unstack(['arm','order']).round(2); print(z.to_string())
print(tau3[tau3.score=='M'][['arm','pair','tau_meanrank','lo','hi','split','tau_avg','lo2','hi2','split2']].round(2).to_string())
print(S3[(S3.arm=='A')].groupby(['order'])['TDR'].median(), S3[(S3.arm!='A')].groupby(['order','arm'])['TDR'].mean().round(2))
t=far[far.cond.isin(dep)].groupby(['det','arm']).agg(FAR=('FAR','median'),TDR=('TDR','mean')).unstack('arm').round(2); print(t.to_string())
rk=sh.T.rank(ascending=False).T; rk.index.names=['arm','cond']; m=rk.reset_index(); m['dep']=m.cond.isin(dep); print(m.groupby(['arm','dep'])[DET].mean().round(1).T.to_string())
print(far[(far.arm=='C')&far.cond.isin(dep)&(far.FAR>2)].groupby('det').size().to_dict(), far[(far.arm=='C')&far.cond.isin(dep)].assign(f=lambda d:d.cond.str[:2]).query("FAR>2").groupby('f').size().to_dict())

# ==== recorded cell 40 ====

cd WORK/results; cp /tmp/T.java ../.cache/e/T.java; java -cp ../.cache/e/moa.jar:/tmp T 2>/dev/null | grep -E '^#|input' | tee E3_input_coding_step_test.txt; cp ../.cache/e/h/E.java experiment_engine_E1_to_E4.java; cp ../.cache/e/run1.sh run_main.sh; cp ../.cache/e/run2.sh run_sensitivity.sh; ls

# ==== recorded cell 41 ====

C=WORK/.cache/e; cd WORK/results/; java -cp $C/moa.jar:/tmp T 2>/dev/null | grep -E '^#|input' | tee E3_input_coding_step_test.txt; cp $C/h/E.java experiment_engine_E1_to_E4.java; cat $C/run1.sh > run_main.sh;  cat $C/run2.sh > run_sensitivity.sh; cat $C/run3.sh > run_hddmw_isolated.sh; head -100000 $C/d/KDD99.csv | awk -F, '{print $NF}' | sort | uniq -c

# ==== recorded cell 42 ====

b=sh.idxmax(axis=1).unstack(0); print('C winners on dependent',b.loc[dep,'C'].value_counts().to_dict(),'A',b.loc[dep,'A'].value_counts().to_dict())
q=ss[ss.arm!='A']; main=q[q.set=='main'].set_index(['cond','arm']).TDR
for c in ['ID_p0.2_k1','MK_p0.2_k4','MK_p0.2_k9','LM_p0.2_k9']:
    for s_ in ['con25','con100']:
        r=q[(q.cond==f'{c}_{s_}')&(q.arm=='C')].iloc[0]; print(c,s_,'med',round(r.med,2),'dTDR',round(main[c,'C']-r.TDR,3))
print(q[q.arm.isin(['C25','C100','C400','C1600'])].med.agg(['min','max'])); print('GMA excluded TDR',far[far.cond.isin(dep)&(far.det!='GMA')].groupby('arm').TDR.mean())
print('rates shuffled/orig', S3.groupby(['order','arm']).FAR.median().round(2).to_dict())
m_=meta.loc[MAIN]; print(m_.r1.min(),m_.r1.max(),m_.k1000.min(),m_.k1000.max()); print('E1 worst kappa dev',(P0:=pd.read_csv(E+'params.csv')).query("exp=='E1'").assign(d=lambda d:(d.kobs/d.kappa-1).abs()).d.max())
x=g[(g.det=='EDDM')&(g.p==.2)]; print('peak check',{d:[(p,f) for (p,f),h in g[(g.det==d)&(g.form!='ID')].groupby(['p','form']) if h['mean'].max()>h[h.kappa==19]['mean'].iloc[0]+1e-9].__len__() for d in dets})
print('STEPD max C',far[(far.arm=='C')&(far.det=='STEPD')].FAR.max(),' ADWIN ID all p',g[(g.form=='ID')&(g.det=='ADWIN')]['mean'].tolist())
print(res.shape, 'puberror abrupt', g3.loc['ABRUPT'].puberror.round(3).to_dict())

# ==== recorded cell 43 ====

import os
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded"); apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import pandas as pd, numpy as np, matplotlib.pyplot as plt
R='WORK/results/'
d=pd.read_csv(R+'pilot_A_null_false_alarms.csv'); print(d.round(2).to_string())
f=pd.read_csv(R+'E2_false_alarms_detection.csv'); q=f[~f.cond.str.startswith('ID')]; print(q.groupby('arm').FAR.median(), q[(q.arm!='A')|(q.det!='GMA')].groupby('arm').FAR.median())
s=pd.read_csv(R+'E2_scores.csv'); s=s[(s.arm=='A')&s.condition.isin(['ID_p0.2_k1','MK_p0.2_k4'])].set_index('condition').drop(columns=['arm','GMA']); print(s.round(3).to_string()); print(s.rank(axis=1,ascending=False).to_string())

# ==== recorded cell 44 ====

import os,glob,subprocess
print(os.getcwd(),os.environ.get('CS_WORKDIR'))
print(subprocess.run("ls; ls ..; find $CS_WORKDIR -name 'moa.jar' -o -name 'E.java' -o -name '*.class' -o -name 'e2*.csv' -o -name 'e3_*.csv' -o -name 'list*.txt'| head -40",shell=True,capture_output=True,text=True).stdout)
import pandas as pd,numpy as np,itertools
from scipy.stats import kendalltau as kt
d=next(p for p in ['.','results','../results'] if os.path.exists(p+'/E2_scores.csv')); print(d)
s2=pd.read_csv(d+'/E2_scores.csv').set_index(['arm','condition']); det10=list(s2.columns); det9=[x for x in det10 if x!='GMA']
conds=[c for c in s2.loc['A'].index if not c.startswith('ID')]
def idp(c): return c.split('_')[1]
ids={idp(c):c for c in s2.loc['A'].index if c.startswith('ID')}; print(ids)
R=pd.read_csv(d+'/E2_rank_agreement.csv').set_index(['cond','cmp']).tau
def tau(a,b): return kt(a,b).statistic
rows=[]
for nm,D in(('9',det9),('10',det10)):
  for lab,(x,y) in {'A ind-dep':('A','A'),'B ind-dep':('B','B'),'C ind-dep':('C','C'),'A ind-C dep':('A','C')}.items():
    v=[tau(s2.loc[(x,ids[idp(c)]),D],s2.loc[(y,c),D]) for c in conds]; rows.append((nm,lab,np.mean(v)))
  v=[tau(s2.loc[('A',c),D],s2.loc[('C',c),D]) for c in conds]; rows.append((nm,'A vs C same cond',np.mean(v)))
print(pd.DataFrame(rows,columns=['ndet','cmp','tau']).pivot(index='cmp',columns='ndet',values='tau').round(3)); print(R.groupby('cmp').mean().round(3))
s3=pd.read_csv(d+'/E3_scores.csv'); r=s3.groupby(['arm','order','ds']).M.rank(ascending=False) if 0 else None
for D,n in((det10,10),(det9,9)):
  for arm in 'ABC':
    out={}
    for o in 'PBO':
      t=s3[(s3.arm==arm)&(s3.order==o)&s3.det.isin(D)].pivot(index='det',columns='ds',values='M'); out[o]=(-t).rank().mean(axis=1)
      per={o:t for o in [o]}; out[o+'t']=t
    print(n,arm,'mean-rank tau P-O %.3f P-B %.3f'%(tau(out['P'],out['O']),tau(out['P'],out['B'])),'per ds P-O',{k:round(tau(out['Pt'][k],out['Ot'][k]),2) for k in out['Pt']})
print(pd.read_csv(d+'/E3_rank_agreement.csv').to_string())

# ==== recorded cell 45 ====

far=pd.read_csv(d+'/E2_false_alarms_detection.csv'); dep=[c for c in far.cond.unique() if not c.startswith('ID')]
i=far[far.cond.str.startswith('ID')]; print('ID FAR median/max by arm',i.groupby(['cond','arm']).FAR.agg(['median','min','max']).round(2).to_string())
print(i.pivot(index='det',columns=['cond','arm'],values='FAR').round(2).to_string())
g=far[far.cond.isin(dep)].groupby(['arm','det']).agg(FAR=('FAR','median'),TDR=('TDR','mean')); m=s2.drop([c for c in s2.loc['A'].index if c.startswith('ID')],level=1).groupby(level=0).mean().T
mr=(-s2.loc['A'].loc[dep]).rank(axis=1).mean()
A=g.loc['A']; print('Table9 arm A nine: tau(rank,FAR)',tau(mr[det9],A.FAR[det9]),'tau(rank,TDR)',tau(mr[det9],-A.TDR[det9]))
C=g.loc['C']; mc=(-s2.loc['C'].loc[dep]).rank(axis=1).mean(); print('arm C ten: tau(rank,FAR)',tau(mc[det10],C.FAR[det10]),'tau(rank,TDR)',tau(mc[det10],-C.TDR[det10]))
# regret / top choice
for D,n in((det10,10),(det9,9)):
  for a in 'AC':
    reg=[];top=[]
    for c in dep:
      pick=s2.loc[(a,ids[idp(c)]),D].idxmax(); v=s2.loc[('C',c),D]; reg.append(1-v[pick]/v.max()); top.append(pick)
    print(n,'pick by',a,'independent -> regret in arm C dependent: mean %.3f max %.3f'%(np.mean(reg),max(reg)),pd.Series(top).value_counts().to_dict())
print('winners C dep',s2.loc['C'].loc[dep].idxmax(axis=1).value_counts().to_dict(),'C ind',s2.loc['C'].loc[list(ids.values())].idxmax(axis=1).to_dict())
for arm in 'ABC': print('E3 winners by mean rank',arm,{o:(-s3[(s3.arm==arm)&(s3.order==o)].pivot(index='det',columns='ds',values='M')).rank().mean(axis=1).nsmallest(2).to_dict() for o in 'PBO'})
W=os.environ['CS_WORKDIR']+'/.cache/e'; print(subprocess.run(f"cd {W}; sed -n '1,33p;65,75p' E.java; ls; nproc",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 46 ====

code=r'''
import java.util.*;import java.io.*;import moa.classifiers.core.driftdetection.*;
public class PC{
 static byte[] sim(String pat,double rho,int n,SplittableRandom R){byte[] e=new byte[n];double u=R.nextDouble();for(int i=0;i<n;i++){double p=pat.equals("null")?.2:pat.equals("double")?(i<n/2?.2:.4):pat.equals("steps")?.1*(1+4*i/n):((i/5000)%2==0?.2:.4);if(i==0||R.nextDouble()>=rho)u=R.nextDouble();e[i]=(byte)(u<p?1:0);}return e;}
 static byte[] perm(byte[] e,int bl,SplittableRandom R){int n=e.length,nb=n/bl;int[] q=new int[nb];for(int i=0;i<nb;i++)q[i]=i;for(int i=nb-1;i>0;i--){int j=R.nextInt(i+1);int t=q[i];q[i]=q[j];q[j]=t;}byte[] y=new byte[n];int z=0;for(int g:q)for(int i=g*bl;i<(g+1)*bl;i++)y[z++]=e[i];return y;}
 public static void main(String[] a)throws Exception{int S=30,P=40,n=40000;try(PrintWriter w=new PrintWriter(a[0])){w.println("pat,rho,stream,det,bl,obs,nge,meanbase");for(int k=1;k<a.length;k++){String[] q=a[k].split(":");double rho=Double.parseDouble(q[1]);
  for(int s=0;s<S;s++){SplittableRandom R=new SplittableRandom(77L+s*1000+a[k].hashCode());byte[] e=sim(q[0],rho,n,R);int D=E.T.length+E.X.length;int[] ob=c(e);for(int bl:new int[]{1,50,200}){int[] ge=new int[D];long[] su=new long[D];for(int p=0;p<P;p++){int[] v=c(perm(e,bl,R));for(int d=0;d<D;d++){if(v[d]>=ob[d])ge[d]++;su[d]+=v[d];}}
   for(int d=0;d<D;d++)w.println(q[0]+","+rho+","+s+","+(d<E.T.length?E.T[d].n:E.X[d-E.T.length].n)+","+bl+","+ob[d]+","+ge[d]+","+(double)su[d]/P);}w.flush();}}}}
 static int[] c(byte[] x)throws Exception{int[] r=new int[E.T.length+E.X.length];int i=0;for(E.Sp s:E.T)r[i++]=E.cnt(E.mk(s,s.def),x,0,x.length);for(E.Sp s:E.X)r[i++]=E.cnt(E.mk(s.c,s.cli),x,0,x.length);return r;}
}'''
W=os.environ['CS_WORKDIR']+'/.cache/e'; P_=os.environ['CS_WORKDIR']+'/.cache/pc'; os.makedirs(P_,exist_ok=True); open(P_+'/PC.java','w').write(code)
cp=f"{W}/moa.jar:{W}:{P_}"
r=subprocess.run(f"cd {P_} && javac -cp {cp} PC.java",shell=True,capture_output=True,text=True); print(r.stdout,r.stderr[-1500:])
if r.returncode==0:
  ps=[subprocess.Popen(['java','-Xmx1500m','-cp',cp,'PC',f'{P_}/pc{i}.csv']+a,stdout=open(f'{P_}/l{i}','w'),stderr=subprocess.STDOUT) for i,a in enumerate([['double:0','alt:0','null:0.6'],['null:0','double:0.6','alt:0.6']])]
  for p in ps: print(p.wait())
  print(open(P_+'/l0').read()[-600:])
  pc=pd.concat([pd.read_csv(f'{P_}/pc{i}.csv') for i in (0,1)]); pc['sig']=(pc.nge+1)/41<=.05
  print(pc.groupby(['pat','rho','bl']).size().unique()); print((pc.pivot_table(index='det',columns=['rho','pat','bl'],values='sig',aggfunc='mean')*100).round(0).to_string())
  x=pc[pc.bl==200]; print(x.groupby(['rho','pat','det'])[['obs','meanbase']].mean().round(1).unstack('pat').to_string()); pc.to_csv('E4_positive_control.csv',index=False)

# ==== recorded cell 47 ====

q=pd.concat([pd.read_csv(f'{P_}/pc{i}.csv',keep_default_na=False) for i in (0,1)]); q['sig']=(q.nge+1)/41<=.05
q.to_csv('E4_positive_control.csv',index=False); z=q[q.det!='GMA']
print((z.groupby(['pat','rho','bl']).sig.mean()*100).round(1).unstack())
print((z[z.pat=='null'].pivot_table(index='det',columns=['rho','bl'],values='sig')*100).round(0).to_string())

# ==== recorded cell 48 ====

import os,subprocess,pandas as pd,numpy as np
W=os.environ['CS_WORKDIR']+'/.cache/e'; P_=os.environ['CS_WORKDIR']+'/.cache/pc'; cp=f"{W}/moa.jar:{W}:{P_}"
src=r'''
import java.util.*;import java.io.*;import moa.classifiers.core.driftdetection.*;
// E4 positive control: known drift against the five no-drift baselines of E4. Single-threaded (HDDM-W keeps static state).
public class PositiveControl{
 static double rate(String pat,int i,int n){switch(pat){case "none":return .2;case "double":return i<n/2?.2:.4;case "steps":return .1*(1+4*i/n);case "alt5000":return (i/5000)%2==0?.2:.4;case "alt2000":return (i/2000)%2==0?.2:.3;}throw new RuntimeException(pat);}
 static byte[] sim(String pat,double rho,int n,SplittableRandom R){byte[] e=new byte[n];double u=0;for(int i=0;i<n;i++){if(i==0||R.nextDouble()>=rho)u=R.nextDouble();e[i]=(byte)(u<rate(pat,i,n)?1:0);}return e;}
 static byte[] perm(byte[] e,int bl,SplittableRandom R){int n=e.length,nb=n/bl;int[] q=new int[nb];for(int i=0;i<nb;i++)q[i]=i;for(int i=nb-1;i>0;i--){int j=R.nextInt(i+1);int t=q[i];q[i]=q[j];q[j]=t;}byte[] y=new byte[n];int z=0;for(int g:q)for(int i=g*bl;i<(g+1)*bl;i++)y[z++]=e[i];return y;}
 static int k;static double[] pp;
 static void fit(byte[] e){int n=e.length;double best=1e300;k=0;for(int m=0;m<=10;m++){double[][] c=new double[1<<m][2];int s=0,ms=(1<<m)-1;for(int i=0;i<n;i++){if(i>=10)c[s][e[i]]++;s=((s<<1)|e[i])&ms;}double ll=0;for(double[] q:c)for(double v:q)if(v>0)ll+=v*Math.log(v/(q[0]+q[1]));double b=-2*ll+(1<<m)*Math.log(n-10);if(b<best){best=b;k=m;}}
  double[][] c=new double[1<<k][2];int s=0,ms=(1<<k)-1;for(int i=0;i<n;i++){if(i>=k)c[s][e[i]]++;s=((s<<1)|e[i])&ms;}pp=new double[1<<k];for(int i=0;i<pp.length;i++)pp[i]=c[i][0]+c[i][1]>0?c[i][1]/(c[i][0]+c[i][1]):.5;}
 static byte[] mark(int n,SplittableRandom R){byte[] y=new byte[n];int s=0,ms=(1<<k)-1;for(int i=-500;i<n;i++){int v=R.nextDouble()<pp[s]?1:0;if(i>=0)y[i]=(byte)v;s=((s<<1)|v)&ms;}return y;}
 static List<String> nm=new ArrayList<>();
 static int[] c(byte[] x)throws Exception{int[] r=new int[11];int i=0;nm.clear();for(E.Sp s:E.T)if(!s.n.equals("GMA")){nm.add(s.n);r[i++]=E.cnt(E.mk(s,s.def),x,0,x.length);}for(E.Sp s:E.X){nm.add(s.n);r[i++]=E.cnt(E.mk(s.c,s.cli),x,0,x.length);}return r;}
 public static void main(String[] a)throws Exception{int S=40,P=59,n=40000;try(PrintWriter w=new PrintWriter(a[0])){w.println("pattern,rho,stream,det,baseline,observed,n_ge,mean_baseline");for(int j=1;j<a.length;j++){String[] q=a[j].split(":");double rho=Double.parseDouble(q[1]);
  for(int s=0;s<S;s++){SplittableRandom R=new SplittableRandom(77L+s*1000+a[j].hashCode());byte[] e=sim(q[0],rho,n,R);fit(e);int[] ob=c(e);for(int bl:new int[]{1,50,200,1000,0}){int[] ge=new int[11];long[] su=new long[11];for(int p=0;p<P;p++){int[] v=c(bl==0?mark(n,R):perm(e,bl,R));for(int d=0;d<11;d++){if(v[d]>=ob[d])ge[d]++;su[d]+=v[d];}}
   for(int d=0;d<11;d++)w.println(q[0]+","+rho+","+s+","+nm.get(d)+","+(bl==0?"markov":"block"+bl)+","+ob[d]+","+ge[d]+","+(double)su[d]/P);}w.flush();}}}}
}'''
open(P_+'/PositiveControl.java','w').write(src)
r=subprocess.run(f"cd {P_} && javac -cp {cp} PositiveControl.java",shell=True,capture_output=True,text=True); print(r.stderr[-800:])
jobs=[['none:0','double:0.6','alt5000:0','steps:0.6','alt2000:0'],['none:0.6','double:0','alt5000:0.6','steps:0','alt2000:0.6']]
pcp=[subprocess.Popen(['java','-Xmx1200m','-cp',cp,'PositiveControl',f'{P_}/ctl{i}.csv']+a,stdout=open(f'{P_}/cl{i}','w'),stderr=subprocess.STDOUT,start_new_session=True) for i,a in enumerate(jobs)]
print(open('E3_input_coding_step_test.txt').read()); print(os.listdir(W+'/s1')[:6],len(os.listdir(W+'/s1')),len(os.listdir(W+'/s2')))

# ==== recorded cell 49 ====

from scipy.stats import kendalltau,rankdata
import json,warnings; warnings.filterwarnings('ignore')
DET=['ADWIN','CUSUM','DDM','GMA','HDDM-A','HDDM-W','PH','RDDM','SEED','STEPD']; D9=[d for d in DET if d!='GMA']; i9=[DET.index(d) for d in D9]
e2=pd.read_csv(W+'/m/e2.csv'); e2['hit']=e2.delay>0
conds=sorted(e2.cond.unique()); dep=[c for c in conds if c[:2]!='ID']; idc=lambda c:'ID_'+c.split('_')[1]+'_k1'
C2={}
for (arm,c),h in e2.groupby(['arm','cond']):
    u=h.set_index(['rep','variant','det']); f=lambda k:u[k].unstack('det')[DET].values.reshape(-1,6,10).astype(float); C2[arm,c]=(f('hit'),f('fa'),f('delay'))
def comp(c,ix,what='M',H=2000):
    h,fa,dl=[z[ix] for z in c]; n=h.shape[0]*h.shape[1]; H_=h.sum((0,1)); td=H_/n; ap=np.where(H_>0,H_/np.maximum(H_+fa.sum((0,1)),1),0); mt=np.where(H_>0,(dl*h).sum((0,1))/np.maximum(H_,1),H)
    if what=='TDR': return td
    if what=='ADD': return -((dl*h+H*(1-h)).sum((0,1))/n)   # mean delay, misses counted as H (higher = better after sign)
    return td*ap*(1-mt/H)
kt=lambda x,y:kendalltau(x,y)[0]
PAIR={'A ind vs A dep':('A','A'),'B ind vs B dep':('B','B'),'C ind vs C dep':('C','C'),'A ind vs C dep':('A','C')}
def allt(ix,what='M',sel=i9):
    S={k:comp(v,ix[k[1]],what) for k,v in C2.items()}; o={}
    for c in dep:
        for n,(x,y) in PAIR.items(): o[c,n]=kt(S[x,idc(c)][sel],S[y,c][sel])
        o[c,'A vs C, same dep']=kt(S['A',c][sel],S['C',c][sel])
        wA=sel[int(np.argmax(S['A',idc(c)][sel]))]; v=S['C',c]; o[c,'regret A pick']=1-v[wA]/v[sel].max(); wC=sel[int(np.argmax(S['C',idc(c)][sel]))]; o[c,'regret C pick']=1-v[wC]/v[sel].max()
    return pd.Series(o),S
full={c:np.arange(100) for c in conds}; rng=np.random.default_rng(8); res=[]
for nm,sel in (('9',i9),('10',list(range(10)))):
  for what in ('M','TDR','ADD'):
    t0,S0=allt(full,what,sel); bt=pd.DataFrame([allt({c:rng.integers(0,100,100) for c in conds},what,sel)[0] for _ in range(400)])
    sp=[]
    for _ in range(100):
        p={c:rng.permutation(100) for c in conds}; sp.append({(a,c):kt(*[comp(C2[a,c],p[c][s],what)[sel] for s in (slice(0,50),slice(50,100))]) for a in 'ABC' for c in conds})
    sp=pd.DataFrame(sp).mean().groupby(level=0).mean()
    for k in t0.index.get_level_values(1).unique():
        m=bt[[(c,k) for c in dep]].mean(axis=1); v=t0.xs(k,level=1); res.append(dict(ndet=nm,score=what,cmp=k,mean=v.mean(),lo=m.quantile(.025),hi=m.quantile(.975),min=v.min(),max=v.max(),ceiling=sp.get(k[0]) if 'ind' in k else np.nan))
    if nm=='9' and what=='M': T9,B9=t0,bt
E2T=pd.DataFrame(res); E2T.to_csv('E2_rank_agreement_equal_sets.csv',index=False); print(E2T.round(3).to_string())
z=T9.unstack(); z['k']=[int(c.split('_k')[1]) for c in z.index]; z['form']=[c[:2] for c in z.index]; print(z.groupby('k').mean(numeric_only=True).round(3)); print(z.drop(columns='k').groupby('form').mean().round(3)); z.to_csv('E2_rank_agreement_by_condition.csv')
fa=e2[e2.variant==0].groupby(['cond','arm','det']).fa.mean().unstack('arm'); idf=fa[fa.index.get_level_values(0).str.startswith('ID')]; print('independent control',idf.groupby(level=0).agg(['median','min','max']).round(2).to_string()); print(idf[['B','C']].stack().groupby(level=2).median())
g=e2[e2.cond.isin(dep)].groupby(['arm','det']).agg(TDR=('hit','mean')); dl=e2[e2.cond.isin(dep)&e2.hit].groupby(['arm','det']).delay.mean().unstack(0); print(g.unstack(0).round(2).to_string()); print(dl.round(0).to_string())
print([p.poll() for p in pcp], sum(1 for _ in open(P_+'/ctl0.csv')))

# ==== recorded cell 50 ====


# E3 on equal sets, per dataset, leave-one-dataset-out, gradual
s3=pd.read_csv('E3_scores.csv'); sc={}
def mr(arm,o,D,ds=None,what='M'):
    t=s3[(s3.arm==arm)&(s3.order==o)&s3.det.isin(D)].pivot(index='det',columns='ds',values=what)
    if what in('TDR',): pass
    t=t[ds] if ds else t
    return (-t).rank().mean(axis=1)
DS=sorted(s3.ds.unique()); rows=[]
for nm,D in (('9',D9),('10',DET)):
  for lab,(a,o1,b,o2) in {'A shuf vs A orig':('A','P','A','O'),'B shuf vs B orig':('B','P','B','O'),'C shuf vs C orig':('C','P','C','O'),'C shuf vs C block-shuf':('C','P','C','B'),'A shuf vs C orig':('A','P','C','O'),'A orig vs C orig':('A','O','C','O')}.items():
    r=dict(ndet=nm,cmp=lab,tau=kt(mr(a,o1,D),mr(b,o2,D))); r.update({d:kt(mr(a,o1,D,[d]),mr(b,o2,D,[d])) for d in DS}); L=[kt(mr(a,o1,D,[x for x in DS if x!=d]),mr(b,o2,D,[x for x in DS if x!=d])) for d in DS]; r['loo_min'],r['loo_max']=min(L),max(L); rows.append(r)
E3T=pd.DataFrame(rows); E3T.to_csv('E3_rank_agreement_equal_sets.csv',index=False); print(E3T.round(2).to_string())
print(s3.groupby(['arm','order']).agg(FAR=('FAR','median'),TDR=('TDR','mean')).round(2))
top=s3.loc[s3.groupby(['arm','order','ds']).M.idxmax()].pivot(index=['arm','order'],columns='ds',values='det'); print(top)
print(s3[(s3.order=='O')].groupby(['ds','arm']).FAR.median().unstack().round(2))
# which detector from shuffled default -> loss on original in arm C
for a in 'AC':
  for ds in DS:
    p=s3[(s3.arm==a)&(s3.order=='P')&(s3.ds==ds)].set_index('det').M.idxmax(); v=s3[(s3.arm=='C')&(s3.order=='O')&(s3.ds==ds)].set_index('det').M; print(a,ds,'pick',p,'loss %.2f'%(1-v[p]/v.max()),'best',v.idxmax(),end=' | ')
  print()

# ==== recorded cell 51 ====

import os,subprocess,pandas as pd,numpy as np
W=os.environ['CS_WORKDIR']+'/.cache/e'; P_=os.environ['CS_WORKDIR']+'/.cache/pc'
src=r'''
// Reference charts for E2: Bernoulli CUSUM and Markov binary CUSUM (Mousavi and Reynolds 2009, Eq. 3-4), thresholds matched as in Algorithm 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static uint64_t S; static inline uint64_t nx(){uint64_t z=(S+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);} static inline double U(){return (nx()>>11)*0x1.0p-53;}
#define NC 10000
#define N0 10000
#define H 2000
#define K 129
static double l[2][2]; // l[prev][cur]
static void setl(double p0,double r,double p1){l[0][0]=log((1-p1*(1-r))/(1-p0*(1-r)));l[0][1]=log(p1/p0);l[1][0]=log((1-p1)/(1-p0));l[1][1]=log((1-(1-p1)*(1-r))/(1-(1-p0)*(1-r)));}
static double h_(int i){return .5*pow(400.,i/128.);}
static int cnt(const uint8_t*x,int n,double h,int stop){double c=0;int a=0,pv=0;for(int i=0;i<n;i++){double L=i?l[pv][x[i]]:(x[i]?l[0][1]:l[1][0]);c=(c>0?c:0)+L;pv=x[i];if(c>=h){a++;c=0;if(a>stop)return a;}}return a;}
int main(int c,char**v){double F=atof(v[2]);int V=6,n=NC+N0+V*H,R=100,BB=30;char tag[64],path[256];double bl[100];FILE*f=fopen(v[1],"r");static uint8_t x[32000];uint8_t*y=malloc(BB*NC);printf("cond,rep,det,arm,variant,thr,fa,delay,rho_hat,p_hat\n");
 while(fscanf(f,"%255s %63s",path,tag)==2){for(int r=0;r<R;r++)if(fscanf(f,"%lf",bl+r)!=1)return 2;FILE*g=fopen(path,"rb");for(int r=0;r<R;r++){if(fread(x,1,n,g)!=n)return 3;double n01=0,n0=0,n10=0,n1=0;for(int i=1;i<NC;i++){if(x[i-1]){n1++;n10+=!x[i];}else{n0++;n01+=x[i];}}double a=n01/n0,b=n10/n1,p=a/(a+b),rh=1-a-b;if(rh<0)rh=0;double p1=F*p;
  for(int arm=0;arm<2;arm++){S=777ULL*r+arm*99991ULL+(uint64_t)(p*1e9);double q=arm?bl[r]:1;for(int k=0;k<BB;k++){int t=nx()%NC;for(int i=0;i<NC;i++){if(i>0)t=(q<=1||U()<1/q)?nx()%NC:(t+1==NC?0:t+1);y[k*NC+i]=x[t];}}
   for(int d=0;d<2;d++){setl(p,d?rh:0,p1);int lo=-1,hi=K;while(hi-lo>1){int m=(lo+hi)/2,s=0;for(int k=0;k<BB&&s<=BB;k++)s+=cnt(y+k*NC,NC,h_(m),BB);if(s<=BB)hi=m;else lo=m;}
    double h=h_(hi);double cc=0;int fa=0,pv=0;for(int i=0;i<N0;i++){int z=x[NC+i];double L=i?l[pv][z]:(z?l[0][1]:l[1][0]);cc=(cc>0?cc:0)+L;pv=z;if(cc>=h){fa++;cc=0;}}
    for(int w=0;w<V;w++){double e=cc;int q2=pv,dl=-1;for(int i=0;i<H;i++){int z=x[NC+N0+w*H+i];e=(e>0?e:0)+l[q2][z];q2=z;if(e>=h){dl=i+1;break;}}printf("%s,%d,%s,%c,%d,%g,%d,%d,%g,%g\n",tag,r,d?"Markov CUSUM":"Bernoulli CUSUM",arm?'C':'B',w,h,fa,dl,rh,p);}}}}fclose(g);}
}'''
open(P_+'/reference_charts.c','w').write(src); print(subprocess.run(f"cd {P_} && gcc -O3 -march=native -o refc reference_charts.c -lm",shell=True,capture_output=True,text=True).stderr[-600:])
b=pd.read_csv(W+'/m/e2.csv',usecols=['cond','rep','det','arm','variant','block']); b=b[(b.det=='ADWIN')&(b.arm=='A')&(b.variant==0)]
with open(P_+'/ref.txt','w') as f:
    for c,h in b.groupby('cond'): f.write(f"{W}/s2/{c}.bin {c} "+' '.join(map(str,h.sort_values('rep').block))+'\n')
for F in (1.25,1.5,2.0): subprocess.run(f"{P_}/refc {P_}/ref.txt {F} > {P_}/ref_{F}.csv",shell=True,check=True)
for F in (1.25,1.5,2.0):
    d=pd.read_csv(f'{P_}/ref_{F}.csv'); d['hit']=d.delay>0; d['dep']=~d.cond.str.startswith('ID'); d['form']=d.cond.str[:2]
    q=d[d.variant==0].groupby(['cond','dep','det','arm']).fa.mean().reset_index(); print(F,q.groupby(['dep','det','arm']).fa.median().unstack().round(2).to_string()); print(d.groupby(['dep','det','arm']).hit.mean().unstack().round(3).to_string()); print(d[d.arm=='C'].groupby(['form','det']).hit.mean().unstack().round(2).to_string())

# ==== recorded cell 52 ====


for what in ('M','TDR'):
    sp=[]
    for _ in range(100):
        p={c:rng.permutation(100) for c in conds}; sp.append({f'{a}|{c}':kt(*[comp(C2[a,c],p[c][s],what)[i9] for s in (slice(0,50),slice(50,100))]) for a in 'ABC' for c in conds})
    sp=pd.DataFrame(sp).mean(); print('ceiling nine',what,sp.groupby([k.split('|')[0] for k in sp.index]).mean().round(3).to_dict())
# horizon analysis on E1
g1=pd.read_csv('E1_false_alarm_rates.csv'); hs=[2,5,10,20,30,50,100,200,300,500,1000]; V={}
for f in sorted(os.listdir(W+'/s1')):
    x=np.fromfile(W+'/s1/'+f,dtype=np.uint8).reshape(-1,50000).astype(np.float64); p0=x.mean(); cs=np.cumsum(np.pad(x,((0,0),(1,0))),axis=1); V[f[:-4]]=[ ((cs[:,h::h]-cs[:,:-h:h]-h*p0)**2).mean()/(h*p0*(1-p0)) for h in hs]
V=pd.DataFrame(V,index=hs).T; V['p']=[float(i.split('_')[1][1:]) for i in V.index]; V['form']=[i[:2] for i in V.index]; V['kappa']=[int(i.split('_k')[1]) for i in V.index]; V.reset_index(drop=True).to_csv('E1_variance_ratio_by_horizon.csv',index=False)
print(V[(V.p==.2)&V.kappa.isin([1,4])].round(2).to_string())
G=g1.merge(V,on=['p','form','kappa']); G=G[G.det!='GMA']; G['y']=np.log2(G.FAR_per_10k.clip(lower=.02))
def des(d,h): l=np.log(d[h]); return np.column_stack([l,l**2]+[(d.p==q).astype(float) for q in (.05,.1,.2,.4)])
out=[]
for det,d in G.groupby('det'):
    tr=d[d.form!='LM']; te=d[(d.form=='LM')]
    for h in hs:
        b=np.linalg.lstsq(des(tr,h),tr.y,rcond=None)[0]; e=te.y-des(te,h)@b; e0=tr.y-des(tr,h)@b
        for p,x,y in zip(te.p,e,te.FAR_per_10k): out.append((det,h,p,x,y))
O=pd.DataFrame(out,columns=['det','h','p','err','far']); O['ok']=O.far>=.1
A_=O[O.ok].groupby(['det','h']).err.apply(lambda v:np.median(np.abs(v))).unstack(); print('median |log2 error| predicting long memory from Markov+AR'); print(A_.round(2).to_string()); print('bias (log2)'); print(O[O.ok].groupby(['det','h']).err.median().unstack().round(2).to_string())
# choose h on other error rates
rows=[]
for det,o in O[O.ok].groupby('det'):
    e=[];e1=[];pick=[]
    for p in o.p.unique():
        h=o[o.p!=p].groupby('h').err.apply(lambda v:np.median(np.abs(v))).idxmin(); pick.append(h); q=o[o.p==p]; e+=list(q[q.h==h].err.abs()); e1+=list(q[q.h==1000].err.abs())
    rows.append((det,sorted(pick),np.median(e),np.median(e1),len(e)))
Hz=pd.DataFrame(rows,columns=['det','horizon','err_own','err_1000','n']); print(Hz.round(2).to_string()); A_.to_csv('E1_horizon_prediction_error.csv')
print(sum(1 for _ in open(P_+'/ctl0.csv')),sum(1 for _ in open(P_+'/ctl1.csv')))

# ==== recorded cell 53 ====


d=pd.read_csv(f'{P_}/ref_1.5.csv'); d['hit']=d.delay>0; d.to_csv('E2_reference_charts.csv',index=False); Q={}
for (arm,c),h in d.groupby(['arm','cond']):
    u=h.set_index(['rep','variant','det']); f=lambda k:u[k].unstack('det')[['Bernoulli CUSUM','Markov CUSUM']].values.reshape(-1,6,2).astype(float); Q[arm,c]=(f('hit'),f('fa'),f('delay'))
s=pd.DataFrame({c:np.r_[comp(C2['C',c],full[c]),comp(Q['C',c],full[c])] for c in dep},index=DET+['Bern','Markov']); print(s.mean(axis=1).round(3).sort_values()); print('Markov beats MOA CUSUM in',(s.loc['Markov']>s.loc['CUSUM']).sum(),'; beats all MOA',(s.loc['Markov']>s.loc[DET].max()).sum(),'; Bern beats all MOA',(s.loc['Bern']>s.loc[DET].max()).sum(),'; Markov>Bern',(s.loc['Markov']>s.loc['Bern']).sum(),'of 24')
ad=lambda q:(q[2]*q[0]+2000*(1-q[0])).mean((0,1)); print('delay incl misses', np.mean([np.r_[ad(C2['C',c])[[1]],ad(Q['C',c])] for c in dep],0).round(0)); f_=d[(d.variant==0)&(d.arm=='C')&d.cond.isin(dep)].groupby(['cond','det']).fa.mean().unstack(); print(f_.describe().round(2)); f_['form']=[i[:2] for i in f_.index]; print(f_.groupby('form').median())
# rank vs FAR/TDR
dd=pd.DataFrame({'rank':pd.DataFrame({c:rankdata(-comp(C2['A',c],full[c])) for c in dep},index=DET).mean(axis=1),'far':e2[(e2.arm=='A')&e2.cond.isin(dep)&(e2.variant==0)].groupby(['cond','det']).fa.mean().groupby('det').median(),'tdr':e2[(e2.arm=='A')&e2.cond.isin(dep)].groupby('det').hit.mean()}).loc[D9]; print('A: rank~FAR',kt(dd['rank'],dd.far),'rank~TDR',kt(dd['rank'],-dd.tdr))
print([p.poll() for p in pcp],[sum(1 for _ in open(f'{P_}/ctl{i}.csv')) for i in (0,1)])

# ==== recorded cell 54 ====


# Table 7 with ranks among nine detectors; prediction factors
S9={k:comp(v,full[k[1]]) for k,v in C2.items()}
mrk=lambda a,cs:pd.DataFrame({c:rankdata(-S9[a,c][i9]) for c in cs},index=D9).mean(axis=1)
ind=[c for c in conds if c[:2]=='ID']; med=e2[(e2.variant==0)&e2.cond.isin(dep)].groupby(['cond','arm','det']).fa.mean().groupby(['arm','det']).median().unstack(0); td=e2[e2.cond.isin(dep)].groupby(['arm','det']).hit.mean().unstack(0)
r1,r2,r3=mrk('A',ind),mrk('A',dep),mrk('C',dep); L=['**Table 7** E2: detectors under dependence. False alarms per 10,000 are medians, and detection rates are means, over 24 dependent conditions. Ranks are mean ranks among nine detectors by composite score','','| Detector | False alarms, A | B | C | Detection, A | B | C | Rank, independent, A | Rank, dependent, A | Rank, dependent, C |','|'+' --- |'*10]
for x in DET: L.append(f"| {x} | "+' | '.join(f'{med.loc[x,a]:.2f}' for a in 'ABC')+' | '+' | '.join(f'{td.loc[x,a]:.2f}' for a in 'ABC')+' | '+(' | '.join(f'{q[x]:.1f}' for q in (r1,r2,r3)) if x in D9 else 'n/a | n/a | n/a')+' |')
open('WORK/sn/t7.md','w').write('\n'.join(L)); print('\n'.join(L))
Hz['f_own']=2**Hz.err_own; Hz['f_1000']=2**Hz.err_1000; Hz.to_csv('E1_horizon_choice.csv',index=False); print(Hz.round(2).to_string()); print(2**Hz.err_own.median(),2**Hz.err_1000.median())
au=pd.read_csv('E4_audit.csv'); print(au.det.nunique(),sorted(au.det.unique()))
pc=pd.concat([pd.read_csv(f'{P_}/ctl{i}.csv',keep_default_na=False).iloc[:-12] for i in (0,1)]); pc['sig']=(pc.n_ge+1)/60<=.05; print((pc.groupby(['pattern','rho','baseline']).sig.mean()*100).round(1).unstack().to_string()); print(pc.groupby(['pattern','rho']).stream.nunique())

# ==== recorded cell 55 ====


E=E2T; f=lambda r:f"{r['mean']:.2f} \\[{r.lo:.2f}, {r.hi:.2f}\\]"; nm={'A ind vs A dep':'Arm A, independent and dependent','B ind vs B dep':'Arm B, independent and dependent','C ind vs C dep':'Arm C, independent and dependent','A ind vs C dep':'Arm A independent and Arm C dependent','A vs C, same dep':'Arms A and C, same dependent condition'}
L=[]
for w_,wl in (('M','Composite'),('TDR','Detection rate')):
    for k,v in nm.items(): L.append(f"| {v} | {wl} | "+' | '.join(f(E[(E.ndet==n)&(E.score==w_)&(E.cmp==k)].iloc[0]) for n in('9','10'))+' |')
S2='\n'.join(L); n3={'A shuf vs A orig':'Arm A, shuffled and original','B shuf vs B orig':'Arm B, shuffled and original','C shuf vs C orig':'Arm C, shuffled and original','C shuf vs C block-shuf':'Arm C, shuffled and shuffled in blocks of 200','A shuf vs C orig':'Arm A shuffled and Arm C original','A orig vs C orig':'Arms A and C, original order'}
S3='\n'.join(f"| {v} | "+' | '.join('%.2f'%E3T[(E3T.ndet==n)&(E3T.cmp==k)].tau.iloc[0] for n in('9','10'))+' |' for k,v in n3.items())
S4='\n'.join(f"| {r.det} | "+' | '.join('%.1f'%2**A_.loc[r.det,h] if 0 else f'{2**A_.loc[r.det,h]:.1f}' for h in (2,10,30,100,300,1000))+f" | {', '.join(map(str,sorted(set(int(x) for x in r.horizon))))} | {r.f_own:.1f} |" for r in Hz.itertuples())
t=open('WORK/sn/supp_body.md').read().replace('@@S2@@',S2).replace('@@S3@@',S3).replace('@@S4@@',S4); open('WORK/sn/supp.md','w').write(t); print(S2,S3,S4,sep='\n\n')
R9=pd.read_csv('E2_rank_agreement_by_condition.csv',index_col=0); R9.groupby('k')[['A ind vs A dep','B ind vs B dep','C ind vs C dep','A ind vs C dep']].mean().to_csv('WORK/sn/fig4b.csv'); print(R9.groupby('k').mean(numeric_only=True).round(2).to_string())
print([p.poll() for p in pcp],[sum(1 for _ in open(f'{P_}/ctl{i}.csv')) for i in (0,1)])

# ==== recorded cell 56 ====


# export the code of all recorded cells, without outputs and without machine paths
import json,re
nb=json.load(open('notebook.ipynb')); out=[]
for i,c in enumerate(nb['cells']):
    if c['cell_type']!='code': continue
    t=''.join(c['source']); t=re.sub(r'WORK/\S*?ID','WORKDIR',t); t=re.sub(r'WORK/[^\s\'"]*','LOCALPATH',t); t=re.sub(r'WORK/?','',t)
    if 'CS_PLUGINS' in t: t='# (plot styling helper loader removed)\n'+re.sub(r'(?s)^import os\ntry:.*?\*\*k: \{\}\n','',t)
    out.append(f'# ==== recorded cell {i} ====\n'+t)
t='\n\n'.join(out); open('WORK/repo/code/analysis_cells_in_order.py','w').write('# Code of every analysis cell, in the order it was run. A record, not a one-click script.\n\n'+t); print(len(t),re.findall(r'synced|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}',t)[:5],[x for x in re.findall(r'api_key|token|Bearer|mailto\S*',t)][:5])
print([p.poll() for p in pcp],[sum(1 for _ in open(f'{P_}/ctl{i}.csv')) for i in (0,1)])

# ==== recorded cell 57 ====

pc=pd.concat([pd.read_csv(f'{P_}/ctl{i}.csv',keep_default_na=False) for i in (0,1)]); pc.to_csv('E4_positive_control.csv',index=False); pc['sig']=(pc.n_ge+1)/60<=.05
t4=(pc.groupby(['rho','pattern','baseline']).sig.mean()*100).unstack()[['block1','block50','block200','block1000','markov']].round(1); print(len(pc),pc.groupby(['pattern','rho']).stream.nunique().unique()); print(t4.to_string())
x=pc[pc.pattern!='none']; print((x.groupby(['rho','baseline','det']).sig.mean()*100).round(0).unstack().to_string())
for b in ('block200','block50','markov','block1000'): print(b,(pc[pc.baseline==b].pivot_table(index='det',columns=['rho','pattern'],values='sig')*100).round(0).to_string())
m=pc[(pc.baseline=='block200')&(pc.det=='CUSUM')].groupby(['rho','pattern'])[['observed','mean_baseline']].mean().round(1); print(m)

# ==== recorded cell 58 ====


import os,subprocess,time,hashlib,numpy as np,pandas as pd
from scipy.stats import norm,kendalltau,rankdata
W=os.environ['CS_WORKDIR']+'/.cache/e'; P_=os.environ['CS_WORKDIR']+'/.cache/pc'; cp=f"{W}/moa.jar:{W}:{P_}"
prot='''Horizon test, fixed before the new sequences were generated
1. Horizons are frozen at the values chosen in the first analysis (most frequent value over folds; lower value in a tie): ADWIN 200, CUSUM 500, DDM 30, EDDM 30, EWMA 2, HDDM-A 10, HDDM-W 20, PH 1000, RDDM 20, SEED 50, STEPD 20.
2. Models are frozen: log2 false alarm rate on log variance ratio at the horizon and its square, one intercept per error rate, fitted only to independent, Markov and autoregressive errors of E1.
3. New dependence forms, never used before: (a) DAR(10): with probability rho copy one of the last ten errors chosen at random; (b) hidden two-state regimes with mean duration 200 and error rates p(1-d), p(1+d); (c) thresholded Gaussian with half autoregressive and half long-memory variance.
4. Error rates 0.1 and 0.2, target variance ratio at 1,000 of 4 and 9, 200 sequences of 50,000 each.
5. Outcome per detector: median absolute log2 prediction error over the 12 conditions with at least 0.1 alarms per 10,000.
6. Comparisons: ratio at 1,000 instances; one common horizon of 30 for all detectors; horizons taken from definitions where one exists (STEPD window 30; EWMA 1/lambda = 5; HDDM-W 1/lambda = 20).
7. The horizon account is supported if the frozen horizons give a smaller error than 1,000 instances in at least 9 of the 10 detectors whose horizon is not 1,000.
'''
open('E1_horizon_test_protocol.txt','w').write(prot+time.strftime('Written %Y-%m-%d %H:%M:%S %z\n')); print(hashlib.sha256(open('E1_horizon_test_protocol.txt','rb').read()).hexdigest()[:16])
# --- generators
os.makedirs(P_+'/s3',exist_ok=True); rng=np.random.default_rng(20261220); n=50000; L=np.arange(1,1000); kap=lambda ac:1+2*np.sum((1-L/1000)*ac)
def dar_ac(r,K=10,m=1000):
    a=np.zeros(m+K); import numpy.linalg as la
    A=np.eye(K); b=np.zeros(K)
    for i in range(1,K+1):
        for j in range(1,K+1):
            q=abs(i-j)
            if q==0: b[i-1]+=r/K
            else: A[i-1,q-1]-=r/K
    x=la.solve(A,b); ac=np.r_[1,x]; ac=list(ac)
    while len(ac)<m: ac.append(r/K*sum(ac[-K:]))
    return np.array(ac[1:m])
def bis(f,t,lo,hi):
    for _ in range(50):
        m=(lo+hi)/2
        if f(m)<t: lo=m
        else: hi=m
    return (lo+hi)/2
def fgn(H,N,size):
    k=np.arange(N+1); g=.5*(np.abs(k+1.)**(2*H)-2*np.abs(k*1.)**(2*H)+np.abs(k-1.)**(2*H)); lam=np.fft.rfft(np.r_[g,g[-2:0:-1]]).real.clip(0); M=2*N
    z=rng.standard_normal((size,len(lam)))+1j*rng.standard_normal((size,len(lam))); z[:,0]=z[:,0].real*2**.5; z[:,-1]=z[:,-1].real*2**.5
    return np.fft.irfft(z*np.sqrt(lam*M/2),M,axis=1)[:,:N]
def thac(r,p):  # autocorrelation after thresholding
    t=norm.isf(p); u,w=np.polynomial.legendre.leggauss(40); r=np.clip(r,-.999,.9999); s=r[:,None]*(u+1)/2; return (np.exp(-t*t/(1+s))/(2*np.pi*np.sqrt(1-s*s))*w).sum(1)*r/2/(p*(1-p))
lst=[]; info=[]
for p in (.1,.2):
  for k in (4,9):
    r=bis(lambda r:kap(dar_ac(r)),k,0,.999); x=np.zeros((200,n+200),np.uint8); b=rng.random(x.shape)<p; c=rng.random(x.shape)<r; lag=rng.integers(1,11,x.shape); R=np.arange(200); x[:,:10]=b[:,:10]
    for t in range(10,n+200): x[:,t]=np.where(c[:,t],x[R,t-lag[:,t]],b[:,t])
    tag=f'DR_p{p}_k{k}'; x[:,200:].tofile(f'{P_}/s3/{tag}.bin'); lst.append(tag); info.append((tag,r))
    ph=1-2/200/1.0; acf=lambda d:(p*d)**2/(p*(1-p))*(1-2*(1/200))**L; d=min(.999,bis(lambda d:kap(acf(d)),k,0,1)); st=(rng.random((200,n))<1/200).cumsum(1)%2; st=(st+rng.integers(0,2,(200,1)))%2
    tag=f'RG_p{p}_k{k}'; (rng.random((200,n))<p*(1+d*(2*st-1))).astype(np.uint8).tofile(f'{P_}/s3/{tag}.bin'); lst.append(tag); info.append((tag,d))
    H=.8; g=.5*((L+1.)**(2*H)-2*L**(2*H)+(L-1.)**(2*H)); f=lambda a:kap(thac(.5*a**L+.5*g,p))
    a=bis(f,k,0,.995); from scipy.signal import lfilter
    e=rng.standard_normal((200,n+2000)); y=lfilter([np.sqrt(1-a*a)],[1,-a],e,axis=1)[:,2000:]; z=np.sqrt(.5)*y+np.sqrt(.5)*np.vstack([fgn(H,n,50) for _ in range(4)])
    tag=f'MX_p{p}_k{k}'; (z>norm.isf(p)).astype(np.uint8).tofile(f'{P_}/s3/{tag}.bin'); lst.append(tag); info.append((tag,a))
for t,v in info:
    x=np.fromfile(f'{P_}/s3/{t}.bin',np.uint8).reshape(200,n); p=float(t.split('_')[1][1:]); kk=[((x.reshape(200,-1,h).mean(2)-p)**2).mean()*h/(p*(1-p)) for h in (10,50,1000)]; print(t,round(v,3),round(x.mean(),3),np.round(kk,2))
open(P_+'/l3.txt','w').write('\n'.join(f'{P_}/s3/{t}.bin 50000 {t}' for t in lst)+'\n')
bg=subprocess.Popen(f"cd {W} && java -Xmx3g -cp moa.jar:h E e1 {P_}/l3.txt {P_}/e1_new.csv > {P_}/lh 2>&1",shell=True,start_new_session=True)
print(subprocess.run(f"grep -c isol {W}/h/E.java; diff {W}/h/E.java {W}/E.java | head -20; cut -c1-150 {W}/l_blk.txt",shell=True,capture_output=True,text=True).stdout[:3000])

# ==== recorded cell 59 ====


import signal; 
try: os.killpg(bg.pid,signal.SIGTERM)
except ProcessLookupError: pass
bg.wait(); 
open('E1_horizon_test_protocol.txt','a').write('Amendment '+time.strftime('%Y-%m-%d %H:%M:%S %z')+': the first sequences of form (c) missed the target ratio (11 to 17 at 1,000), because long memory with H = 0.8 alone exceeded it. H is now solved so that the long-memory half gives half of the excess ratio. Changed before any alarm count of the new sequences was read.\n')
from scipy.signal import lfilter
gH=lambda H:.5*((L+1.)**(2*H)-2*L**(2*H)+(L-1.)**(2*H))
for p in (.1,.2):
  for k in (4,9):
    H=bis(lambda H:kap(thac(.5*gH(H),p)),1+(k-1)/2,.5,.99); a=bis(lambda a:kap(thac(.5*a**L+.5*gH(H),p)),k,0,.9999)
    e=rng.standard_normal((200,n+2000)); y=lfilter([np.sqrt(1-a*a)],[1,-a],e,axis=1)[:,2000:]; z=np.sqrt(.5)*y+np.sqrt(.5)*np.vstack([fgn(H,n,50) for _ in range(4)]); x=(z>norm.isf(p)).astype(np.uint8); x.tofile(f'{P_}/s3/MX_p{p}_k{k}.bin')
    print(p,k,'H %.3f a %.3f mean %.3f'%(H,a,x.mean()),[round(((x.reshape(200,-1,h).mean(2)-p)**2).mean()*h/(p*(1-p)),2) for h in (10,50,1000)])
bg=subprocess.Popen(f"cd {W} && java -Xmx3g -cp moa.jar:h E e1 {P_}/l3.txt {P_}/e1_new.csv > {P_}/lh 2>&1",shell=True,start_new_session=True)
# operating curves for E2: every 4th grid threshold, isolated HDDM-W copies (engine in h/)
src=r'''
import java.util.*;import java.io.*;import java.nio.file.*;import java.util.concurrent.*;import moa.classifiers.core.driftdetection.*;
// E2 operating curves: alarms on 20,000 drift-free errors and response to six changes for a grid of thresholds
public class Curves{public static void main(String[] a)throws Exception{int nc=10000,n0=10000,H=2000,V=6,n=nc+n0+V*H;List<Callable<String>> J=new ArrayList<>();for(String l:Files.readAllLines(Paths.get(a[0]))){String[] q=l.split(" ");byte[][] S=E.rd(q[0],n);for(int r0=0;r0<S.length;r0++){final int r=r0;J.add(()->{byte[] x=S[r];StringBuilder o=new StringBuilder();for(E.Sp s:E.T)for(int g=0;g<E.K;g+=4){double v=s.g(g);int fc=E.cnt(E.mk(s,v),x,0,nc);int fa=0;StringBuilder z=new StringBuilder();for(int k=0;k<V;k++){AbstractChangeDetector d=E.mk(s,v);fa=E.cnt(d,x,nc,nc+n0);int b=nc+n0+k*H,dl=-1;for(int i=b;i<b+H;i++){d.input(x[i]);if(d.getChange()){dl=i-b+1;break;}}z.append(","+dl);}
  o.append(q[2]+","+r+","+s.n+","+g+","+fc+","+fa+z+"\n");if(fa==0&&fc==0&&z.toString().equals(",-1,-1,-1,-1,-1,-1"))break;}return o.toString();});}}E.par(J,a[1],"cond,rep,det,g,fc,fa,d0,d1,d2,d3,d4,d5");}}'''
os.makedirs(P_+'/cv',exist_ok=True); open(P_+'/cv/Curves.java','w').write(src); r=subprocess.run(f"cd {P_}/cv && javac -cp {W}/moa.jar:{W}/h Curves.java",shell=True,capture_output=True,text=True); print(r.stderr[-900:])
print(subprocess.run(f"grep -oE 'static int K *=[^;]*|int K=[^;]*|K=[0-9]+' {W}/E.java | head",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 60 ====


d_=pd.read_csv(P_+'/ctl0.csv',nrows=1)
open(P_+'/l_over.txt','w').write(open(W+'/l_blk.txt').read())
chain=f"""while kill -0 {bg.pid} 2>/dev/null; do sleep 1; done
cd {W}
java -Xmx3g -cp {W}/moa.jar:{W}/h:{P_}/cv Curves list2.txt {P_}/curves.csv > {P_}/lcv 2>&1
java -Xmx3g -cp moa.jar:h E e2 l_blk.txt {P_}/e2_B120.csv 10000 10000 2000 1 - 120 > {P_}/lb 2>&1
"""
open(P_+'/chain.sh','w').write(chain); ch=subprocess.Popen(['bash',P_+'/chain.sh'],start_new_session=True)
# --- block-permutation CUSUM test (Kirch type) on the positive-control streams
def rate(pat,n=40000):
    i=np.arange(n)
    return {'none':np.full(n,.2),'double':np.where(i<n//2,.2,.4),'steps':.1*(1+4*i//n),'alt5000':np.where((i//5000)%2==0,.2,.4),'alt2000':np.where((i//2000)%2==0,.2,.3)}[pat]
def stat(x,bl):   # max |S_k - k/n S_n| ; on block sums (block ends) for observed and permuted alike
    s=x.reshape(len(x),-1,bl).sum(2); s=s-s.mean(1,keepdims=True); return np.abs(s.cumsum(1)).max(1)
rg=np.random.default_rng(4); out=[]
for pat in ('none','double','steps','alt5000','alt2000'):
    r=rate(pat)
    for rho in (0,.6):
        S=400; u=rg.random((S,40000)); keep=rg.random((S,40000))<rho; keep[:,0]=False
        idx=np.where(keep,0,np.arange(40000)); idx=np.maximum.accumulate(idx,axis=1); e=(np.take_along_axis(u,idx,1)<r).astype(np.int16)
        for bl in (50,200,1000):
            b=e.reshape(S,-1,bl).sum(2).astype(float); b-=b.mean(1,keepdims=True); o=np.abs(b.cumsum(1)).max(1); ge=np.zeros(S)
            for _ in range(199): ge+=np.abs(rg.permuted(b,axis=1).cumsum(1)).max(1)>=o-1e-9
            out.append((pat,rho,bl,((ge+1)/200<=.05).mean()*100))
K_=pd.DataFrame(out,columns=['pattern','rho','block','flagged']); K_.to_csv('E4_block_permutation_cusum.csv',index=False); print(K_.pivot(index=['rho','pattern'],columns='block',values='flagged').round(1).to_string())

# ==== recorded cell 61 ====


g1=pd.read_csv('E1_false_alarm_rates.csv'); V=pd.read_csv('E1_variance_ratio_by_horizon.csv'); V.columns=[int(c) if c.isdigit() else c for c in V.columns]; hs=[2,5,10,20,30,50,100,200,300,500,1000]
G=g1.merge(V,on=['p','form','kappa']); G=G[G.det!='GMA']; G['y']=np.log2(G.FAR_per_10k.clip(lower=.02)); ps=(.05,.1,.2,.4)
def des(d,h): l=np.log(d[h].values.astype(float)); return np.column_stack([l,l**2]+[(d.p==q).values.astype(float) for q in ps])
N=pd.read_csv(P_+'/e1_new.csv'); print(len(N),N.cond.nunique()); N=N[N.det!='GMA'].groupby(['cond','det']).alarms.mean().div(5).reset_index(name='FAR'); rows=[]
for c in N.cond.unique():
    p=float(c.split('_')[1][1:]); x=np.fromfile(f'{P_}/s3/{c}.bin',np.uint8).reshape(200,50000); cs=np.cumsum(np.pad(x.astype(float),((0,0),(1,0))),axis=1); p0=x.mean(); rows.append(dict(cond=c,p=p,**{h:((cs[:,h::h]-cs[:,:-h:h]-h*p0)**2).mean()/(h*p0*(1-p0)) for h in hs}))
N=N.merge(pd.DataFrame(rows),on='cond'); N['form']=N.cond.str[:2]; N['y']=np.log2(N.FAR.clip(lower=.02)); LMd=G[G.form=='LM']
FZ=dict(ADWIN=200,CUSUM=500,DDM=30,EDDM=30,EWMA=2,PH=1000,RDDM=20,SEED=50,STEPD=20); FZ['HDDM-A']=10; FZ['HDDM-W']=20; DEF={'STEPD':30,'EWMA':5,'HDDM-W':20}
res=[];det_=[]
for d,tr0 in G.groupby('det'):
    tr=tr0[tr0.form!='LM']; te=N[N.det==d]; te=te[te.FAR>=.1]
    def err(h,te=te): b=np.linalg.lstsq(des(tr,h),tr.y,rcond=None)[0]; return te.y.values-des(te,h)@b
    E_={k:err(h) for k,h in dict(frozen=FZ[d],long=1000,common=30).items()}; r=dict(det=d,h=FZ[d],n=len(te),**{k:np.median(np.abs(v)) for k,v in E_.items()}); 
    r['best_h']=min(hs,key=lambda h:np.median(np.abs(err(h)))); r['best']=min(np.median(np.abs(err(h))) for h in hs)
    if d in DEF: r['definition']=np.median(np.abs(err(DEF[d]))); lm=LMd[(LMd.det==d)&(LMd.FAR_per_10k>=.1)]; r['def_LM']=np.median(np.abs(err(DEF[d],lm))); r['long_LM']=np.median(np.abs(err(1000,lm)))
    res.append(r); det_+= [dict(det=d,cond=c,form=f,FAR=a,frozen=x,long=y,common=z) for c,f,a,x,y,z in zip(te.cond,te.form,te.FAR,E_['frozen'],E_['long'],E_['common'])]
HT=pd.DataFrame(res); D2=pd.DataFrame(det_); print(HT.round(2).to_string()); print('wins frozen<long:',(HT.frozen<HT.long)[HT.h!=1000].sum(),'of 10; frozen<common',(HT.frozen<HT.common).sum()); print('factor medians',{k:round(2**HT[k].median(),2) for k in('frozen','long','common')}); print((D2.assign(**{k:D2[k].abs() for k in('frozen','long','common')}).groupby('form')[['frozen','long','common']].median().pipe(lambda x:2**x)).round(2)); print(D2.groupby(['form','det']).frozen.median().unstack(0).round(2).join(D2.groupby(['form','det']).long.median().unstack(0).round(2),rsuffix='_1000'))
HT.to_csv('E1_horizon_test.csv',index=False); D2.to_csv('E1_horizon_test_by_condition.csv',index=False)
print(subprocess.run(f"wc -l {P_}/curves.csv; cat {P_}/lcv | tail -2",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 62 ====


rows=[]
for c in N.cond.unique():
    p=float(c.split('_')[1][1:]); x=np.fromfile(f'{P_}/s3/{c}.bin',np.uint8).reshape(200,50000); cs=np.cumsum(np.pad(x.astype(float),((0,0),(1,0))),axis=1); p0=x.mean(); r={'cond':c,'p':p}; r.update({h:((cs[:,h::h]-cs[:,:-h:h]-h*p0)**2).mean()/(h*p0*(1-p0)) for h in hs}); rows.append(r)
N=N.merge(pd.DataFrame(rows),on='cond'); N['form']=N.cond.str[:2]; N['y']=np.log2(N.FAR.clip(lower=.02)); LMd=G[G.form=='LM']
FZ={'ADWIN':200,'CUSUM':500,'DDM':30,'EDDM':30,'EWMA':2,'PH':1000,'RDDM':20,'SEED':50,'STEPD':20,'HDDM-A':10,'HDDM-W':20}; DEF={'STEPD':30,'EWMA':5,'HDDM-W':20}
res=[];det_=[]
for d,tr0 in G.groupby('det'):
    tr=tr0[tr0.form!='LM']; te=N[N.det==d]; te=te[te.FAR>=.1]
    def err(h,te=te): b=np.linalg.lstsq(des(tr,h),tr.y,rcond=None)[0]; return te.y.values-des(te,h)@b
    E_={k:err(h) for k,h in dict(frozen=FZ[d],long=1000,common=30).items()}; r=dict(det=d,h=FZ[d],n=len(te),**{k:np.median(np.abs(v)) for k,v in E_.items()})
    r['best_h']=min(hs,key=lambda h:np.median(np.abs(err(h)))); r['best']=min(np.median(np.abs(err(h))) for h in hs)
    if d in DEF: r['definition']=np.median(np.abs(err(DEF[d]))); lm=LMd[(LMd.det==d)&(LMd.FAR_per_10k>=.1)]; r['def_LM']=np.median(np.abs(err(DEF[d],lm))); r['long_LM']=np.median(np.abs(err(1000,lm)))
    res.append(r); det_+= [dict(det=d,cond=c,form=f,FAR=a,frozen=x,long=y,common=z) for c,f,a,x,y,z in zip(te.cond,te.form,te.FAR,E_['frozen'],E_['long'],E_['common'])]
HT=pd.DataFrame(res); D2=pd.DataFrame(det_); print(HT.round(2).to_string()); print('wins frozen<long:',(HT.frozen<HT.long)[HT.h!=1000].sum(),'of 10; frozen<common',(HT.frozen<HT.common).sum()); print('factor medians',{k:round(2**HT[k].median(),2) for k in('frozen','long','common')}); Q_=D2.copy(); Q_[['frozen','long','common']]=Q_[['frozen','long','common']].abs(); print((2**Q_.groupby('form')[['frozen','long','common']].median()).round(2)); print(D2.groupby(['form','det'])[['frozen','long']].median().unstack(0).round(2).to_string())
HT.to_csv('E1_horizon_test.csv',index=False); D2.to_csv('E1_horizon_test_by_condition.csv',index=False)
print(subprocess.run(f"wc -l {P_}/curves.csv; tail -2 {P_}/lcv",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 63 ====


import warnings; warnings.filterwarnings('ignore')
kt=lambda a,b:kendalltau(a,b)[0]
D9=['ADWIN','CUSUM','DDM','HDDM-A','HDDM-W','PH','RDDM','SEED','STEPD']; MD={'Electricity':2500,'NOAA':1500,'Rialto':2500,'Covtype':2500}; CU={}
for ds,H in MD.items():
    L_=[]
    for f in ([f'e3_{ds}_A.csv'] if ds in('Electricity','NOAA') else [f'e3_{ds}_A.csv',f'e3_{ds}T_A.csv']):
        t=pd.read_csv(W+'/m/'+f,dtype={'alarms':str}); L_.append(t[t.arm.isin(list('ABC'))&t.det.isin(D9)])
    t=pd.concat(L_); hit=[];fp=[];dl=[]
    for s,o in zip(t.alarms,t.onset):
        a=np.array(s.split(),int) if isinstance(s,str) else np.array([],int); k=(a>=o)&(a<=o+H); hit.append(k.any()); fp.append((~k).sum()); dl.append(a[k][0]-o if k.any() else np.nan)
    t['hit']=hit;t['fp']=fp;t['dl']=dl
    for (o,arm),g in t.groupby(['order','arm']):
        u=g.set_index(['trial','type','det']); CU[ds,o,arm]=[u[c].unstack('det')[D9].values.reshape(50,4,9).astype(float) for c in('hit','fp','dl')]
def M_(c,ix,H):
    h,fp,dl=[z[ix].reshape(-1,9) for z in c]; H_=h.sum(0); ap=np.where(H_>0,H_/np.maximum(H_+fp.sum(0),1),0); return h.mean(0)*ap*(1-np.where(H_>0,np.nansum(dl,0)/np.maximum(H_,1),H)/H)
full=np.arange(50); mr=lambda o,a,ixs,DS:np.mean([rankdata(-M_(CU[d,o,a],ixs[d],MD[d])) for d in DS],0)
s3=pd.read_csv('E3_scores.csv'); chk=s3[(s3.ds=='NOAA')&(s3.order=='O')&(s3.arm=='C')].set_index('det').M[D9].values; print('check vs saved',np.abs(chk-M_(CU['NOAA','O','C'],full,1500)).max())
rg=np.random.default_rng(11); rows=[]; T3=['Electricity','NOAA','Rialto']; F={d:full for d in MD}
def bcci(t0,b):
    b=np.sort(b); z=norm.ppf(np.clip((np.sum(b<t0)+.5*np.sum(b==t0))/len(b),1/len(b)/2,1-1/len(b)/2)); return np.quantile(b,[norm.cdf(2*z-1.96),norm.cdf(2*z+1.96)])
for lab,DS in (('three',T3),('four',list(MD))):
  for a in 'ABC':
    t0=kt(mr('P',a,F,DS),mr('O',a,F,DS)); c={'P':[],'O':[],}; b=[]
    for _ in range(300):
        p={d:rg.permutation(50) for d in DS}; i1={d:p[d][:25] for d in DS}; i2={d:p[d][25:] for d in DS}
        for o in 'PO': c[o].append(kt(mr(o,a,i1,DS),mr(o,a,i2,DS)))
    for _ in range(500): i1={d:rg.integers(0,50,50) for d in DS}; i2={d:rg.integers(0,50,50) for d in DS}; b.append(kt(mr('P',a,i1,DS),mr('O',a,i2,DS)))
    loo=[kt(mr('P',a,F,[x for x in DS if x!=d]),mr('O',a,F,[x for x in DS if x!=d])) for d in DS]
    rows.append(dict(sets=lab,arm=a,tau=t0,loo_min=min(loo),loo_max=max(loo),ceil_shuf=np.mean(c['P']),ceil_orig=np.mean(c['O'])))
  rows.append(dict(sets=lab,arm='C vs block',tau=kt(mr('P','C',F,DS),mr('B','C',F,DS)))); rows.append(dict(sets=lab,arm='A shuf, C orig',tau=kt(mr('P','A',F,DS),mr('O','C',F,DS))))
E3N=pd.DataFrame(rows); print(E3N.round(2).to_string()); E3N.to_csv('E3_temporal_datasets.csv',index=False)
per=[]
for d in MD:
  for a in 'ABC':
    cs=[]
    for _ in range(200): p=rg.permutation(50); cs.append(np.mean([kt(M_(CU[d,o,a],p[:25],MD[d]),M_(CU[d,o,a],p[25:],MD[d])) for o in 'PO']))
    per.append((d,a,kt(M_(CU[d,'P',a],full,MD[d]),M_(CU[d,'O',a],full,MD[d])),np.mean(cs)))
per=pd.DataFrame(per,columns=['ds','arm','tau','ceil']); print(per.round(2).pivot(index='ds',columns='arm').to_string()); per.to_csv('E3_per_dataset_ceilings.csv',index=False)
for a in 'ABC': print(a,'winner 3 sets shuf',D9[int(np.argmin(mr('P',a,F,T3)))],'orig',D9[int(np.argmin(mr('O',a,F,T3)))])
print('mean ranks arm B four sets'); print(pd.DataFrame({o:mr(o,'B',F,list(MD)) for o in 'PO'},index=D9).T.round(2).to_string())
# Kirch-type test on public error sequences
def kt_test(e,bl,S=999):
    n_=len(e)//bl*bl; b=e[:n_].reshape(-1,bl).sum(1).astype(float); b-=b.mean(); o=np.abs(b.cumsum()).max(); return (1+sum(np.abs(rg.permutation(b).cumsum()).max()>=o-1e-9 for _ in range(S)))/(S+1)
pub=[]
for d in ['Airlines','Electricity','Jiaolong','KDD99','Rialto','NOAA']:
    for l in ('HT','NB','LR'):
        e=np.frombuffer(open(f'{W}/o/e4_{d}.csv.{l}.err','rb').read(),np.uint8); pub.append((d,l,len(e),e.mean(),*[kt_test(e,b) for b in (200,1000)]))
pub=pd.DataFrame(pub,columns=['stream','learner','n','err','p200','p1000']); print(pub.round(3).to_string()); pub.to_csv('E4_public_streams_cusum.csv',index=False)
print(subprocess.run(f"wc -l {P_}/curves.csv",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 64 ====

print(1)

# ==== recorded cell 65 ====

print(bg.wait()); time.sleep(8); print(subprocess.run(f"cat {P_}/lcv {P_}/lh; ls -la {P_}/curves.csv; pgrep -fa Curves | cut -c1-80",shell=True,capture_output=True,text=True).stdout)
# bias-corrected intervals for E2 on nine detectors
DET=sorted(['ADWIN','CUSUM','DDM','GMA','HDDM-A','HDDM-W','PH','RDDM','SEED','STEPD']); e2=pd.read_csv(W+'/m/e2.csv'); e2['hit']=e2.delay>0; conds=sorted(e2.cond.unique()); dep=[c for c in conds if c[:2]!='ID']; idc=lambda c:'ID_'+c.split('_')[1]+'_k1'
C2={}
for (arm,c),h in e2.groupby(['arm','cond']):
    u=h.set_index(['rep','variant','det']); f=lambda k:u[k].unstack('det')[D9].values.reshape(-1,6,9).astype(float); C2[arm,c]=(f('hit'),f('fa'),f('delay'))
def comp(c,ix,what='M',H=2000):
    h,fa,dl=[z[ix] for z in c]; n_=h.shape[0]*6; H_=h.sum((0,1)); td=H_/n_
    if what=='TDR': return td
    ap=np.where(H_>0,H_/np.maximum(H_+fa.sum((0,1)),1),0); return td*ap*(1-np.where(H_>0,(dl*h).sum((0,1))/np.maximum(H_,1),H)/H)
PAIR={'A-A':('A','A'),'B-B':('B','B'),'C-C':('C','C'),'A-C':('A','C')}
def T(ix,what):
    S={k:comp(v,ix[k[1]],what) for k,v in C2.items()}; o={n:np.mean([kt(S[x,idc(c)],S[y,c]) for c in dep]) for n,(x,y) in PAIR.items()}; o['H3']=np.mean([kt(S['A',c],S['C',c]) for c in dep])
    for a in 'AC': o['loss '+a]=np.mean([1-S['C',c][np.argmax(S[a,idc(c)])]/S['C',c].max() for c in dep])
    return o
full1={c:np.arange(100) for c in conds}; rr=[]
for what in('M','TDR'):
    t0=T(full1,what); b=pd.DataFrame([T({c:rg.integers(0,100,100) for c in conds},what) for _ in range(600)])
    for k in t0: lo,hi=bcci(t0[k],b[k].values); rr.append(dict(score=what,cmp=k,est=t0[k],lo_bc=lo,hi_bc=hi,lo_pct=b[k].quantile(.025),hi_pct=b[k].quantile(.975),boot_mean=b[k].mean()))
BC=pd.DataFrame(rr); print(BC.round(3).to_string()); BC.to_csv('E2_rank_agreement_bias_corrected.csv',index=False)

# ==== recorded cell 66 ====

print(BC.round(3).to_string())

# ==== recorded cell 67 ====


z=g1[(g1.p==.2)&(g1.kappa.isin([1,4]))&g1.form.isin(['ID','MK'])].pivot(index='det',columns='form',values='FAR_per_10k'); z['ratio']=z.MK/z.ID; z['diff']=z.MK-z.ID; print(z.round(3).sort_values('ratio').to_string())
r=[]
for p in ps:
    y=g1[(g1.p==p)&(g1.kappa.isin([1,4]))&g1.form.isin(['ID','MK'])].pivot(index='det',columns='form',values='FAR_per_10k').drop('GMA'); d=(y.MK-y.ID); r.append((p,d.min(),d.idxmin(),d.median(),d.max(),d.idxmax()))
print(r)
q=s3[s3.ds.isin(T3)]; print(q[q.order.isin(['P','O'])].groupby(['arm','order']).FAR.median().round(2)); print(q[q.order.isin(['P','O'])].groupby(['arm','order','det']).FAR.mean().unstack(0).round(1).head(0))
print(subprocess.run(f"tail -1 {P_}/curves.csv; date",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 68 ====


cv=pd.read_csv(P_+'/curves.csv'); print(len(cv),cv.cond.nunique(),cv.groupby('cond').rep.nunique().unique()); dc=[f'd{i}' for i in range(6)]
cv['far']=(cv.fc+cv.fa)/2; cv['tp']=(cv[dc]>0).sum(axis=1); cv['ds']=cv[dc].clip(lower=0).sum(axis=1)
a=cv.groupby(['cond','det','g'])[['far','tp','ds']].sum().reset_index()
def at(x,t=1.0):
    x=x.sort_values('g'); far=x.far.values/100; tdr=x.tp.values/600; dl=np.where(x.tp>0,x.ds/x.tp.clip(lower=1),2000.); far=np.minimum.accumulate(far)
    if far.min()>t: return (np.nan,np.nan,far.min(),True)
    if far.max()<t: i=0; return (tdr[0],dl[0],far[0],False)
    j=int(np.argmax(far<=t)); 
    if far[j]==t or j==0: return (tdr[j],dl[j],t,False)
    lo,hi=max(far[j],.005),far[j-1]; w=(np.log(hi)-np.log(t))/(np.log(hi)-np.log(lo)); return (tdr[j-1]*(1-w)+tdr[j]*w,dl[j-1]*(1-w)+dl[j]*w,t,False)
EQ=pd.DataFrame([(c,d,*at(x)) for (c,d),x in a.groupby(['cond','det'])],columns=['cond','det','TDR','delay','far','unreach']); EQ['M']=EQ.TDR*EQ.TDR/(EQ.TDR+1)*(1-EQ.delay/2000); EQ.to_csv('E2_equal_false_alarm_rate.csv',index=False)
print('unreachable',EQ[EQ.unreach].groupby('det').cond.apply(list).to_dict()); Tt=EQ.pivot(index='cond',columns='det',values='TDR'); Mt=EQ.pivot(index='cond',columns='det',values='M'); Dt=EQ.pivot(index='cond',columns='det',values='delay')
print('dep means'); print(pd.DataFrame({'TDR':Tt.loc[dep].mean(),'delay':Dt.loc[dep].mean(),'M':Mt.loc[dep].mean()}).round(3).to_string())
SA={c:pd.Series(comp(C2['A',c],full1[c]),D9) for c in conds}; ST={c:pd.Series(comp(C2['A',c],full1[c],'TDR'),D9) for c in conds}
def summ(Dv):
    o={}
    for nm,pick in (('default independent, composite',lambda c:SA[idc(c)].idxmax()),('equal-rate independent, composite',lambda c:Mt.loc[idc(c),D9].idxmax()),('equal-rate independent, detection',lambda c:Tt.loc[idc(c),D9].idxmax())):
        lM=[];lT=[];pk=[]
        for c in dep:
            p=pick(c); pk.append(p); m=Mt.loc[c,D9]; t=Tt.loc[c,D9]; lM.append(1-m[p]/m.max()); lT.append(1-t[p]/t.max())
        o[nm]=(round(np.mean(lM),3),round(np.max(lM),3),round(np.mean(lT),3),round(np.max(lT),3),pd.Series(pk).value_counts().to_dict())
    return o
for k,v in summ(D9).items(): print(k,'| loss composite mean,max',v[0],v[1],'| loss detection mean,max',v[2],v[3],v[4])
print('winners M',Mt.loc[dep,D9].idxmax(axis=1).value_counts().to_dict(),'winners TDR',Tt.loc[dep,D9].idxmax(axis=1).value_counts().to_dict(),'ind',Mt.loc[list({idc(c) for c in dep}),D9].idxmax(axis=1).to_dict())
fi=lambda s:s.fillna(0)
for nm,tb in (('M',Mt),('TDR',Tt)):
    print(nm,'tau equal ind-dep',round(np.mean([kt(fi(tb.loc[idc(c),D9]),fi(tb.loc[c,D9])) for c in dep]),3),'default ind vs equal dep',round(np.mean([kt((SA if nm=='M' else ST)[idc(c)],fi(tb.loc[c,D9])) for c in dep]),3),'default dep vs equal dep',round(np.mean([kt((SA if nm=='M' else ST)[c],fi(tb.loc[c,D9])) for c in dep]),3))
print(Tt.loc[[c for c in conds if 'p0.2' in c]].round(2).to_string())
# decomposition: SEED vs CUSUM
print('SEED vs best at equal rate TDR', (Tt.loc[dep,'SEED']).mean(), Tt.loc[dep,'CUSUM'].mean())

# ==== recorded cell 69 ====


gs=np.arange(0,129,4); ALL=DET; arr={}
for c,h in cv.groupby('cond'):
    Z=np.zeros((3,100,10,len(gs))); di=h.det.map({d:i for i,d in enumerate(ALL)}).values; gi=(h.g.values//4)
    for k,col in enumerate(('far','tp','ds')): Z[k,h.rep.values,di,gi]=h[col].values
    arr[c]=Z
def eq(c,ix):
    S=arr[c][:,ix].sum(1); R_=len(ix); out=np.zeros((2,10))
    for d in range(10):
        far=np.minimum.accumulate(S[0,d])/R_; t_=S[1,d]/(6*R_); dl=np.where(S[1,d]>0,S[2,d]/np.maximum(S[1,d],1),2000.)
        if far[-1]>1: continue
        if far[0]<1: j=0;w=0;v=(t_[0],dl[0])
        else:
            j=int(np.argmax(far<=1)); lo,hi=max(far[j],.005),far[j-1]; w=np.log(hi)/(np.log(hi)-np.log(lo)) if hi>lo else 1; v=(t_[j-1]*(1-w)+t_[j]*w,dl[j-1]*(1-w)+dl[j]*w)
        out[0,d]=v[0]; out[1,d]=v[0]**2/(v[0]+1)*(1-v[1]/2000)
    return out
i9=[ALL.index(d) for d in D9]; iC=D9.index('CUSUM')
def run(ix):
    Q={c:eq(c,ix[c])[:,i9] for c in conds}; A_={c:comp(C2['A',c],ix[c]) for c in {idc(c) for c in dep}}; o={}
    for k,n_ in ((0,'TDR'),(1,'M')):
        o['tau equal '+n_]=np.mean([kt(Q[idc(c)][k],Q[c][k]) for c in dep]); o['loss default pick '+n_]=np.mean([1-Q[c][k][np.argmax(A_[idc(c)])]/Q[c][k].max() for c in dep]); o['loss equal pick '+n_]=np.mean([1-Q[c][k][np.argmax(Q[idc(c)][k])]/Q[c][k].max() for c in dep]); o['CUSUM wins '+n_]=sum(np.argmax(Q[c][k])==iC for c in dep)
    o['default ind vs equal dep M']=np.mean([kt(A_[idc(c)],Q[c][1]) for c in dep]); return o
f1={c:np.arange(100) for c in conds}; t0=run(f1); b=pd.DataFrame([run({c:rg.integers(0,100,100) for c in conds}) for _ in range(400)]); rr=[]
for k in t0: lo,hi=bcci(t0[k],b[k].values); rr.append((k,t0[k],lo,hi,b[k].quantile(.025),b[k].quantile(.975)))
EQB=pd.DataFrame(rr,columns=['stat','est','lo','hi','lo_pct','hi_pct']); print(EQB.round(3).to_string()); EQB.to_csv('E2_equal_rate_summary.csv',index=False)
sp=[]
for _ in range(100):
    p={c:rg.permutation(100) for c in conds}; sp.append([np.mean([kt(eq(c,p[c][:50])[k][i9],eq(c,p[c][50:])[k][i9]) for c in conds]) for k in (0,1)])
print('ceiling TDR,M',np.mean(sp,0).round(3))
t9={c:eq(c,f1[c])[1][i9] for c in conds}; print('mean rank, equal rate: independent / dependent'); print(pd.DataFrame({'ind':np.mean([rankdata(-t9[c]) for c in conds if c[:2]=='ID'],0),'dep':np.mean([rankdata(-t9[c]) for c in dep],0),'TDR':np.mean([eq(c,f1[c])[0][i9] for c in dep],0)},index=D9).round(2).to_string())
k_=pd.DataFrame({'k':[int(c.split('_k')[1]) for c in dep],'t':[kt(t9[idc(c)],t9[c]) for c in dep]}).groupby('k').t.mean(); print(k_.round(2).to_dict()); print(subprocess.run(f"ls -la {P_}/e2_B120.csv; date",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 70 ====

b2=pd.read_csv(P_+'/e2_B120.csv'); print(b2.columns.tolist(), b2.cond.unique(), b2.arm.unique(), b2.rep.nunique())
cc=b2.cond.unique()
o=[]
for nm,dd in (('R30',e2),('R120',b2)):
    q=dd[dd.cond.isin(cc)&(dd.arm=='C')&dd.det.isin(D9)]
    f=q.groupby(['cond','det']).fa.sum().unstack(0)
    print(nm, 'n rows',len(q)); print((f/ (q.groupby(['cond','det']).size().unstack(0))*1).round(3).to_string())
f=lambda dd:dd[dd.cond.isin(cc)&(dd.arm=='C')&dd.det.isin(D9)].groupby(['cond','det']).FAR.mean().unstack(0) if 'FAR' in dd else None
print(f(e2)); print(f(b2))
import inspect
print(subprocess.run(f"ls WORK/sn WORK/drift-detector-code-and-results WORK/drift-detector-code-and-results/*; wc -w WORK/sn/*.md WORK/sn/abstract.txt",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 71 ====


k=pd.read_csv('E4_public_streams_cusum.csv'); print((k.p200<.05).sum(),(k.p1000<.05).sum())
from statsmodels.stats.multitest import multipletests as mt
E1

# ==== recorded cell 72 ====


def bh(p,q=.05):
    p=np.sort(np.array(p)); m=len(p); ok=p<=q*np.arange(1,m+1)/m; return (np.max(np.nonzero(ok)[0])+1) if ok.any() else 0
print('BH',bh(k.p200),bh(k.p1000)); print(s3.columns.tolist(), s3.ds.unique(), s3.order.unique(), s3.shape)
import glob
print([n for n in globals() if n.startswith('T3') or n in('s3','q3','mrk')])
h=pd.read_csv('E1_horizon_test_by_condition.csv'); h['ae']=1
g_=h.copy()
for c in('frozen','long','common'): g_[c]=2**g_[c].abs()
print(g_.groupby('det')[['frozen','long','common']].median().round(2)); print(g_.groupby('form')[['frozen','long','common']].median().round(2)); print((h.groupby(['form','det']).frozen.median()).unstack(0).round(2))
med=g_.groupby('det')[['frozen','long','common']].median(); print(med.median(), med.agg(['min','max']))
b2=pd.read_csv(P_+'/e2_B120.csv'); print(len(b2), b2.groupby('cond').rep.nunique())

# ==== recorded cell 73 ====


import inspect
src=[c for c in (globals().get('In') or []) ]
for n,v in list(globals().items()):
    if callable(v) and hasattr(v,'__code__') and n in('kstat','cus','kirch','pv','cstat','blockperm','bp','test','ktest','stat'): 
        try: print(n, inspect.getsource(v))
        except Exception as ex: print(n,ex)
def mr(a,o,dss):
    return pd.DataFrame({d:(-s3[(s3.ds==d)&(s3.arm==a)&(s3.order==o)].set_index('det').M[D9]).rank() for d in dss}).mean(axis=1)
def cmpx(x,y,dss): return kt(mr(*x,dss),mr(*y,dss))
o=[]
for lab,x,y in(('A P-O',('A','P'),('A','O')),('B P-O',('B','P'),('B','O')),('C P-O',('C','P'),('C','O')),('C P-B',('C','P'),('C','B')),('A P-C O',('A','P'),('C','O'))):
    lo=[cmpx(x,y,[d for d in T3 if d!=q]) for q in T3]; o.append((lab,cmpx(x,y,T3),min(lo),max(lo),*[cmpx(x,y,[d]) for d in T3],cmpx(x,y,['Covtype'])))
t8=pd.DataFrame(o,columns=['cmp','three','lo','hi',*T3,'Covtype']); print(t8.round(2).to_string()); t8.to_csv('E3_table8_temporal.csv',index=False)
for a in 'ABC': print(a,[ (o_,mr(a,o_,T3).sort_values().head(2).round(2).to_dict()) for o_ in 'PO'])
print(Tt.loc[dep].groupby([int(c.split('_k')[1]) for c in dep]).mean().round(2).T.to_string())
eq4=[]
print(subprocess.run("grep -rn 'cusum\\|permut' WORK/results/../log.md | tail -20 | cut -c1-600; ls WORK | head",shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 74 ====


def ov():
    b2=pd.read_csv(P_+'/e2_B120.csv'); out=[]
    b2=b2[b2.cond!='cond']; 
    for c_,h in b2.groupby('cond'):
        if h.rep.nunique()<100: print(c_,h.rep.nunique()); continue
        for nm,dd in(('30',e2),('120',b2)):
            q=dd[(dd.cond==c_)&dd.det.isin(D9)&(dd.variant==0)]
            f=q.groupby(['arm','det']).fa.mean().unstack(0).astype(float); out.append((c_,nm,*f.median()))
            print(c_,nm,f.round(2).T.to_string())
    print(pd.DataFrame(out,columns=['cond','R','A','B','C']).round(3)); return out
ov();

# ==== recorded cell 75 ====

ov(); b2=pd.read_csv(P_+'/e2_B120.csv')
rr=[]
for nm,dd in ((30,e2),(120,b2)):
    q=dd[dd.cond.isin(b2.cond.unique())&dd.det.isin(D9)&(dd.variant==0)&dd.arm.isin(['B','C'])]; g=q.groupby(['cond','arm','det']).fa.mean().reset_index(); g['resamples']=nm; rr.append(g)
OV=pd.concat(rr); OV.to_csv('E2_more_resamples.csv',index=False); z=OV[OV.arm=='C'].groupby('resamples').fa; print(z.median(),z.mean())
p=OV[OV.arm=='C'].pivot_table(index=['cond','det'],columns='resamples',values='fa'); print((p[120]-p[30]).describe())

# ==== recorded cell 76 ====

import subprocess,os
D='WORK/.cache/ins'; os.makedirs(D,exist_ok=True)
def sh(c): r=subprocess.run(c,shell=True,capture_output=True,text=True); return (r.stdout+r.stderr)[-6000:]
print(sh(f"cd {D}; curl -sSfL -o a1.csv https://raw.githubusercontent.com/durga256/OnlineLearning_ML/master/INSECTS-abrupt_balanced_norm.csv; ls -la; wc -l a1.csv; head -c 600 a1.csv; echo; tail -c 200 a1.csv; sha256sum a1.csv"))
print('W' in globals(), 'C2' in globals())

# ==== recorded cell 77 ====

import subprocess,os
D='WORK/.cache/ins'
def sh(c): r=subprocess.run(c,shell=True,capture_output=True,text=True); return (r.stdout+r.stderr)[-7000:]
print(sh(f"cd {D}; curl -sSfL https://raw.githubusercontent.com/w4k2/stream-learn/master/strlearn/streams/benchmarks/Insects.py | cut -c1-260 | head -60 || curl -sSfL https://raw.githubusercontent.com/w4k2/stream-learn/main/strlearn/streams/benchmarks/Insects.py | head -60"))
for f in ['INSECTS-abrupt_imbalanced_norm','INSECTS-abrupt_balanced_norm','INSECTS-gradual_imbalanced_norm','INSECTS-gradual_balanced_norm']:
    print(f,sh(f"cd {D}; curl -sSfL -o {f}.arff https://raw.githubusercontent.com/w4k2/stream-datasets/refs/heads/main/{f}.arff; ls -la {f}.arff; grep -vc '^@' {f}.arff; head -c 200 {f}.arff"))

# ==== recorded cell 78 ====


import numpy as np, pandas as pd, subprocess, os, time, datetime, re
from scipy.stats import kendalltau, rankdata, norm
E='WORK/.cache/e/'; P_='WORK/.cache/pc'; R4='WORK/.cache/r4/'; os.makedirs(R4+'s',exist_ok=True)
open('Round3_protocol.txt','w').write(f'''Analyses fixed before they were run
A. New drift types in E2. Same histories, seeds and 26 conditions as E2. Six new changes per stream:
   rise of 100% for 500 and for 1,000 instances, then return; rise of 50% for 500 and for 1,000, then return;
   lasting rise of 10%, abrupt and over 1,000 instances.
   Detectors are compared at exactly 1 false alarm per 10,000, by the interpolation already used.
   Primary detection for temporary rises: an alarm before the rise ends. Secondary: an alarm within 2,000 instances.
   Lasting rises: an alarm within 2,000 instances. Outcomes: first place per condition, margin of CUSUM to the next detector.
B. Arm C overshoot. At the median Arm C threshold of each condition and detector, alarms are counted on fresh windows of 10,000
   (first 100 sequences of E1, same generator) and on one block resample of each window (automatic block length).
   If joins between blocks cause the overshoot, the ratio of the two rates is near the overshoot itself.
C. INSECTS. Streams: abrupt balanced (52,848; documented changes 14352, 19500, 33240, 38682, 39510) and the first 71,006 instances of
   abrupt imbalanced (first documented change 83859). Learners HT, NB, LR as in E4, never reset.
   Stretches of the balanced stream with at least 13,000 instances: skip 3,000, calibrate on 5,000, evaluate the rest.
   Imbalanced: skip 3,000, calibrate on 10,000, evaluate the rest. Arms A, B, C, target 1 per 10,000, 30 resamples.
   Also reported: lag-1 autocorrelation and variance ratios of the errors, and the block-permutation test of a constant error rate.
Written {datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S} UTC
''')
# generators as in E2
from scipy.signal import lfilter
def gen(form,a,P,R,rng):
    n=len(P)
    if form in('MK','ID'):
        a=0. if form=='ID' else a; fresh=(rng.random((R,n))<P); keep=rng.random((R,n))<a; keep[:,0]=False
        idx=np.where(keep,0,np.arange(n)); np.maximum.accumulate(idx,axis=1,out=idx); return np.take_along_axis(fresh,idx,1).astype(np.uint8)
    z=norm.isf(P)
    if form=='AR':
        e=rng.standard_normal((R,n))*np.sqrt(1-a*a); e[:,0]/=np.sqrt(1-a*a); x=lfilter([1],[1,-a],e,axis=1)
    else:
        j=np.arange(n+1.); g=.5*((j+1)**(2*a)-2*j**(2*a)+np.abs(j-1)**(2*a)); c=np.r_[g,g[-2:0:-1]]; lam=np.clip(np.fft.fft(c).real,0,None); m=len(c); x=np.empty((R,n),np.float32)
        for i in range(0,R,2):
            q=np.fft.fft(np.sqrt(lam/m)*(rng.standard_normal(m)+1j*rng.standard_normal(m)))[:n]; x[i]=q.real
            if i+1<R: x[i+1]=q.imag
    return (x>z).astype(np.uint8)
par=pd.read_csv(E+'params.csv'); p2=par[par.exp=='E2']; nc=n0=10000; H=2000; F='ID MK AR LM'.split(); L=open(R4+'list.txt','w')
for q in p2.itertuples():
    ip=[.1,.2].index(q.p); s=[21,ip,F.index(q.form),int(q.kappa)]; old=np.fromfile(E+f's2/{q.tag}.bin',np.uint8).reshape(100,-1)[:,:nc+n0]; post=[]
    for d,dur,wd in [(1.,500,0),(1.,1000,0),(.5,500,0),(.5,1000,0),(.1,H,0),(.1,H,1000)]:
        t=np.arange(H); r=np.where(t<dur,d,0)*(np.minimum(1,(t+1)/wd) if wd else 1); x=gen(q.form,q.par,np.r_[np.full(nc+n0,q.p),q.p*(1+r)],100,np.random.default_rng(s))
        assert (x[:,:nc+n0]==old).all(),q.tag; post.append(x[:,nc+n0:])
    np.concatenate([old]+post,1).tofile(R4+f's/{q.tag}.bin'); L.write(f'{R4}s/{q.tag}.bin 6 {q.tag}\n')
L.close()
# diagnostic list
m=pd.read_csv(E+'m/e2.csv'); t=m[(m.arm=='C')&(m.variant==0)].groupby(['cond','det']).thr.median().reset_index(); t.to_csv(R4+'thr.csv',index=False,header=False); print(len(t),t.head(3))
open(R4+'Diag.java','w').write('''import java.util.*;import java.io.*;import java.nio.file.*;import java.util.concurrent.*;
public class Diag{public static void main(String[] a)throws Exception{Map<String,List<String[]>> M=new TreeMap<>();for(String l:Files.readAllLines(Paths.get(a[0]))){String[] q=l.split(",");M.computeIfAbsent(q[0],k->new ArrayList<>()).add(q);}
int n=50000,w=10000;List<Callable<String>> J=new ArrayList<>();for(String c:M.keySet()){byte[][] S=E.rd(a[1]+"/"+c+".bin",n);for(int r0=0;r0<100;r0++){final int r=r0;final byte[] x=S[r];J.add(()->{SplittableRandom R=new SplittableRandom(77L*r+c.hashCode());int W=n/w;byte[][] y=new byte[W][];double sb=0;for(int i=0;i<W;i++){double b=E.pw(x,i*w,(i+1)*w);sb+=b/W;y[i]=E.boot(x,i*w,(i+1)*w,b,1,R)[0];}StringBuilder o=new StringBuilder();for(String[] q:M.get(c)){E.Sp s=null;for(E.Sp z:E.T)if(z.n.equals(q[1]))s=z;double v=Double.parseDouble(q[2]);int f=0,g=0;for(int i=0;i<W;i++){f+=E.cnt(E.mk(s,v),x,i*w,(i+1)*w);g+=E.cnt(E.mk(s,v),y[i],0,w);}o.append(c+","+r+","+q[1]+","+f+","+g+","+sb+"\\n");}return o.toString();});}}
E.par(J,a[2],"cond,rep,det,fresh,resampled,block");}}''')
open(R4+'Ins.java','w').write('''import java.util.*;import java.io.*;import java.nio.file.*;import java.util.concurrent.*;
public class Ins{public static void main(String[] a)throws Exception{List<Callable<String>> J=new ArrayList<>();for(String l:Files.readAllLines(Paths.get(a[0]))){String[] q=l.split(" ");byte[] x=Files.readAllBytes(Paths.get(q[0]));int c=Integer.parseInt(q[2]),e=Integer.parseInt(q[3]),z=Integer.parseInt(q[4]);J.add(()->{SplittableRandom R=new SplittableRandom(5000L+q[1].hashCode());double ab=E.pw(x,c,e);byte[][] B=E.boot(x,c,e,1,30,R),C=E.boot(x,c,e,ab,30,R);StringBuilder o=new StringBuilder();for(E.Sp s:E.T)for(int k=0;k<3;k++){int g=k==0?-1:E.match(s,k==1?B:C,1);double v=k==0?s.def:s.g(g);o.append(q[1]+","+s.n+","+"ABC".charAt(k)+","+v+","+ab+","+(z-e)+","+E.cnt(E.mk(s,v),x,e,z)+"\\n");}return o.toString();});}
E.par(J,a[1],"stretch,det,arm,thr,block,n,alarms");}}''')
cp=f'{E}moa.jar:{E}h'
print(subprocess.run(f'cd {R4}; unset _JAVA_OPTIONS JAVA_TOOL_OPTIONS; javac -cp {cp} -d . Diag.java Ins.java 2>&1; ls *.class',shell=True,capture_output=True,text=True).stdout)
env={k:v for k,v in os.environ.items() if k not in('_JAVA_OPTIONS','JAVA_TOOL_OPTIONS')}
open(R4+'go.sh','w').write(f'cd {R4}\njava -Xmx3g -cp {cp}:{P_}/cv Curves list.txt curves.csv\njava -Xmx3g -cp {cp}:. Diag thr.csv {E}s1 diag.csv\necho done\n')
bg=subprocess.Popen(['bash',R4+'go.sh'],stdout=open(R4+'log','w'),stderr=subprocess.STDOUT,env=env,start_new_session=True); print(bg.pid)

# ==== recorded cell 79 ====


D='WORK/.cache/ins/'
b=pd.read_csv(D+'a1.csv'); b.to_csv(D+'bal.csv',index=False,header=False)
ls=[l.strip() for l in open(D+'../../.cache/ins/INSECTS-abrupt_imbalanced_norm.arff') if l.strip() and l[0]!='@' and l[0]!='%']; 
rows=[l.split(',') for l in ls]; ok=[r for r in rows if len(r)==34][:71006]; im=pd.DataFrame(ok); print(len(rows),len(rows[-1]),len(ok),im[33].value_counts().to_dict(),b.Class.value_counts().to_dict())
im[33]=im[33].astype('category').cat.codes; im.to_csv(D+'imb.csv',index=False,header=False); print(im.iloc[:,:33].astype(float).describe().loc[['min','max']].T.describe().loc[['min','max']])
cp=f'{E}moa.jar:{E}h'
for t in('bal','imb'): print(subprocess.run(f'cd {R4}; java -Xmx2g -cp {cp} E e4 {D}{t}.csv INS_{t} 100000 1 {R4}e4_{t}.csv',shell=True,capture_output=True,text=True,env=env).stdout)
er={(t,l):np.fromfile(R4+f'e4_{t}.csv.{l}.err',np.uint8) for t in('bal','imb') for l in('HT','NB','LR')}
def ac1(x): x=x-x.mean(); return (x[1:]*x[:-1]).mean()/(x*x).mean()
def vr(x,h): m=x[:len(x)//h*h].reshape(-1,h).mean(1); return h*m.var(ddof=1)/(x.mean()*(1-x.mean()))
cpn=[14352,19500,33240,38682,39510]
for l in('HT','NB','LR'):
    e_=er['bal',l]; print(l,'mean error each side of changes',[(round(e_[c-1000-1000:c-1000].mean(),3),round(e_[c-1000:c-1000+500].mean(),3)) for c in cpn])
ST=[('bal',0,14352),('bal',19500,33240),('bal',39510,52848),('imb',0,71006)]
for t,a,z in ST:
    for l in('HT','NB','LR'):
        x=er[t,l][a+3000-1000:z-1000].astype(float); print(t,a,l,len(x),'err',round(x.mean(),3),'halves',round(x[:len(x)//2].mean(),3),round(x[len(x)//2:].mean(),3),'r1',round(ac1(x),3),'vr30/100/1000',[round(vr(x,h),2) for h in(30,100,1000)])
print(open(R4+'log').read(), subprocess.run(f'tail -1 {R4}curves.csv; ls /proc/{bg.pid} >/dev/null && echo run',shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 80 ====


with open(R4+'ins.txt','w') as f:
    for t,a,z in ST:
        for l in('HT','NB','LR'):
            s=a+3000-1000; c=s+(10000 if t=='imb' else 5000); f.write(f'{R4}e4_{t}.csv.{l}.err {t}{a}-{l} {s} {c} {z-1000}\n')
print(subprocess.run(f'cd {R4}; java -Xmx2g -cp {cp}:. Ins ins.txt ins.csv 2>&1',shell=True,capture_output=True,text=True,env=env).stdout)
I=pd.read_csv(R4+'ins.csv'); I['far']=1e4*I.alarms/I.n; I['st']=I.stretch.str.split('-').str[0]; D9=sorted(['ADWIN','CUSUM','DDM','HDDM-A','HDDM-W','PH','RDDM','SEED','STEPD'])
q=I[I.det.isin(D9)]; print(q.groupby(['st','arm']).far.agg(['median','mean']).unstack().round(1)); g=q.groupby(['st','arm'])[['alarms','n']].sum(); print((1e4*g.alarms/g.n).unstack().round(2)); print(q.groupby(['stretch','arm'],sort=False).alarms.sum().unstack(), q.groupby('stretch').block.first())
rng=np.random.default_rng(3)
def bp(e,b,n=999):
    s=e[:len(e)//b*b].reshape(-1,b).sum(1).astype(float); s-=s.mean(); t=np.abs(s.cumsum()).max(); p=rng.permuted(np.tile(s,(n,1)),axis=1); return (1+(np.abs(p.cumsum(1)).max(1)>=t-1e-9).sum())/(n+1)
out=[]
for t,a,z in ST:
    for l in('HT','NB','LR'):
        s=a+3000+(10000 if t=='imb' else 5000)-1000; x=er[t,l][s:z-1000]; y=er[t,l][a+2000:z-1000].astype(float); out.append((t,a,l,len(y),y.mean(),y[:len(y)//2].mean(),y[len(y)//2:].mean(),ac1(y),vr(y,30),vr(y,100),vr(y,1000),bp(er[t,l][a+2000:z-1000],50),bp(er[t,l][a+2000:z-1000],200)))
IN=pd.DataFrame(out,columns='stream start learner n error first_half second_half lag1 vr30 vr100 vr1000 p50 p200'.split()); print(IN.round(3).to_string()); IN.to_csv('INSECTS_error_dependence.csv',index=False); I.drop(columns='st').to_csv('INSECTS_alarms.csv',index=False)
print(subprocess.run(f'tail -1 {R4}curves.csv',shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 81 ====


EQ=pd.read_csv('E2_equal_false_alarm_rate.csv',keep_default_na=True); DET=sorted(EQ.det.unique()); conds=sorted(EQ.cond.unique()); dep=[c for c in conds if c[:2]!='ID']; ind=lambda c:'ID_'+c.split('_')[1]+'_k1'
T=EQ.pivot(index='cond',columns='det',values='TDR').fillna(0)[D9]; M=EQ.pivot(index='cond',columns='det',values='M').fillna(0)[D9]
def marg(X,w='CUSUM'):
    o=X.loc[dep].drop(columns=w); return (X.loc[dep,w]/o.max(axis=1)-1), o.idxmax(axis=1)
for n,X in(('M',M),('TDR',T)):
    a,r=marg(X); print(n,'ratio-1 median',a.median().round(3),'range',a.min().round(3),a.max().round(3),'<10%',(a<.1).sum(),r.value_counts().to_dict()); x=1-X.loc[dep].drop(columns='CUSUM').max(axis=1)/X.loc[dep,'CUSUM']; print('   as share of CUSUM',x.median().round(3),(x<.1).sum())
    print('   abs diff',(X.loc[dep,'CUSUM']-X.loc[dep].drop(columns='CUSUM').max(axis=1)).median().round(3))
kt=lambda a,b:kendalltau(a,b)[0]
d8=[d for d in D9 if d!='STEPD']
for n,X in(('M',M),('TDR',T)): print(n,'tau nine',np.mean([kt(X.loc[ind(c)],X.loc[c]) for c in dep]).round(3),'without STEPD',np.mean([kt(X.loc[ind(c),d8],X.loc[c,d8]) for c in dep]).round(3))
e2=m; f=e2[(e2.arm=='C')&(e2.variant==0)&e2.cond.isin(dep)].groupby(['cond','det']).fa.mean(); print('Arm C within .5-1.5:',((f>=.5)&(f<=1.5)).sum(),'within .5-2',((f>=.5)&(f<=2)).sum(),len(f)); fo=f.reset_index(); fo['form']=fo.cond.str[:2]; fo['k']=fo.cond.str.split('_k').str[1].astype(int); print(fo.assign(ok=fo.fa.between(.5,2)).groupby(['form','k']).ok.mean().unstack().round(2)); print(fo[~fo.fa.between(.5,2)].groupby('det').size())
print(subprocess.run(f'tail -1 {R4}curves.csv',shell=True,capture_output=True,text=True).stdout)

# ==== recorded cell 82 ====


DUR=[500,1000,500,1000,2000,2000]; NAME=['+100% for 500','+100% for 1,000','+50% for 500','+50% for 1,000','+10% lasting, abrupt','+10% lasting, gradual']
def curves(path,dur):
    v=pd.read_csv(path); v['far']=(v.fc+v.fa)/2
    for i in range(6): v[f'h{i}']=((v[f'd{i}']>0)&(v[f'd{i}']<=dur[i])).astype(int); v[f'w{i}']=(v[f'd{i}']>0).astype(int); v[f's{i}']=np.where(v[f'h{i}']==1,v[f'd{i}'],0)
    return v
v=curves(R4+'curves.csv',DUR); print(v.cond.nunique(), v.groupby('cond').rep.nunique().unique())
gs=np.arange(0,129,4); A={}
cols=['far']+[f'{a}{i}' for a in 'hws' for i in range(6)]
for c,h in v.groupby('cond'):
    Z=np.zeros((len(cols),100,10,len(gs))); di=h.det.map({d:i for i,d in enumerate(DET)}).values; gi=h.g.values//4
    for k,q in enumerate(cols): Z[k,h.rep.values,di,gi]=h[q].values
    A[c]=Z
def eqr(c,ix):   # returns dict col-> value at exactly 1 per 10,000 for each detector (nan -> unreachable)
    S=A[c][:,ix].sum(1)/len(ix); o=np.full((len(cols),10),np.nan)
    for d in range(10):
        f=np.minimum.accumulate(S[0,d]); 
        if f[-1]>1: continue
        j=int(np.argmax(f<=1)); 
        if f[0]<1: o[:,d]=S[:,d,0]; continue
        lo,hi=max(f[j],.005),f[j-1]; w=np.log(hi)/(np.log(hi)-np.log(lo)); o[:,d]=S[:,d,j-1]*(1-w)+S[:,d,j]*w
    return o
Q={c:eqr(c,np.arange(100)) for c in conds}; i9=[DET.index(d) for d in D9]; ci=D9.index('CUSUM')
# sanity: false alarm part identical to earlier curves
old=pd.read_csv(P_+'/curves.csv'); k1=old[(old.cond=='MK_p0.2_k4')&(old.rep==3)&(old.det=='SEED')].set_index('g')[['fc','fa']]; k2=v[(v.cond=='MK_p0.2_k4')&(v.rep==3)&(v.det=='SEED')].set_index('g')[['fc','fa']]; print('same',(k1.loc[k1.index.intersection(k2.index)]==k2.loc[k1.index.intersection(k2.index)]).all().all())
rec=[]
for i in range(6):
    for a,nm in(('h','before the end'),('w','within 2,000')):
        X=pd.DataFrame({c:np.nan_to_num(Q[c][cols.index(f'{a}{i}'),i9]) for c in conds},index=D9).T; y=X.loc[dep]; win=y.idxmax(axis=1); rest=y.drop(columns='CUSUM').max(axis=1)
        rec.append(dict(change=NAME[i],detection=nm,wins_CUSUM=int((win=='CUSUM').sum()),winners=win.value_counts().to_dict(),ind=X.loc[['ID_p0.1_k1','ID_p0.2_k1']].idxmax(axis=1).tolist(),mean_CUSUM=y.CUSUM.mean(),next_best=y.drop(columns='CUSUM').mean().max(),next=y.drop(columns='CUSUM').mean().idxmax(),med_margin=((y.CUSUM-rest)).median(),tau=np.mean([kt(X.loc[ind(c)],X.loc[c]) for c in dep])))
        if a=='h': print(NAME[i]); print(y.mean().round(3).to_dict(), 'ind',X.loc[['ID_p0.1_k1','ID_p0.2_k1']].mean().round(2).to_dict())
W2=pd.DataFrame(rec); print(W2.round(3).to_string())
g=pd.read_csv(R4+'diag.csv'); g=g[g.cond.isin(dep)&g.det.isin(D9+['GMA'])]; s=g.groupby(['cond','det'])[['fresh','resampled']].sum()/50*1.0/10; s*=1   # alarms over 100 x 50,000 = 500 windows
s=g.groupby(['cond','det'])[['fresh','resampled']].sum()/500; s['ratio']=s.fresh/s.resampled; print(s.median(), s.fresh.sum()/s.resampled.sum()); r=s.reset_index(); r['form']=r.cond.str[:2]; print(r.groupby('form')[['fresh','resampled','ratio']].median()); print(r.groupby('det')[['fresh','resampled','ratio']].median())
gi=pd.read_csv(R4+'diag.csv'); gi=gi[gi.cond.str.startswith('ID')]; z=gi.groupby(['cond','det'])[['fresh','resampled']].sum()/500; print('independent',z.median()); s.to_csv('E2_overshoot_diagnostic.csv')

# ==== recorded cell 83 ====


rg=np.random.default_rng(11)
P_old=curves(P_+'/curves.csv',[2000]*6); 
def arr(v):
    A_={}
    for c,h in v.groupby('cond'):
        Z=np.zeros((len(cols),100,10,len(gs))); di=h.det.map({d:i for i,d in enumerate(DET)}).values; gi=h.g.values//4
        for k,q in enumerate(cols): Z[k,h.rep.values,di,gi]=h[q].values
        A_[c]=Z
    return A_
A_new=A; A_old=arr(P_old)
def rates(A_,c,ix,sel):
    Z=A_[c][:,ix].sum(1)/len(ix); far=Z[0]; h=sum(Z[cols.index(f'h{i}')] for i in sel)/len(sel); o=np.zeros(10)
    for d in range(10):
        f=np.minimum.accumulate(far[d]); 
        if f[-1]>1: continue
        j=int(np.argmax(f<=1)); 
        if f[0]<1: o[d]=h[d,0]; continue
        lo,hi=max(f[j],.005),f[j-1]; w=np.log(hi)/(np.log(hi)-np.log(lo)); o[d]=h[d,j-1]*(1-w)+h[d,j]*w
    return o[i9]
sb=pd.read_csv(E+'m/e2.csv'); 
SETS={'Lasting rise of 25% to 100%':(A_old,range(6)),'Lasting rise of 10%':(A_new,[4,5]),'Temporary rise, 1,000 instances':(A_new,[1,3]),'Temporary rise, 500 instances':(A_new,[0,2]),'Temporary +100% for 500':(A_new,[0])}
full=np.arange(100); out=[]
def summ(A_,sel,ixs):
    X={c:rates(A_,c,ixs[c],sel) for c in conds}; w=[int(np.argmax(X[c])) for c in dep]; cu=np.mean([X[c][ci] for c in dep]); 
    mg=np.median([X[c][ci]-np.max(np.delete(X[c],ci)) for c in dep]); tau=np.mean([kt(X[ind(c)],X[c]) for c in dep]); ls=lambda f:np.mean([1-X[c][f(c)]/X[c].max() for c in dep]); si=D9.index('SEED')
    return dict(first=w.count(ci),margin=mg,tau=tau,loss_default=ls(lambda c:si),loss_equal=ls(lambda c:int(np.argmax(X[ind(c)]))),loss_CUSUM=ls(lambda c:ci),tau8=np.mean([kt(np.delete(X[ind(c)],8),np.delete(X[c],8)) for c in dep])),X
for n,(A_,sel) in SETS.items():
    s0,X=summ(A_,sel,{c:full for c in conds}); bt=pd.DataFrame([summ(A_,sel,{c:rg.integers(0,100,100) for c in conds})[0] for _ in range(200)])
    ce=[]
    for _ in range(60):
        pr={c:rg.permutation(100) for c in conds}; ce.append(np.mean([kt(rates(A_,c,pr[c][:50],sel),rates(A_,c,pr[c][50:],sel)) for c in conds]))
    wn=pd.Series([D9[int(np.argmax(X[c]))] for c in dep]).value_counts().to_dict(); mt=pd.DataFrame({c:X[c] for c in dep},index=D9).T.mean().sort_values(ascending=False)
    row=dict(change=n,**s0,ceiling=np.mean(ce),**{k+'_lo':bt[k].quantile(.025) for k in('first','margin','loss_default','loss_equal','loss_CUSUM')},**{k+'_hi':bt[k].quantile(.975) for k in('first','margin','loss_default','loss_equal','loss_CUSUM')},winners=wn,top=mt.head(4).round(2).to_dict()); out.append(row); print({k:(round(float(x),3) if isinstance(x,(float,np.floating)) else x) for k,x in row.items()})
DT=pd.DataFrame(out); DT.to_csv('E2_drift_types.csv',index=False)
pd.DataFrame([dict(change=n,cond=c,**dict(zip(D9,rates(A_,c,full,s)))) for n,(A_,s) in SETS.items() for c in conds]).to_csv('E2_drift_types_by_condition.csv',index=False)
# which dependence does ADWIN beat CUSUM in +100/500
X={c:rates(A_new,c,full,[0]) for c in dep}; print({c:D9[int(np.argmax(X[c]))] for c in dep})
