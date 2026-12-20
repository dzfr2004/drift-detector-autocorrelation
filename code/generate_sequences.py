"""Generates the simulated error sequences of E1 and E2 (binary files, one byte per instance) and the lists and parameter table that the Java engine reads.
Usage:  python code/generate_sequences.py OUTPUT_FOLDER
Extracted without change from the recorded analysis cell 13 (analysis_cells_in_order.py); only the output folder is now an argument.
Needs numpy, pandas, scipy. The seeds are fixed, so the sequences are the same on every run.
Check:  the table written to OUTPUT_FOLDER/params.csv should equal code/params.csv.
Size: about 600 MB of .bin files for E1 and E2 together."""
import numpy as np, os, json, pandas as pd
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq
import sys
E=(sys.argv[1] if len(sys.argv)>1 else 'sequences').rstrip('/')+'/'; os.makedirs(E+'s1',exist_ok=True); os.makedirs(E+'s2',exist_ok=True)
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
