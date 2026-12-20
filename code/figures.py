import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os
R_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results')+os.sep
plt.rcParams.update({'font.family':'Liberation Sans','mathtext.fontset':'custom','mathtext.it':'Liberation Sans:italic','mathtext.rm':'Liberation Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False,'pdf.fonttype':42})
mm=1/25.4
def save(f,n): f.savefig(n); plt.close(f)
# Fig1, 174 mm, 10/9 pt
f=plt.figure(figsize=(174*mm,112*mm)); a=f.add_axes([0,0,1,1]); a.set_xlim(0,760); a.set_ylim(489,3); a.axis('off')
def B(x,y,w,h,m,t,*n):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=8',fc='#E8F1FA' if m else 'w',ec='#0072B2' if m else '#777',lw=1.4 if m else .8))
    k=len(n); a.text(x+w/2,y+h/2-(20 if k==2 else 10),t,ha='center',va='center',fontsize=10,weight='bold')
    for i,q in enumerate(n): a.text(x+w/2,y+h/2+(2 if k==2 else 12)+i*19,q,ha='center',va='center',fontsize=9,color='#333')
def A(x,y1,y2): a.annotate('',(x,y2),(x,y1),arrowprops=dict(arrowstyle='-|>',color='#555',lw=.9,shrinkA=0,shrinkB=0,mutation_scale=9))
B(24,12,344,72,0,'Simulated error sequences (E1, E2, E4)','Dependence varied, error rate controlled');B(392,12,344,72,0,'Public streams, three learners (E3, E4)','Predict, score, then learn');A(196,84,116);A(564,84,116)
B(24,116,712,56,0,'One saved error sequence per stream and learner','Every detector reads identical input')
for x in(132,380,628):A(x,172,204);A(x,296,328)
B(24,204,216,92,0,'Arm A: default','Thresholds shipped with','the library');B(272,204,216,92,0,'Arm B: shuffle-matched','Equal false alarm rate on','shuffled errors');B(520,204,216,92,1,'Arm C: block-matched','Equal false alarm rate with','local dependence preserved')
B(24,328,712,56,0,'Run all detectors and log every alarm','Fixed seeds, one results table');A(196,384,416);A(564,384,416);B(24,416,344,62,0,'Do rankings and choices transfer?','Same detectors in every arm');B(392,416,344,62,0,'Do no-drift baselines detect known drift?','Positive control with five baselines')
save(f,'Fig1.pdf')
# Fig2
d=pd.read_csv(R_+'pilot_A_null_false_alarms.csv').set_index('rho'); f=plt.figure(figsize=(84*mm,70*mm)); a=f.add_axes([.135,.145,.60,.83])
S={'HDDM_A':('#D55E00','-','o'),'DDM':('#777777','--','s'),'EDDM':('#777777',':','D'),'HDDM_W':('#777777','-.','v'),'ADWIN':('#0072B2','-','^'),'FHDDM':('#444444','-','x'),'PageHinkley':('#0072B2',':','P')}
end=d.iloc[-1].sort_values(); pos=[]
for k,v in end.items(): pos.append(max(v,pos[-1]+5.4 if pos else v))
for (k,v),p in zip(end.items(),pos):
    c,l,m=S[k]; a.plot(d.index,d[k],color=c,ls=l,marker=m,ms=3.5,lw=1.2); a.annotate(k.replace('_','-').replace('PageHinkley','Page-Hinkley'),(.9,v),(.945,p),va='center',color=c if c!='#777777' else '#555',annotation_clip=False,arrowprops=dict(arrowstyle='-',lw=.4,color='#aaa',shrinkA=0,shrinkB=2))
a.set_xlim(-.03,.92); a.set_ylim(-2,max(d.max())+5); a.set_xticks([0,.2,.4,.6,.8]); a.set_xlabel('Lag-1 autocorrelation of the errors'); a.set_ylabel('False alarms per 10,000'); save(f,'FigS1.pdf')
# Fig3
g=pd.read_csv(R_+'E1_false_alarm_rates.csv'); print(g.form.unique(),g.kappa.unique()); t=g[(g.p==.2)&(g.det!='GMA')].copy(); t['c']=t.form+t.kappa.astype(int).astype(str); w=t.pivot(index='det',columns='c',values='FAR_per_10k'); o=w.MK4.sort_values().index; fl=.01
def key(f,it,y,x=(.06,.53)):
    h=[plt.Line2D([],[],marker=m,ls='',mfc=fc,mec=c,ms=5,label=l) for l,m,c,fc in it]; f.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,0),ncol=2,handletextpad=.2,columnspacing=1)
f=plt.figure(figsize=(84*mm,88*mm)); a=f.add_axes([.20,.25,.76,.735]); y=np.arange(len(o)); it=[]
for c,l,m,col,fc in [('ID1','Independent','o','#444444','white'),('LM4','Long memory','D','#0072B2','#0072B2'),('AR4','Autoregressive','^','#E69F00','#E69F00'),('MK4','Markov','o','#D55E00','#D55E00')]:
    a.scatter(w.loc[o,c].clip(lower=fl),y+{'MK4':.13,'AR4':-.13}.get(c,0),marker=m,s=18,fc=fc,ec=col,lw=.9,zorder=3); it.append((l,m,col,fc))
for i,k in enumerate(o): a.plot([max(fl,w.loc[k,'ID1']),w.loc[k,'MK4']],[i,i],color='#ccc',lw=.8,zorder=1)
a.set_xscale('log'); a.minorticks_off(); a.set_xlim(.007,250); a.set_xticks([.01,.1,1,10,100]); a.set_xticklabels(['≤0.01','0.1','1','10','100']); a.set_yticks(y); a.set_yticklabels(o); a.set_ylim(-.6,len(o)-.4); a.set_xlabel('False alarms per 10,000 instances'); key(f,it,0); save(f,'Fig2.pdf')
# Fig3 horizon test on new forms
z=pd.read_csv(R_+'E1_horizon_test.csv'); z=z.assign(**{c:2**z[c] for c in('frozen','long','common')}).sort_values('long')
f=plt.figure(figsize=(84*mm,92*mm)); a=f.add_axes([.31,.275,.65,.715]); y=np.arange(len(z))
for i,r in enumerate(z.itertuples()): a.plot([min(r.frozen,r.common,r.long),max(r.frozen,r.common,r.long)],[i,i],color='#ccc',lw=.8,zorder=1)
a.scatter(z.long,y,marker='o',s=22,fc='white',ec='#D55E00',lw=.9,zorder=3,label='Ratio at 1,000 instances'); a.scatter(z.common,y,marker='^',s=20,fc='#E69F00',ec='none',zorder=2,label='Ratio at 30 instances for all'); a.scatter(z.frozen,y,marker='D',s=16,color='#0072B2',zorder=4,label='Ratio at frozen horizon')
a.set_xscale('log'); a.minorticks_off(); a.set_xlim(.95,7); a.set_xticks([1,2,3,5]); a.set_xticklabels(['1','2','3','5']); a.axvline(1,color='#999',lw=.6); a.set_yticks(y); a.set_yticklabels([f"{r.det} ({r.h:,})" for r in z.itertuples()]); a.set_ylim(-.6,len(z)-.4); a.set_xlabel('Median prediction error (factor)')
f.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),ncol=1,handletextpad=.2,labelspacing=.3); save(f,'Fig3.pdf')
# Fig4 174 mm, 9 pt
plt.rcParams.update({k:10 for k in['font.size','axes.labelsize','xtick.labelsize','ytick.labelsize']}); plt.rcParams['legend.fontsize']=9.5
far=pd.read_csv(R_+'E2_false_alarms_detection.csv'); R=pd.read_csv(R_+'E2_rank_agreement.csv'); dep=[c for c in far.cond.unique() if not c.startswith('ID')]; print(len(dep)); rg=np.random.default_rng(0)
f=plt.figure(figsize=(174*mm,82*mm)); a1=f.add_axes([.10,.21,.37,.72]); a2=f.add_axes([.60,.21,.385,.72]); C={'A':'#777777','B':'#E69F00','C':'#0072B2'}; M={'A':'s','B':'^','C':'o'}; N={'A':'A: default','B':'B: shuffle-matched','C':'C: block-matched'}; ce={'A':.92,'B':.89,'C':.81}; Z=pd.read_csv('fig4b.csv',index_col=0)
for i,k in enumerate('ABC'):
    v=far[far.cond.isin(dep)&(far.arm==k)&((far.det!='GMA')|(k!='A'))].FAR; print(k,len(v),v.median()); v=v.clip(lower=.02)
    a1.scatter(i+rg.uniform(-.22,.22,len(v)),v,s=8,color=C[k],alpha=.5,marker=M[k],lw=0); a1.plot([i-.3,i+.3],[v.median()]*2,color='k',lw=2)
    h=R[R.cmp==f'{k}: indep vs dep']; m=Z[f'{k} ind vs {k} dep']; print(k,m.mean()); a2.plot(range(4),m.values,color=C[k],marker=M[k],ms=5,lw=1.4,label=N[k]); a2.plot([3.35,3.75],[ce[k]]*2,color=C[k],lw=2.2)
a1.axhline(1,color='#009E73',ls='--',lw=1); a1.set_yscale('log'); a1.minorticks_off(); a1.set_yticks([.1,1,10,100]); a1.set_yticklabels(['0.1','1','10','100']); a1.set_xticks(range(3)); a1.set_xticklabels(['A\ndefault','B\nshuffled','C\nblocks']); a1.set_ylim(.015,250); a1.set_ylabel('False alarms per 10,000')
a2.set_xticks(range(4)); a2.set_xticklabels([2,4,9,19]); a2.set_xlim(-.2,3.95); a2.set_ylim(0,1.3); a2.set_yticks([0,.2,.4,.6,.8,1]); a2.set_xlabel('Variance ratio of the dependent errors'); a2.set_ylabel("Kendall's τ"); a2.legend(loc='upper left',bbox_to_anchor=(0,1.04),labelspacing=.25); a2.text(3.55,.97,'ceiling',ha='center',va='bottom',fontsize=9.5)
for a,l,x in((a1,'a',.01),(a2,'b',.515)): f.text(x,.955,l,fontsize=12,weight='bold')
save(f,'Fig4.pdf')
plt.rcParams.update({k:8 for k in['font.size','axes.labelsize','xtick.labelsize','ytick.labelsize','legend.fontsize']})
e=pd.read_csv(R_+'E3_reproduction_F1.csv'); w=e[e['mode']=='ABRUPT'].groupby('det')[['published','pubcorrect','puberror']].mean().sort_values('published'); print(w.round(3))
f=plt.figure(figsize=(84*mm,84*mm)); a=f.add_axes([.20,.265,.76,.72]); y=np.arange(len(w))
for i,(k,r) in enumerate(w.iterrows()): a.plot([r.pubcorrect,r.puberror],[i,i],color='#ccc',lw=.8,zorder=1)
a.scatter(w.published,y,marker='|',s=70,color='k',lw=1.4,zorder=4); a.scatter(w.pubcorrect,y,marker='o',s=18,fc='w',ec='#0072B2',lw=.9,zorder=3); a.scatter(w.puberror,y,marker='^',s=20,color='#D55E00',zorder=2)
a.set_yticks(y); a.set_yticklabels(w.index); a.set_xlim(0,.52); a.set_ylim(-.6,len(w)-.4); a.set_xlabel('Mean F1, abrupt drift')
h=[plt.Line2D([],[],marker='|',ls='',color='k',ms=7,mew=1.4,label='Published'),plt.Line2D([],[],marker='o',ls='',mfc='w',mec='#0072B2',ms=5,label='Rerun, 1 = correct'),plt.Line2D([],[],marker='^',ls='',color='#D55E00',ms=5,label='Rerun, 1 = error')]
f.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,0),ncol=2,handletextpad=.2,columnspacing=1); save(f,'Fig5.pdf')
