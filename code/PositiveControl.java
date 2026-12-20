// SPDX-License-Identifier: GPL-3.0-only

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
}