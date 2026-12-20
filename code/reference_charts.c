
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
}