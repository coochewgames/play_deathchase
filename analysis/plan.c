#include "sim.c"
#include <stdio.h>
static u8 rom[2304]; static u16 seed, ctr; static u8 buf[256];
static const u8 DENS[8]={7,15,25,35,45,55,65,75};
static u8 rnd(void){ ctr++; u8 l=seed&255,h=seed>>8; u8 a=l+h; a+=a; a+=h; h=a&7; u16 hl=(h<<8)|l; a=rom[hl]; hl+=ctr; seed=hl; return a+(hl&255);} 
static void mkbuf(int sector){ memset(buf,0,256); for(int i=0;i<DENS[sector-1];i++) buf[rnd()]=0x20;
  for(int i=0;i<256;i++) if(buf[i]==0x20) for(int b=1;b<=3;b++) buf[(i+b)&255]=0; /* $64DA-$64F0: DJNZ goes to $64E5 */ }
static void row(u8*r){ int L=(rnd()&0x7F)+0x20; memcpy(r,buf+L-29,30);} 
// --- planner: DFS over actions with memo of dead (depth,state) hashes
#define HB 16
static uint64_t memo[1<<HB]; static long nodes;
static const u8 zero[30];
static uint64_t hs(const S*s,int d){ uint64_t h=1469598103934665603ULL^d; const uint64_t*p=(const uint64_t*)s->g; for(int i=0;i<(int)(N/8);i++){h^=p[i];h*=0x9E3779B97F4A7C15ULL;h^=h>>29;} h^=(s->par&1)|((s->hb+1)<<1)|(s->l<<4)|(s->r<<10)|((uint64_t)s->f<<16); h*=0x9E3779B97F4A7C15ULL; return (h^(h>>31))|1; }
static int best; static long nodecap;
static int dfs(const S*s,int d,int D){ // returns 1 if can survive to D
  if(d>best)best=d; if(d==D)return 1; if(++nodes>nodecap)return 0;
  uint64_t h=hs(s,d); if(memo[h&((1<<HB)-1)]==h)return 0;
  int order[3]={s->hb,s->hb?0:-1,s->hb==1?-1:1};
  for(int i=0;i<3;i++){ S t=*s; if(!tick(&t,order[i],zero)&&dfs(&t,d+1,D))return 1; }
  memo[h&((1<<HB)-1)]=h; return 0; }
// choose action: any with full survival to D (prefers current hb), else the one lasting longest
int plan(const S*s,int D,int*depth){ int ba=0,bd=-1; int order[3]={0,s->hb?s->hb:-1,s->hb?-s->hb:1};
  for(int i=0;i<3;i++){ S t=*s; int d=0; if(!tick(&t,order[i],zero)){ best=1;nodes=0;nodecap=200000; memset(memo,0,sizeof memo); if(dfs(&t,1,D)){*depth=D;return order[i];} d=best;} if(d>bd){bd=d;ba=order[i];} }
  *depth=bd; return ba; }
int escape(const S*s,int D){ best=0;nodes=0;nodecap=5000000;memset(memo,0,sizeof memo); return dfs(s,0,D)?D:best; }
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"); fread(rom,1,2304,f); fclose(f); int sector=atoi(v[2]),D=atoi(v[3]); long T=atol(v[4]); int seeds=atoi(v[5]); int delay=c>6?atoi(v[6]):0;
  long ticks=0,deaths=0,noact=0; 
  for(int sd=0;sd<seeds;sd++){ srandom(sd*7919+sector); seed=random()&0x7FF; ctr=random()&0xFFFF; mkbuf(sector); S s; memset(&s,0,sizeof s); s.par=0x55; s.l=0xE;s.r=0xD;s.f=0xE; int b1=3,b2=3; int pend=0,hold=0,ra=0;
    for(long t=0;t<T;t++){ if(t%(400)==0) mkbuf(sector); u8 r[30]; memset(r,0,30); if(s.par&1) row(r);
      int dd; int a= D==0?0: D<0? (hold-->0?ra:(hold=random()%20,ra=random()%3-1)) : plan(&s,D,&dd); if(getenv("V")&&t<60){int n=0;for(int i=0;i<0x2E0;i++)n+=!!s.g[1+i];fprintf(stderr,"t%ld a%d trees%d front ",t,a,n);for(int i=0;i<30;i++)fputc(".oO"[s.g[0x2E1+i]>>5],stderr);fputc(10,stderr);} if(delay){int x=a;a=pend;pend=x;}
      int cr=tick(&s,a,r); ticks++; if(--b1<=0)b1=((rnd()&0x1C)>>2)+1; if(--b2<=0)b2=((rnd()&0x1C)>>2)+1;
      if(cr){deaths++; memset(s.g,0,N);} } }
  printf("sector %d horizon %2d ticks %ld deaths %ld  per1000 %.3f\n",sector,D,ticks,deaths,1000.*deaths/ticks); }
void rowfrom(int sd,int ct,const u8*b,const u8*r2k,u8*out){ memcpy(rom,r2k,2304);memcpy(buf,b,256);seed=sd;ctr=ct;row(out);}
void bufgen(int sd,int ct,int sector,const u8*r2k,u8*out){ memcpy(rom,r2k,2304);seed=sd;ctr=ct;mkbuf(sector);memcpy(out,buf,256);}
// all first actions that survive to depth D : bitmask (1=left,2=none,4=right)
int safemask(const S*s,int D){ int m=0; for(int a=-1;a<=1;a++){ S t=*s; if(tick(&t,a,zero))continue; best=1;nodes=0;nodecap=200000;memset(memo,0,sizeof memo); if(dfs(&t,1,D))m|=1<<(a+1);} return m; }
