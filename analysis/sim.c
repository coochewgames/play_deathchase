// Transcription of 3D Deathchase tree movement ($5E00), steering ($5EFE) and collision ($66FD).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8; typedef uint16_t u16;
// local window: $7CA0..$7FA7
#define BASE 0x7CA0
#define N 0x360 // to $7FFF: the expansion loop at $5EE1 overruns the front row
typedef struct { u8 g[N]; u8 par; int8_t hb; u8 l,r,f; } S; // par=$64F3 l=$5E36 r=$5E5C f=$5E8F
#define M(a) s->g[(a)-BASE]
int ssize(void){return sizeof(S);}
static void steer(S*s,int a){ // a: -1 left,0,1 right   ($5F28/$5F47/$5F66)
  if(a==s->hb) return;
  if(a==1){ s->r=5; s->f=0x1E; }
  else if(a==-1){ s->l=8; s->f=2; }
  else { s->l=0xE; s->r=0xD; s->f=0xE; }
  s->hb=a;
}
// newrow: pointer to the 30 bytes that land in $7CA1..$7CBE (used only on odd phase)
int tick(S*s,int a,const u8*newrow){
  steer(s,a);
  int c=s->par&1; s->par=(s->par>>1)|(s->par<<7);
  if(c) memcpy(&M(0x7CA1),newrow,30);
  // LDDR 2E0 bytes, dest $7F9F-hb  ( $9E right, $A0 left )
  memmove(&M(0x7F9F - s->hb - 0x2DF), &M(0x7F7F-0x2DF), 0x2E0);
  int A=s->l; u16 de=0x7F61;
  for(int B=13;B>0;B--){
    u16 hl=de+1; for(int i=0;i<A;i++) M(de+i)=M(hl+i);
    M(hl+A-1)=0;
    de-=0x20;
    if(B&2){ if(--A==0) break; }
  }
  A=s->r; de=0x7F7E;
  for(int B=13;B>0;B--){
    u16 hl=de-1; for(int i=0;i<A;i++) M(de-i)=M(hl-i);
    M(hl-A+1)=0;
    de-=0x20;
    if(B&2){ if(--A==0) break; }
  }
  memset(&M(0x7CA0),0,0x20);
  int n=s->f; for(int i=0;i<n;i++) M(0x7F41+i)=M(0x7F42+i); M(0x7F41+n)=0;
  for(int i=0;i<14;i++) M(0x7F61+i)=M(0x7F62+i); M(0x7F6F)=0;
  for(int i=0;i<13;i++) M(0x7F7E - i)=M(0x7F7D-i); M(0x7F71)=0;
  {int bc=0x40; u16 hl=0x7F40; do{ while(1){u8 v=M(hl);hl++;bc--; if(v==0x40||!bc)break;} M(hl-1)=0; }while(bc);}
  {int bc=0x40; u16 hl=0x7F40; do{ while(1){u8 v=M(hl);hl++;bc--; if(v==0x20||!bc)break;} M(hl)=0x40; }while(bc);}
  for(int k=0;k<4;k++){ for(int i=0;i<15;i++) M(0x7F80+i)=M(0x7F81+i); M(0x7F8F)=0; }
  {int bc=0x20; u16 hl=0x7F80; do{ while(1){u8 v=M(hl);hl++;bc--; if(v==0x20||!bc)break;} M(hl)=0x20; M(hl+1)=0x40; M(hl+2)=0x40; hl+=2; }while(0x7F9E>=hl); memset(&M(0x7FA0),0,0x60);}
  for(int i=0;i<5;i++) if(M(0x7F8E + s->hb+i)) return 1;
  return 0;
}
