#include "../../include/rgflux.h"
#include "rgsaddle.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#define SZ(a,b) do{if(sizeof(a)!=sizeof(b)){fprintf(stderr,"sz "#a"\n");return 1;}}while(0)
#define OFF(ta,fa,tb,fb) do{if(offsetof(ta,fa)!=offsetof(tb,fb)){fprintf(stderr,"off "#fa"\n");return 1;}}while(0)
static int fail(const char *m){fprintf(stderr,"fail: %s\n",m);return 1;}
static rgflux_status_t well(void *u,int64_t n,const double *x,double *e,double *g){
  (void)u;if(n<1||!x||!e||!g)return RGFLUX_INVALID_PARAMETER;
  double q=x[0];*e=(1.0-q*q)*(1.0-q*q);for(int64_t i=0;i<n;++i)g[i]=0.0;g[0]=-4.0*q*(1.0-q*q);return RGFLUX_OK;}
static int layout(void){
  SZ(rgflux_version_t,rgsaddle_version_t);SZ(rgflux_pafi_config_t,rgsaddle_pafi_config_t);
  SZ(rgflux_pafi_result_t,rgsaddle_pafi_result_t);SZ(rgflux_status_t,rgsaddle_status_t);
  SZ(rgflux_point_surface_fn,rgsaddle_point_surface_fn);
  OFF(rgflux_pafi_config_t,version,rgsaddle_pafi_config_t,version);
  OFF(rgflux_pafi_config_t,flags,rgsaddle_pafi_config_t,flags);
  OFF(rgflux_pafi_config_t,thermal,rgsaddle_pafi_config_t,thermal);
  OFF(rgflux_pafi_config_t,mobility,rgsaddle_pafi_config_t,mobility);
  OFF(rgflux_pafi_config_t,time_step,rgsaddle_pafi_config_t,time_step);
  OFF(rgflux_pafi_config_t,thermalize,rgsaddle_pafi_config_t,thermalize);
  OFF(rgflux_pafi_config_t,stride,rgsaddle_pafi_config_t,stride);
  OFF(rgflux_pafi_config_t,samples,rgsaddle_pafi_config_t,samples);
  OFF(rgflux_pafi_config_t,blocks,rgsaddle_pafi_config_t,blocks);
  OFF(rgflux_pafi_config_t,seed,rgsaddle_pafi_config_t,seed);
  OFF(rgflux_pafi_config_t,fix_com,rgsaddle_pafi_config_t,fix_com);
  OFF(rgflux_pafi_config_t,retain,rgsaddle_pafi_config_t,retain);
  OFF(rgflux_pafi_config_t,target_error,rgsaddle_pafi_config_t,target_error);
  OFF(rgflux_pafi_config_t,max_rounds,rgsaddle_pafi_config_t,max_rounds);
  OFF(rgflux_pafi_result_t,version,rgsaddle_pafi_result_t,version);
  OFF(rgflux_pafi_result_t,flags,rgsaddle_pafi_result_t,flags);
  OFF(rgflux_pafi_result_t,barrier,rgsaddle_pafi_result_t,barrier);
  OFF(rgflux_pafi_result_t,barrier_error,rgsaddle_pafi_result_t,barrier_error);
  OFF(rgflux_pafi_result_t,dividing,rgsaddle_pafi_result_t,dividing);
  OFF(rgflux_pafi_result_t,samples,rgsaddle_pafi_result_t,samples);
  OFF(rgflux_pafi_result_t,evaluations,rgsaddle_pafi_result_t,evaluations);
  if((int)RGFLUX_OK!=(int)RGSADDLE_OK||(int)RGFLUX_NULL_SESSION!=(int)RGSADDLE_NULL_SESSION||
     (int)RGFLUX_NULL_SURFACE!=(int)RGSADDLE_NULL_SURFACE||(int)RGFLUX_NULL_REPORT!=(int)RGSADDLE_NULL_REPORT||
     (int)RGFLUX_SHAPE!=(int)RGSADDLE_SHAPE||(int)RGFLUX_INVALID_PARAMETER!=(int)RGSADDLE_INVALID_PARAMETER||
     (int)RGFLUX_NO_EVALUATION!=(int)RGSADDLE_NO_EVALUATION)return 1;
  puts("RGFLUX_PAFI_LAYOUT_OK");return 0;}
int main(void){
  if(layout())return 1;
  rgflux_abi_stamp_t stamp;memset(&stamp,0,sizeof stamp);
  if(rgflux_abi_stamp(NULL)!=RGFLUX_INVALID_PARAMETER)return fail("stamp null");
  if(rgflux_abi_stamp(&stamp)!=RGFLUX_OK||stamp.major!=RGFLUX_ABI_MAJOR||stamp.minor!=RGFLUX_ABI_MINOR||
     stamp.sizeof_version!=sizeof(rgflux_version_t)||stamp.sizeof_pafi_config!=sizeof(rgflux_pafi_config_t)||
     stamp.sizeof_pafi_result!=sizeof(rgflux_pafi_result_t))return fail("stamp");
  rgflux_pafi_config_t pcfg;memset(&pcfg,0,sizeof pcfg);
  pcfg.version.major=RGFLUX_ABI_MAJOR;pcfg.version.minor=RGFLUX_ABI_MINOR;
  pcfg.thermal=0.02;pcfg.mobility=1.0;pcfg.time_step=0.01;pcfg.thermalize=5;pcfg.stride=1;
  pcfg.samples=16;pcfg.blocks=2;pcfg.seed=3;pcfg.retain=1;pcfg.max_rounds=1;
  double frames[41];for(int i=0;i<41;++i)frames[i]=-1.0+2.0*(double)i/40.0;
  if(rgflux_pafi_create(NULL,41,1,frames,NULL,0)||rgflux_pafi_create(&pcfg,1,1,frames,NULL,0)||
     rgflux_pafi_create(&pcfg,41,0,frames,NULL,0))return fail("create bad");
  rgflux_pafi_config_t bad=pcfg;bad.thermal=-1.0;
  if(rgflux_pafi_create(&bad,41,1,frames,NULL,0))return fail("neg thermal");
  RgfluxPafi *pafi=rgflux_pafi_create(&pcfg,41,1,frames,NULL,0);if(!pafi)return fail("create");
  rgflux_pafi_result_t pres;memset(&pres,0,sizeof pres);
  if(rgflux_pafi_result(NULL,&pres)!=RGFLUX_NULL_SESSION||rgflux_pafi_result(pafi,NULL)!=RGFLUX_NULL_REPORT||
     rgflux_pafi_result(pafi,&pres)!=RGFLUX_NO_EVALUATION||rgflux_pafi_run(NULL,well,NULL)!=RGFLUX_NULL_SESSION||
     rgflux_pafi_run(pafi,NULL,NULL)!=RGFLUX_NULL_SURFACE||rgflux_pafi_set_config(pafi,&bad)!=RGFLUX_INVALID_PARAMETER)
    return fail("pre-run");
  if(rgflux_pafi_run(pafi,well,NULL)!=RGFLUX_OK||rgflux_pafi_result(pafi,&pres)!=RGFLUX_OK)return fail("run");
  if(fabs(pres.barrier-0.9975)>1e-12||pres.dividing!=20)return fail("barrier");
  int64_t w=0;
  if(rgflux_pafi_profile(pafi,NULL,NULL,NULL,NULL,NULL,-1,&w)!=RGFLUX_SHAPE||
     rgflux_pafi_profile(pafi,NULL,NULL,NULL,NULL,NULL,0,&w)!=RGFLUX_INVALID_PARAMETER||w!=41)return fail("query");
  double arcs[41],grad[41],fe[41];
  if(rgflux_pafi_profile(pafi,arcs,grad,NULL,fe,NULL,41,&w)!=RGFLUX_OK||w!=41||fabs(fe[20]-0.9975)>1e-12)
    return fail("profile");
  rgflux_pafi_free(pafi);rgflux_pafi_free(NULL);
  puts("RGFLUX_PAFI_SMOKE_OK");return 0;}
