// Access linear CMB transfer tables through CLASS v3.4.5.0's public headers.
// Build against the unmodified CLASS source package. Run one cosmology per process.
#include <cstdio>
#include <cstdlib>
#include "class.h"
#define CHECK(call,err) do{if((call)!=_SUCCESS_){fprintf(stderr,"%s\n",err);return 1;}}while(0)
int main(int argc,char **argv) {
  struct precision p;
  struct background b;
  struct thermodynamics thermo;
  struct perturbations perturb;
  struct transfer trans;
  struct primordial initial;
  struct fourier four;
  struct harmonic h;
  struct lensing lens;
  struct distortions distort;
  struct output out;
  ErrorMsg err;
  CHECK(input_init(argc,argv,&p,&b,&thermo,&perturb,&trans,&initial,&h,&four,&lens,&distort,&out,err),err);
  CHECK(background_init(&p,&b),b.error_message);
  CHECK(thermodynamics_init(&p,&b,&thermo),thermo.error_message);
  CHECK(perturbations_init(&p,&b,&thermo,&perturb),perturb.error_message);
  CHECK(primordial_init(&p,&perturb,&initial),initial.error_message);
  CHECK(fourier_init(&p,&b,&thermo,&perturb,&initial,&four),four.error_message);
  CHECK(transfer_init(&p,&b,&thermo,&perturb,&four,&trans),trans.error_message);
  CHECK(harmonic_init(&p,&b,&perturb,&initial,&four,&trans,&h),h.error_message);
  const int tensor = perturb.has_tensors;
  const int m = tensor ? perturb.index_md_tensors : perturb.index_md_scalars;
  if(h.ic_ic_size[m]!=1 || h.l_size[m]<199 || b.K!=0.)return 2;
  fprintf(stderr,"Mode %d, k points %zu, z_rec %.8g, z_reio %.8g, tau_reio %.10g\n",
     tensor,trans.q_size,thermo.z_rec,thermo.z_reio,thermo.tau_reio);
  FILE *cl=fopen("cl.dat","w");
  for(int j=0;j<199;j++){
    if(trans.l[j]!=j+2 || h.l[j]!=j+2) return 3;
    double *c=h.cl[m]+h.ct_size*j;
    fprintf(cl,"%d %.17g %.17g %.17g %.17g\n",j+2,c[h.index_ct_tt],c[h.index_ct_ee],tensor?c[h.index_ct_bb]:0.,c[h.index_ct_te]);
  }
  fclose(cl);
  if(tensor){
    FILE *fp=fopen("kernel.bin","wb");
    fwrite(trans.k[m],sizeof(double),trans.q_size,fp);
    int type[]={trans.index_tt_t2,trans.index_tt_e,trans.index_tt_b};
    for(int t:type)
      for(int j=0;j<199;j++)
        fwrite(trans.transfer[m]+(t*trans.l_size[m]+j)*trans.q_size,sizeof(double),trans.q_size,fp);
    fclose(fp);
  } else {
    FILE *fp=fopen("kernel.bin","wb");
    fwrite(trans.k[m],sizeof(double),trans.q_size,fp);
    int type[]={trans.index_tt_t0,trans.index_tt_t1,trans.index_tt_t2,trans.index_tt_e};
    for(int t:type)
      for(int j=0;j<199;j++)
        fwrite(trans.transfer[m]+(t*trans.l_size[m]+j)*trans.q_size,sizeof(double),trans.q_size,fp);
    fclose(fp);
  }
  harmonic_free(&h);transfer_free(&trans);fourier_free(&four);primordial_free(&initial);
  perturbations_free(&perturb);thermodynamics_free(&thermo);background_free(&b);
  return 0;
}
