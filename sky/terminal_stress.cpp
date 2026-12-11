// Tensor transfer including the Weinberg massless free-streaming memory.
// Uses angular quadrature of K(u)=int[(1-mu^2)^2 exp(-i mu u)]dmu/16.
// Independent histories are parallelized over Fourier wavenumbers.
#include <algorithm>
#include <cmath>
#include <vector>

struct Background { double damping, radiation_fraction, conformal_rate; };
struct State {
  double h, v;
  std::vector<double> r, i;
  explicit State(int length): h(0), v(0), r(length), i(length) {}
};
Background coefficients(double N, double om, double rad) {
  const double inv_a=std::exp(-N);
  const double radiation=rad*inv_a*inv_a*inv_a*inv_a;
  const double matter=om*inv_a*inv_a*inv_a;
  const double e2=matter+radiation+1-om-rad;
  return {3-(4*radiation+3*matter)/(2*e2), radiation/e2, inv_a/std::sqrt(e2)};
}
void derivative(const State& z, State& dz, const Background& bg, double q,
                double streaming, const double* mu, const double* weights) {
  double memory=0;
  const double phase=q*bg.conformal_rate;
  for (size_t j=0; j<z.r.size(); ++j) {
    const double freq=phase*mu[j];
    memory+=weights[j]*z.r[j];
    dz.r[j]=streaming*z.v-freq*z.i[j];
    dz.i[j]=freq*z.r[j];
  }
  dz.h=z.v;
  dz.v=-bg.damping*z.v-phase*phase*z.h-24*bg.radiation_fraction*memory;
}
void midpoint(const State& z,const State& dz,double step,State& mid) {
  mid.h=z.h+step*dz.h; mid.v=z.v+step*dz.v;
  for(size_t j=0;j<z.r.size();++j) {mid.r[j]=z.r[j]+step*dz.r[j]; mid.i[j]=z.i[j]+step*dz.i[j];}
}
extern "C" void transfer_stress(int nq, const double* qgrid, double* output,
 double om, double rad, double fnu, double zdec, double max_N_step,
 double max_phase_step, int nangles,const double* mu,const double* weights) {
  #pragma omp parallel for schedule(dynamic,2)
  for (int k=0;k<nq;++k) {
    const double q=qgrid[k];
    const double init=-20.5, end=12, switch_N=-std::log(1+std::abs(zdec));
    double N=init;
    State z(nangles),a(nangles),b(nangles),c(nangles),d(nangles),m(nangles);
    const double x=q*std::exp(init)/std::sqrt(rad);
    // Leading regular radiation-era solution. For fnu=0 this is sin(x)/x.
    const double delta=-x*x/(6+8*fnu/5);
    z.h=1+delta; z.v=2*delta;
    for(int j=0;j<nangles;j++) z.r[j]=fnu*delta;
    auto initial_bg=coefficients(N,om,rad);
    for(int era=0;era<2;era++) {
      const double stop=era==0?switch_N:end;
      const double streaming=(era==0 || zdec<0)?fnu:1;
      while(N<stop) {
        const double dt=std::min({max_N_step, max_phase_step/std::max(q*initial_bg.conformal_rate,1.e-20),stop-N});
        if(dt<1.e-14){N=stop; break;}
        const auto half_bg=coefficients(N+0.5*dt,om,rad), next_bg=coefficients(N+dt,om,rad);
        derivative(z,a,initial_bg,q,streaming,mu,weights);
        midpoint(z,a,0.5*dt,m); derivative(m,b,half_bg,q,streaming,mu,weights);
        midpoint(z,b,0.5*dt,m); derivative(m,c,half_bg,q,streaming,mu,weights);
        midpoint(z,c,dt,m); derivative(m,d,next_bg,q,streaming,mu,weights);
        const double s=dt/6;
        z.h+=s*(a.h+2*(b.h+c.h)+d.h); z.v+=s*(a.v+2*(b.v+c.v)+d.v);
        for(int j=0;j<nangles;j++) {
          z.r[j]+=s*(a.r[j]+2*(b.r[j]+c.r[j])+d.r[j]);
          z.i[j]+=s*(a.i[j]+2*(b.i[j]+c.i[j])+d.i[j]);
        }
        N+=dt; initial_bg=next_bg;
      }
    }
    output[k]=z.h+0.5*z.v;
  }
}
