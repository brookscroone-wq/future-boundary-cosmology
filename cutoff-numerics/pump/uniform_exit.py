"""Scalar and tensor bounds, evaluated with explicit slack at the reference point.

The analytic inequalities and domains are in UNIFORM.md. Standard double
precision arithmetic checks constants; this is not interval arithmetic.
"""
from math import exp,sqrt,log,pi,gamma,sin,erfc,expm1
import json
from pathlib import Path

def compute():
    b=3.9865886514554
    qt=2*b/sqrt(3); Q=.05*299792.458/(67.4*qt)
    nu=(4-.965)/2;p=nu-.5;m=2*p-2
    f=2**(2*nu-3)*(gamma(nu)/gamma(1.5))**2
    E=.01*f/16
    sf=exp(58); si=.45; X=exp(12)
    d=.00427; a=.991; L=111.; amp=1.000001
    assert 510/qt<L and 512/qt<112
    assert E*(sf/Q)**m<d
    J=2*p*E*((sf/Q)**m-(si/Q)**m)/m
    assert J<.21624 and (.6**(-2*p)-J)**(-1/(2*p))<.624
    floor_h=exp(-E*((X/Q)**m-(si/Q)**m)/m)
    assert floor_h*(1-.8/(.6*X))>a
    assert sqrt(1+(L/X)**2+.25/X**3)<amp
    # Bound on the derivative of the unreturned metric amplitude.
    G=((1+.5/X**3)*(L**2/(a*X)**2+3/(8*(a*X)**3))
       +amp*sqrt(L**6+27/64)/(a*X)**3)/a
    assert G<4.8e-7
    # Volterra norm of the gradient term and bound on solution difference.
    B=L**2/(a**4*X**2*(3-d)*(2-2*d))
    M=4.8e-7*(a**(-4)/(2-5*d)-1/(2-d))/(1-B)
    assert B<8.1e-8 and M<1.11e-8
    # |Z1|^2-1 bounded by the unreturned residual and the difference.
    residual=L**2/sf**2+.25/sf**3
    assert residual<1.e-45
    power=residual+(2*amp+M)*M
    # Scalar residual from convergent Bessel series, for q <= 512.
    z=112/(sf*.6*(1-d))
    dist=min(abs(1-nu),abs(2-nu))
    delta_s=expm1(z*z/(4*dist))+pi*(z/2)**(2*nu)*exp(z*z/4)/(abs(sin(pi*nu))*gamma(nu)*gamma(1+nu))
    scalar_power=delta_s*(2+delta_s)
    assert scalar_power<1.e-44
    err=2.3e-8
    assert max(power,scalar_power)<err
    dimension=3*(201**2-4)
    kl=dimension*err**2/(4*(1-err))
    tv=sqrt(kl/2)
    size=erfc(3/sqrt(2))/2
    ideal_ceiling=.00147713  # Rounded up from the refined primordial pair test
    returned_ceiling=ideal_ceiling*(1+tv/size)
    assert tv<2.9e-6 and returned_ceiling<.001481
    return dict(Q=Q,q_t=qt,J=J,h_return_lower=floor_h,derivative_bound=G,
                integral_norm=B,metric_difference=M,tensor_power_error=power,
                max_scalar_argument=z,scalar_power_error=scalar_power,
                dimension=dimension,KL_upper=kl,TV_upper=tv,size=size,
                reference_ideal_ceiling=ideal_ceiling,returned_ceiling=returned_ceiling)

if __name__=='__main__':
    out=json.dumps(compute(),indent=2)
    print(out)
    Path('uniform_exit.json').write_text(out+'\n')
