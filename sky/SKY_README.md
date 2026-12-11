# Reproduce the full-sky BB projection

The primary tables use CAMB 1.6.6 with H0=67.4 km/s/Mpc, Ωm=.315, Ωbh²=.0224, effectively massless neutrinos with Neff=3.044, TCMB=2.7255 K, YHe=.2454, τ=.054, As=2.1e-9, ns=.965, r=.01 for the reference normalization, and nt=0. Tensor cosmic-variance-only ratios and divergences are independent of any fixed positive r. The illustrative undelensed calculation adds the scalar-lensing BB spectrum incoherently, keeps it fixed and approximates the modes as Gaussian. Its results depend on r. There is no foreground, mask, noise, cosmological-parameter fit, or observed map.

Run in one directory containing these scripts and the signed endpoint CSVs; the perfect-fluid script tensor_example.py is in the parent directory. The code was tested with Python 3.12, CAMB 1.6.6, NumPy 2.3.5 and SciPy 1.17.0.

    python -m pip install -r ../requirements.txt
    python make_fluid_endpoint.py --tensor-directory ..
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python generate_sky.py --accuracy 3 --lens --check-template stress_transfer.csv --output angular_final.npz
    OPENBLAS_NUM_THREADS=2 python project_sky.py --angular angular_final.npz --endpoint stress_transfer.csv --cutoff 100 --order 6 --max-step .06 --out final_stress
    OPENBLAS_NUM_THREADS=2 python project_sky.py --angular angular_final.npz --endpoint fluid_endpoint.csv --cutoff 160 --order 6 --max-step .06 --out final_fluid

On Windows set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS as environment variables, then execute the Python commands. They regulate resource use. The CAMB helper has an optional direct-check flag. It asks CAMB to integrate three smooth custom primordial spectra using its native power_spectra_from_transfer API; it is independent of the quadrature step in project_sky.py. The additional arrays in the NPZ do not change the projected results. At α=1,4,100, the maximum absolute discrepancy between direct CAMB and the reweighted transfer result over ell 2–300 was 1.3e-8.

CAMB returns tabulated tensor B transfer amplitudes at 16,746 positive k samples and every multipole from 2 through 300. The angular projection integrates in ln(k). It interpolates the signed terminal amplitude in q before squaring it, and places extra quadrature intervals around each zero, down to the width at α=1e8. The largest gap imposed in q and the Gauss–Legendre order can be adjusted. Above the endpoint cutoff the template uses its reference power. The scalar-lensing BB spectrum is computed separately, with scalar accuracy 1.5 and lens_potential_accuracy=1. It is identical across the two main tensor accuracy runs.

The *_spectra.csv tables give sky-power fractions and absolute tensor and lensing C_ell in µK². The *_scan.csv files give the quadrupole power fraction and the expected log likelihood ratio in nats for a specified alternative, by lmax and α. The *_thresholds.csv files solve for the couplings giving 0.5 and 4.5 nats. Those are information benchmarks. The amplitude-profiled columns minimize the ensemble divergence over the positive normalization of the unmodified primordial tensor spectrum. The Gaussian-lensing columns assume the scalar contribution is known. The electronics and sky-patch limitations of any real observing program need a separate likelihood.

To reproduce a joint convergence check, repeat with --accuracy 2, --order 4 and --max-step .12. This reduces the CAMB k grid from 16,746 to 7,411 samples. Repeating the refined projection for the stress endpoint with --cutoff 50 tests the high-q tail. Across the reported scan these changes each shift the fixed-amplitude tensor divergences by less than 0.012%. Quoted significant digits in the paper are substantially coarser than this numerical precision.

As a further angular check, --accuracy 4 (29,862 k samples) with the primary integration settings changes the fixed-amplitude 4.5-nat coupling from 16,404.6 to 16,403.0 and every reported divergence by at most 0.031% relative to accuracy 3.
