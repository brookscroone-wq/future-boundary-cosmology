# Alternative shapes for the primordial spectrum

These scripts reproduce the additional comparisons in Section VI. The imported rational and exponential functions are shape controls. Their use here carries no assumptions about scalar physics in the original papers. The template Dust_6 denotes the smooth state shape. The coupled interval scan uses one fixed admissible rival per interval. Run in this folder in a disposable copy.

    python literature_controls.py
    python ../inputs/future-boundary-tests/sky/generate_sky.py --accuracy 4 --output angular_extra.npz
    python literature_controls.py --angular angular_extra.npz --order 6 --output controls_finer.csv
    python ../inputs/future-boundary-tests/experiments/primary/generate.py --output angular_all.npz
    python liu_uniform.py --angular angular_all.npz
    python liu_uniform.py --angular angular_all.npz --exponential 3.35 --output exp335_uniform.csv
    python liu_uniform.py --angular angular_all.npz --exponential 3 --output exp3_uniform.csv
    python liu_uniform.py --angular angular_all.npz --cutoff 160 --order 4 --trials liu_uniform.csv --output liu_uniform_ext.csv
    python liu_uniform.py --angular angular_all.npz --exponential 3.35 --cutoff 160 --order 4 --trials exp335_uniform.csv --output exp335_uniform_ext.csv
    python liu_uniform.py --angular angular_all.npz --exponential 3 --cutoff 160 --order 4 --trials exp3_uniform.csv --output exp3_uniform_ext.csv
