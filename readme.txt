Raw data for ``Multistability of interstitial magnesium and its carrier recombined migration in gallium nitride''

`structures` -> Optimized POSCAR files.
`captr`      -> VASP files to calculate recombination rates
             -> POTCAR not included due to licensing, N_GW, Mg_pv_GW and Ga_GW should be used
             -> WAVECAR etc. not included due to their sizes
        *_o2t1_* -> Position linearly interpolated between `POSCAR.q2+_oct` and `q1+_oct_icx/POSCAR.o025`
        *_o2cr_* -> Position linearly interpolated between `POSCAR.q2+_oct` and `POSCAR.PointJ`
        *_crt0_* -> Position linearly interpolated between `POSCAR.PointJ` and `q00_mid_icx/POSCAR.tran`
`scripts`    -> IPYNB for computation
    `Hamiltonian.ipynb`             -> Computes Hamiltonian matrix elements
    `ScatteringStatesCorr_q1.ipynb` -> Computes cell extrapolation factor f
    `plot.ipynb`                    -> Plots computation results
