# Frequency maximization of planar structures: code for the paper

This branch reproduces every table and figure of

> P. Tauzowski, B. Błachowski, *Frequency Maximization of Planar Structures Using
> Quasi-Static Approximation in Topology Optimization*, Applied Sciences, 2026.

It contains three topology-optimization methods for the fundamental eigenfrequency of
2D plane-stress structures and one script for each numerical example of the paper.

| Method | File | In the paper |
| --- | --- | --- |
| Proposed quasi-static method | `solvers/proposed/proposed_freq.m` | Section 2.2, Algorithm 3 |
| Yuksel & Yilmaz (2025), two static stages | `solvers/yuksel/yuksel_freq.m` | Section 2.1.2, Algorithm 2 |
| Du & Olhoff (2007), bound formulation | `solvers/du_olhoff/du_olhoff.m` | Section 2.1.1, Algorithm 1, Section 3.1 |

## Quick start

MATLAB R2025b (R2023b or newer should work) with the Image Processing Toolbox (used by
the Yuksel–Yilmaz filter). From the repository root:

```matlab
setup_paths
run_all(true)          % every script on coarse meshes, about 30 min
```

`run_all` without arguments reproduces everything at the resolution of the paper. This
takes about 11 h, because the Du–Olhoff runs dominate. Each script can be run on its own,
and most accept `true` for a quick check on coarse meshes. Results are written to
`results/<script name>/`.

## Which script reproduces what

The scripts in `paper/` are named after the sections of the paper.

| Script (`paper/`) | Section | Reproduces | Full run time* |
| --- | --- | --- | --- |
| `sec2_2_method_steps` | 2.2 | Figures 1–4: steps of the method | < 1 min |
| `sec2_3_spectral_check` | 2.3 | Table 1: compliance versus fundamental frequency, modal mass | 3 min |
| `sec4_1_ss_beam_benchmark` | 4.1 | Table 2, Figures 5–8: nine-mesh benchmark of the three methods | 3 h |
| `sec4_1_matched_settings` | 4.1 | Tables 3–4: native versus matched settings | 2 h |
| `sec4_1_tolerance` | 4.1 | Table 5: stopping tolerance 10⁻³, cost breakdown | 20 min |
| `sec4_1_frequency_histories` | 4.1 | Figure 9: frequency histories at 240×30 | 3 min |
| `sec4_2_clamped_beam` | 4.2 | Table 6, Figures 10–11: load weighting α, mode switching | 3 min |
| `sec4_3_building` | 4.3 | Table 7, Figure 12: building; choice of the reference shape | 4 min |
| `sec4_4_load_sensitivity` | 4.4 | Table 8: load sensitivity, optimizer, volume constraint | 5 min |
| `sec4_5_direct_comparison` | 4.5 | Table 9, Figures 13–14: comparison with direct optimization | 45 min |
| `sec4_6_mesh_convergence` | 4.6 | Table 10, Figure 15: mesh convergence with a physical filter radius | 4 h** |
| `sec4_7_concentrated_mass` | 4.7 | Table 11, Figure 16: concentrated nonstructural mass | 10 min |

Verification scripts in `paper/checks/`:

| Script | Checks | Run time* |
| --- | --- | --- |
| `check_mode_selection` | Appendix A: thresholds of the structural-mode selection | 15 min |
| `check_du_olhoff_reference` | Section 3.1, Appendix B: Du–Olhoff implementation against the published benchmark | 3 min |
| `check_full_derivative_fd` | Section 4.4, Appendix B: finite-difference check of Eq. (16) | 1 min |
| `check_sign_invariance` | Section 4.2: sign invariance of Eq. (15) | 1 min |
| `check_phi2_tracking` | Sections 4.2–4.3: distribution of φ₂⁽⁰⁾ over the modes (Tables 6 and 7) | 2 min |

\*Single thread on an Apple-silicon laptop. Wall times depend on the machine; iteration
counts and frequencies do not. Scripts that compare with a printed value report the
difference, for example `gap ss_beam_400x50_vf50  -4.08 (paper -4.1 %)`.

\*\*Plus 2.5 h for the Du–Olhoff designs of Table 2 if `sec4_1_ss_beam_benchmark` has not
been run before; its designs are reused.

The run times printed in Table 2 are stored in `paper/reference/table2_paper.csv`.
`sec4_1_ss_beam_benchmark('reference')` draws Figure 8 and its fits from this file
without any optimization.

## Layout

```
setup_paths.m        adds the folders below to the MATLAB path
configs/             the examples: problem_ss_beam, problem_clamped_beam, problem_building,
                     problem_ss_beam_mass (beam with a concentrated mass, Section 4.7)
solvers/proposed/    proposed method (MMA only for Table 8)
solvers/yuksel/      Yuksel–Yilmaz method
solvers/du_olhoff/   Du–Olhoff bound formulation (with Svanberg's MMA, 2007 version)
solvers/common/      Q4 mesh, assembly, stagnation_x stop, common modal evaluator, MAC, plots
paper/               one script per example of the paper (table above) and run_all
paper/checks/        verification scripts
paper/helpers/       functions shared by the scripts: α sweep, Figure 8, Figure 11
paper/reference/     run times printed in Table 2
```

## Conventions shared by all scripts

- **Elements** are numbered column by column from the bottom-left corner
  (`e = ely + elx*nely + 1`). The Du–Olhoff and Yuksel–Yilmaz solvers number internally
  from the top (as in top88/top99neo) and return their designs in this common numbering.
- **Stopping rule**: `stagnation_x` of Section 2.5 with W = 10 and ε_x = ε_M = 10⁻²
  (`solvers/common/stagnation_x.m`) for every method.
- **Reported frequencies** are the lowest *structural* frequencies of the final design
  under the common evaluator (`solvers/common/structural_modes.m`): SIMP stiffness with
  E_min = 10⁻⁶E₀, linear mass, modes localized in elements with x ≤ 0.1 excluded
  (Section 2.4).
- **Single thread**: `setup_paths` calls `maxNumCompThreads(1)`. Multithreaded BLAS changes
  the order of floating-point sums, which can move a design to a slightly different local
  optimum.

## Relation to the research code

The solvers here are compact versions of the research code on the branch
`revision-applsci` of the same repository, with which the results of the paper were
first computed.

## References

- J. Du, N. Olhoff, Struct. Multidisc. Optim. 34 (2007) 91–110, doi:10.1007/s00158-007-0101-y
- O. Yuksel, C. Yilmaz, Engineering Computations 42 (2025) 3194–3214, doi:10.1108/EC-03-2025-0278
- K. Svanberg, Int. J. Numer. Meth. Eng. 24 (1987) 359–373 (MMA)
- N. L. Pedersen, Struct. Multidisc. Optim. 20 (2000) 2–11
- O. Sigmund, Mech. Struct. Mach. 25 (1997) 493–524 (sensitivity filter)
