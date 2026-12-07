Zero-shot generalization/ - Unseen-geometry extrapolation tests
================================================================================
Data, figures and timing logs for the six unseen-geometry extrapolation
tests reported in the manuscript (Section 3.7 and the appendix; the text
calls them "extrapolation tests"). Every case uses the same Hausen D-scheme
pipe-wall boundary condition as the training configuration.

Cases
--------------------------------------------------------------------------------
  case   n   D [m]    Re       h_bar_m [W/(m^2 K)]   FEM nodes   mean |err| [K]
   1     3   0.019    1337.6         396.1              8,852          6.41
   2     4   0.018    1411.9         418.1             11,601          4.97
   3     6   0.016    1588.4         470.4             18,462          4.66
   4     7   0.015    1694.3         501.7             23,035          5.54
   5     8   0.014    1815.3         537.6             29,408          6.77
   6     9   0.013    1954.9         578.9             35,386          8.52

Files
--------------------------------------------------------------------------------
  GenZeroShot_case*.mat        Per-case data: PINN prediction and FEM
                               reference temperature fields on the native
                               mesh, Hausen parameters, regional diagnostics
  GenZeroShot_Summary.mat      Per-case metrics (geometry, Re, Nu_m, theta_L,
                               interface temperatures, regional errors,
                               elapsed_sec)
  GenZeroShot_case*.png        Parity (scatter) figures, PINN vs FEM
  Contour_GenZeroShot_case*.png
                               Temperature-field contour comparisons
  Snapshot_Epoch3000.mat       Copy of the reported network, loaded by
                               run_zeroshot_timing.m (byte-identical to the
                               root and Train/ copies)
  输出记录-run_zeroshot_timing20261206-1/2/3.txt
                               Console logs of three consecutive timing runs
                               (06 Dec 2026, NVIDIA Quadro P500)

Timing protocol
--------------------------------------------------------------------------------
The runtime table in the manuscript reports steady-state means over runs 2-3,
with run 1 treated as a warm-up (first-call allocation/JIT effects). The
field elapsed_sec in GenZeroShot_Summary.mat records the single-pass
generation time of run 1, so it differs slightly from the tabulated
steady-state means by design.

To reproduce: run run_zeroshot_timing.m from the repository root; it
regenerates every *.mat and *.png in this folder.
