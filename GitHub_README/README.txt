Dual-PINN reproduction package
================================================================================
Dual physics-informed neural network (Dual-PINN) for conjugate heat transfer
(CHT) in a water-cooled plate with an embedded pipe array, using
developing-flow (Hausen) convective boundary conditions on the pipe walls
(the "D-scheme" in the manuscript).

This repository archives the complete reproduction package for the associated
manuscript (submitted to Energy, 2026): the reported network snapshots, all
training and evaluation scripts, FEM reference solutions (MATLAB PDE Toolbox
fields and Abaqus input decks), and the drivers for every experiment reported
in the text and appendices.

Repository layout
--------------------------------------------------------------------------------
Core pipeline
  PINN_v40_Main_nosup_v2.m        End-to-end main script: collocation points,
                                  FEM reference (Hausen BC), training,
                                  evaluation, workspace/snapshot saving
  train_PINN_v40_nosup_v2.m       Custom training loop (called by main script)
  loss_nosup_v2.m                 Composite loss (pointwise h(y)/T_b(y)
                                  pipe-wall Robin term, weak anchors, etc.)
  hausenBC.m / h_local.m / tb_local.m
                                  Hausen developing-flow BC utilities:
                                  local/mean film coefficient h(y) and bulk
                                  temperature T_b(y) along the flow
  calc_theta_L.m                  One-dimensional interface-temperature model
                                  (theta_L diagnostic)
  build_features_lower.m / build_features_upper.m
                                  Input-feature construction for the two subnets
  predict_PINN_v34.m / predict_T_L.m / predict_T_U.m
                                  Inference helpers
  evaluate_snapshot_v5.m          Evaluate a saved snapshot against the FEM
                                  reference
  audit_physics_residuals.m       Physics-residual audit of a snapshot
  diag_interface_jump.m           Interface-jump diagnostics

Experiment drivers
  run_M1_ablation.m               M1  loss-component ablation
  run_M2_inverse.m (+ train_M2_inverse.m, loss_M2_inverse.m)
                                  M2  inverse identification of the heat input
  run_M3_Qheat.m / run_M3_offcurve.m
                                  M3  off-design heat-load tests
  compute_Spearman_M5.m           M5  Spearman rank-sensitivity analysis
  run_M7_mesh_independence.m      M7  FEM mesh-refinement study
  run_M8a_datadriven.m (+ train_datadriven_v1.m, loss_datadriven_v1.m)
                                  M8a purely data-driven baseline
  run_M8c_RSM.m                   M8c response-surface baseline
  compute_Table7_ext.m            Extended quantities for Table 7
  run_zeroshot_timing.m           Unseen-geometry extrapolation tests (6 cases)
                                  with per-case FEM/PINN timing; regenerates
                                  everything under "Zero-shot generalization/"
  run_optimization_surrogate.m (+ calibrate_optimization_surrogate.m,
  obj_pinn_temperature.m, obj_fem_temperature.m)
                                  Design-optimization study (Route A: PINN
                                  surrogate, Route B: FEM-in-the-loop)
  plot_FigureA1_thermal_resistance.m
                                  Appendix Figure A1 (thermal-resistance
                                  network schematic)
  plot_FigureR7_identifiability.m Appendix identifiability figure

Data folders
  Train/                          Full record of the training session that
                                  produced the reported network
                                  (see Train/README.txt)
  Zero-shot generalization/       Data, figures and timing logs of the six
                                  unseen-geometry tests (see folder README.txt)
  inp/                            Abaqus input decks of the CHT reference
                                  model, three mesh levels (see inp/README.txt)

Key data files (root)
  Snapshot_Epoch3000.mat          The reported network (byte-identical copies
                                  also in Train/ and Zero-shot generalization/)
  Calibration_Surrogate.mat       One-time surrogate calibration: 12-point DoE,
                                  fitted coefficients, provenance/protocol
  Optimization_Results.mat, OptLog_A_PINN.mat, OptLog_B_FEM.mat,
  Optimization_*.png, 输出记录_optimization_surrogate.txt
                                  Optimization results, iteration logs and
                                  console record

Requirements
--------------------------------------------------------------------------------
  - MATLAB R2025a (developed with 25.1.0.2973910, Update 1)
  - Deep Learning Toolbox         (dlnetwork, custom training loop)
  - PDE Toolbox                   (femodel/multicuboid; FEM reference solutions)
  - Parallel Computing Toolbox    (GPU; all timings in the manuscript measured
                                   on an NVIDIA Quadro P500, compute capability
                                   6.1, 2.1 GB VRAM)
  - Global Optimization Toolbox   (surrogateopt; optimization drivers)
  - Statistics and Machine Learning Toolbox (Spearman correlation)
  - Abaqus/Standard               (steady-state heat transfer, DC3D8) to run
                                   the input decks in inp/

Quick start
--------------------------------------------------------------------------------
  1. Place all *.m files in one folder.
  2. Evaluate the reported network: run PINN_v40_Main_nosup_v2.m (full
     pipeline including the FEM reference), or load Snapshot_Epoch3000.mat
     from evaluate_snapshot_v5.m.
  3. Unseen-geometry extrapolation tests (6 cases incl. timing):
     run_zeroshot_timing.m  (loads the adjacent Snapshot_Epoch3000.mat and
     regenerates all *.mat / *.png under "Zero-shot generalization/")
  4. Retrain from scratch: run PINN_v40_Main_nosup_v2.m (~2 h wall-clock on
     the reference GPU; snapshots are saved every 500 epochs).

Reproducibility notes
--------------------------------------------------------------------------------
  - The 500 weak anchor points are generated at runtime with rng(42);
    no separate anchor file is needed.
  - The reported network (Snapshot_Epoch3000.mat) is identified by
    T_L,ref = 300.33 K and final training loss 5.4061e3; its in-sample
    error vs the FEM reference is mean 4.18 K / median 2.91 K / max 24.50 K.
  - Timing protocol: reported runtimes are steady-state means over
    consecutive runs 2-3 after one warm-up run on the Quadro P500
    (see "Zero-shot generalization/README.txt" for details).
  - The FEM reference temperature fields are stored inside the per-case
    *.mat files (variable T_fem on the native mesh); the corresponding
    Abaqus models are in inp/.

License and contact
--------------------------------------------------------------------------------
  See LICENSE. For questions, contact the corresponding author
  (see the associated manuscript).
