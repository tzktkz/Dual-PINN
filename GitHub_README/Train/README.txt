Train/ - Training session record (the reported network)
================================================================================
This folder is the complete record of the training session that produced the
network reported in the manuscript.

Files
--------------------------------------------------------------------------------
  Snapshot_Epoch0500.mat ... Snapshot_Epoch3000.mat
      Network snapshots saved every 500 epochs (3000 epochs in total).
      Snapshot_Epoch3000.mat IS the reported network; byte-identical copies
      are also provided at the repository root and in
      "Zero-shot generalization/" (loaded by run_zeroshot_timing.m).
      Session identifiers:
        T_L,ref (lower-plate reference temperature) = 300.33 K
        final training loss (epoch 3000)            = 5.4061e3
        in-sample error vs FEM reference            = mean   4.18 K
                                                      median 2.91 K
                                                      max   24.50 K
        T_mean,L evolution: 303.86 K (epoch 1) -> 300.34 K (epoch 3000)

  输出记录.txt
      Full console log of the session: Hausen boundary summary (Re = 1494.9,
      h_loc 853.6 -> 280.8 W/(m^2 K), T_b 278.200 -> 279.095 K), collocation
      statistics, epoch-by-epoch losses, evaluation and diagnostics.
      (The file name means "console log" in Chinese.)

  Workspace_v40_nosup_v2.mat / Workspace_v40_nosup_v2_TrainResults.mat
      Complete MATLAB workspace saved at the end of the session.

  Fig_Total_Loss_Curve.png          Total-loss history (3000 epochs)
  Physics_Metrics_Evolution.png     Physics metrics vs epoch (incl. T_mean,L)
  Fig1_3D_Temperature_English.png   3-D temperature field of the prediction
  Fig_Contours_English.png          Contour comparison vs FEM reference

Retraining
--------------------------------------------------------------------------------
Running PINN_v40_Main_nosup_v2.m with the scripts at the repository root and
the default seed reproduces this session (~2 h on an NVIDIA Quadro P500).
Snapshots are written every 500 epochs, so the Snapshot_Epoch*.mat series can
be regenerated directly.
