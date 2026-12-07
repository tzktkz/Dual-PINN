inp/ - Abaqus input decks of the CHT reference model (training geometry)
================================================================================
Three Abaqus/Standard input decks of the conjugate heat-transfer reference
model for the training geometry (n = 5 pipes, D = 0.017 m), identical except
for mesh density (mesh-independence series):

  CHT_SOLID_Hausen.inp        ~44,800 nodes /  21,760 elements
  CHT_SOLID_Hausen_M2.inp    ~172,800 nodes /  84,480 elements
  CHT_SOLID_Hausen_M3.zip    ~337,400 nodes / 168,960 elements
      (M3 deck, zipped: the raw .inp exceeds GitHub's 25 MB web-upload
       limit; unzip to obtain CHT_SOLID_Hausen_M3.inp before use)

Analysis: steady-state heat transfer (*HEAT TRANSFER), 8-node linear
continuum elements (DC3D8).

Boundary conditions
--------------------------------------------------------------------------------
  Pipe walls - 10 streamwise segments (SURF_PIPE01 ... SURF_PIPE10;
  segment 01 at the inlet, y = -L/2), with per-segment film coefficient
  h(y) and sink temperature T_b(y) back-filled from the Hausen
  developing-flow correlation used in the manuscript (D-scheme):

    segment        01       02       03    ...    09       10
    h   [W/(m^2 K)] 1013.53  582.02  477.11  ...  293.51   280.92   (decays)
    T_b [K]          278.242 278.334 278.426  ... 278.978  279.070  (rises)

  Outer surfaces (SURF_TOP / SURF_BOT / SURF_SIDE / SURF_END):
  uniform film coefficient h = 20 W/(m^2 K), sink temperature 298.15 K.

  All three decks carry identical boundary conditions; only the mesh
  differs. The segment values can be regenerated with hausenBC.m /
  h_local.m / tb_local.m at the repository root.
