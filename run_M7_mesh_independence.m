% run_M7_mesh_independence.m
% ------------------------------------------------------------------------
% M7: Mesh-refinement study for the MATLAB (PDE Toolbox) reference model.
% Response to Reviewer 1, Comment M7 — training geometry + one unseen
% geometry, two refinement levels (Hface = D/5 baseline -> D/8 refined).
%
% Usage:  put this file in the same folder as hausenBC.m / h_local.m /
%         tb_local.m (the D-scheme code package), then run (F5).
% Output: one  M7_ROW|...  line per solve + a summary table.
%         Paste the console output back for the letter.
% ------------------------------------------------------------------------
clear; clc;

%% ---- constants (identical to run_zeroshot_timing.m / main script) ----
W = 0.2;  L = 0.4;  H = 0.02;
k_plate = 0.5;   k_block = 80;
Q_heat  = 500/(W*L*H);
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;  k_water = 0.598;

%% ---- study matrix: {name, n, D} x mesh divider {5, 8} ----
cases = {'train_n5_D017', 5, 0.017; ...   % training geometry
         'unseen_n9_D013', 9, 0.013};     % worst zero-shot geometry
divs  = [5, 8];                            % Hface = D/5 -> D/8

%% ---- fixed probe set on the interface plane z = H (mesh-independent) ----
[xq, yq] = meshgrid(linspace(0.01, W-0.01, 37), linspace(-L/2+0.01, L/2-0.01, 77));
xq = xq(:).';  yq = yq(:).';  zq = H * ones(size(xq));

R = cell(size(cases,1), numel(divs));

fprintf('===== M7 mesh-refinement study (MATLAB PDE Toolbox reference) =====\n');
for ic = 1:size(cases,1)
    cname = cases{ic,1};  n = cases{ic,2};  D = cases{ic,3};
    edgeGap = 1.1*D/2;
    P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
                  'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
                  'QWater', 415.9 * n / 5);
    if n == 1, pipe_xc = W/2; else, pipe_xc = linspace(edgeGap, W-edgeGap, n); end

    % geometry (same construction as production scripts)
    g = multicuboid(W, L, [H H], ZOffset=[0 H]);
    g = fegeometry(translate(g, [W/2, 0, 0]));
    gCyl = fegeometry(multicylinder(D/2, L));
    gCyl = rotate(gCyl, 90, [0 0 0], [1 0 0]);
    gPipes = fegeometry;
    for kk = pipe_xc
        gPipes = union(gPipes, translate(gCyl, [kk, L/2, H/2]));
    end
    g = subtract(g, gPipes);

    for id = 1:numel(divs)
        dv = divs(id);
        m2 = femodel(AnalysisType="thermalSteady", Geometry=g);
        m2.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
        m2.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
        m2.CellLoad(2) = cellLoad(Heat=Q_heat);
        m2.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
            faceLoad(ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
        hFace  = @(location,~) h_local(location.y + L/2, P_hw);
        TbFace = @(location,~) tb_local(location.y + L/2, P_hw);
        m2.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
            AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));
        m2 = generateMesh(m2, Hface={1:n, D/dv}, GeometricOrder="linear");

        t0 = tic;
        Tr = solve(m2);
        t_sol = toc(t0);

        T = Tr.Temperature;
        nn = size(m2.Mesh.Nodes, 2);
        ne = size(m2.Mesh.Elements, 2);
        Ti = interpolateTemperature(Tr, xq, yq, zq);   % fixed probe set, z = H
        r = struct('nodes', nn, 'elems', ne, ...
                   'Tmax', max(T), 'Tmin', min(T), 'Tmean', mean(T), ...
                   'Tintf_mean', mean(Ti), 'Tintf_max', max(Ti), 't', t_sol);
        R{ic,id} = r;
        fprintf('M7_ROW|%s|n=%d|D=%.4f|D/%d|nodes=%d|elems=%d|Tmax=%.4f|Tmin=%.4f|Tmean=%.4f|Tintf_mean=%.4f|Tintf_max=%.4f|solve=%.1fs\n', ...
            cname, n, D, dv, nn, ne, r.Tmax, r.Tmin, r.Tmean, r.Tintf_mean, r.Tintf_max, t_sol);
    end
end

%% ---- summary: change from D/5 to D/8 ----
fprintf('\n===== summary (refined D/8 vs baseline D/5) =====\n');
for ic = 1:size(cases,1)
    a = R{ic,1};  b = R{ic,2};
    fprintf('%s: dT_max = %+.4f K (%+.3f%%) | dT_intf_mean = %+.4f K | nodes %d -> %d\n', ...
        cases{ic,1}, b.Tmax-a.Tmax, 100*(b.Tmax-a.Tmax)/a.Tmax, ...
        b.Tintf_mean-a.Tintf_mean, a.nodes, b.nodes);
end
fprintf('pass criterion: |dT_max| < 0.5 K and |dT_intf_mean| < 0.5 K\n');
