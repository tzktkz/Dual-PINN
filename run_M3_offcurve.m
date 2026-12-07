% run_M3_offcurve.m — M3 答复（i）：补偿曲线外（off-curve）几何的 FEM 参考 + PINN zero-shot 评估
%
% 目的：审稿人 M3 要求"至少一个离曲线或非均匀布局算例"。本脚本在
%   补偿曲线 D = 0.022 − 0.001n 之外取一个组合：n = 5（训练值）配 D = 0.013
%   （曲线上 n=9 的值），离曲线 4 mm，但仍在声明设计域 n∈{3..9}、
%   D∈[0.013,0.019] 之内——是"域内离曲线"的最干净测法。
%   如需改试 D=0.012（出域）或非均匀布局，只改下面 CASE 区即可。
%
% 协议与 run_zeroshot_timing.m（20261109 计时版）逐行一致：
%   Hausen 发展段边界 h(y)/T_b(y)（hausenBC/h_local/tb_local，R2025a 恒等拆分），
%   Hface={1:n, D/5} 线性四面体，x-z 平面径向管壁判据，rng(42) 重放 500 个
%   弱锚点取 T_intf_est，predict_T_L/T_U 前向（18 维基线快照）。
%
% ★ 依赖：请把本脚本放在 PINN_Hausen_D 同一文件夹（需 hausenBC.m / h_local.m /
%   tb_local.m / calc_theta_L.m / build_features_lower.m / build_features_upper.m /
%   predict_T_L.m / predict_T_U.m），且 Snapshot_Epoch3000.mat 必须是
%   18 维基线快照（mean 4.18 / median 2.91 / max 24.50 K；如跑过 M1 消融，
%   请先与 baseline_A_full_backup 核对恢复）。
%
% 输出：命令窗口打印 M3_ROW 标记行（贴回给我填答复信 Table/段落），
%   并保存 M3_offcurve_n5_D013.mat（全场 T_fem/T_pinn/err 与分区索引）。
%
% 用法: run_M3_offcurve

clear; clc; close all;
rng(42);

%% ===== 固定参数（与主脚本一致）=====
W = 0.2;  L = 0.4;  H = 0.02;
k_plate = 0.5;   k_block = 80;
Q_heat  = 500/(W*L*H);
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;
k_water = 0.598;
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;
T_half   = (T_air + 80 - T_cool)/2;
tol = 1e-3;
z_min_L_eval = 0.0050;
z_max_L_eval = 0.9950;
FEAT_DIM_EXPECT = 18;

%% ===== 离曲线用例（改这里可换组合）=====
case_n    = 5;
case_D    = 0.013;      % 补偿曲线在 n=5 处为 D=0.017；0.013 为曲线远端值
case_name = {'offcurve_n5_D013'};
n_cases   = numel(case_n);

%% ===== 加载网络 =====
snapfile = 'Snapshot_Epoch3000.mat';
assert(exist(snapfile, 'file') == 2, '找不到 %s', snapfile);
S = load(snapfile);
net_L = S.snapshot.net_L;
net_U = S.snapshot.net_U;
fprintf('已加载网络: %s（源 epoch %d）\n', snapfile, S.snapshot.epoch);
fprintf('★ 请确认该快照为 18 维基线（mean 4.18/median 2.91/max 24.50 K）\n\n');

fprintf('========================================\n');
fprintf('=== M3 离曲线算例（%d 个，Hausen D方案） ===\n', n_cases);
fprintf('========================================\n');

for ic = 1:n_cases
    t_start = tic;
    n = case_n(ic);
    D = case_D(ic);
    cname = case_name{ic};

    fprintf('\n【案例 %d/%d】%s (n=%d, D=%.4f m)\n', ic, n_cases, cname, n, D);
    fprintf('----------------------------------------\n');

    %% ----- Hausen 物理参数（与生产脚本同一行） -----
    edgeGap = 1.1*D/2;
    P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
                  'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
                  'QWater', 415.9 * n / 5);
    Re = 4*m_dot/(pi*D*mu);
    [~, ~, h_bar_m, Nu_m_L] = hausenBC(L, P_hw);
    fprintf('  Re=%.1f, Nu_m(L)=%.2f, h̄_m(L)=%.1f W/(m²·K)\n', Re, Nu_m_L, h_bar_m);

    %% ----- 管道位置 -----
    if n == 1
        pipe_xc = W/2;
    else
        pipe_xc = linspace(edgeGap, W-edgeGap, n);
    end
    if n > 1
        spacing = diff(pipe_xc);
        assert(min(spacing) >= D, '管道重叠 (min spacing=%.4f < D=%.4f)', min(spacing), D);
    end

    %% ----- 几何 + 网格（与主脚本同一构造，面编号一致） -----
    t_geo_fem = tic;
    g = multicuboid(W, L, [H H], ZOffset=[0 H]);
    g = fegeometry(translate(g, [W/2, 0, 0]));
    gCyl = fegeometry(multicylinder(D/2, L));
    gCyl = rotate(gCyl, 90, [0 0 0], [1 0 0]);
    gPipes = fegeometry;
    for kk = pipe_xc
        gPipes = union(gPipes, translate(gCyl, [kk, L/2, H/2]));
    end
    g = subtract(g, gPipes);

    model = femodel(AnalysisType="thermalSteady", Geometry=g);
    model = generateMesh(model, Hface={1:n, D/5}, GeometricOrder="linear");
    mesh = model.Mesh;
    X = mesh.Nodes(1,:);  Y = mesh.Nodes(2,:);  Z = mesh.Nodes(3,:);
    N = length(X);
    fprintf('  网格: %d 节点\n', N);

    %% ----- 配点分类（x-z 平面径向判据，与主脚本 Step 3 一致） -----
    is_pipe = false(1,N);
    for kk = 1:n
        dx = X - pipe_xc(kk);  dz = Z - H/2;
        r = sqrt(dx.^2 + dz.^2);
        is_pipe = is_pipe | (abs(r - D/2) < tol);
    end
    is_bottom = abs(Z - 0)   < tol;
    is_top    = abs(Z - 2*H) < tol;
    is_left   = abs(X - 0)   < tol;
    is_right  = abs(X - W)   < tol;
    is_back   = abs(Y + L/2) < tol;
    is_front  = abs(Y - L/2) < tol;
    is_ext = (is_bottom | is_top | is_left | is_right | is_back | is_front) & ~is_pipe;
    is_interface = abs(Z - H) < tol & ~is_pipe;
    is_int_lower = ~is_pipe & ~is_ext & ~is_interface & (Z < H - tol);
    is_int_upper = ~is_pipe & ~is_ext & ~is_interface & (Z > H + tol);

    idx_int_L    = find(is_int_lower);
    idx_int_U    = find(is_int_upper);
    idx_pipe_L   = find(is_pipe);
    idx_ext_L    = find(is_ext & (Z < H));
    idx_ext_U    = find(is_ext & (Z >= H));
    idx_intf_all = find(is_interface);

    %% ----- FEM 参考解（Hausen h(y)/T_b(y) 管壁边界） -----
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
    m2 = generateMesh(m2, Hface={1:n, D/5}, GeometricOrder="linear");
    T_fem = reshape(solve(m2).Temperature, 1, []);
    fprintf('  FEM(Hausen): 均值=%.2f K, 极差=%.2f K, T_max=%.4f K\n', ...
        mean(T_fem), max(T_fem)-min(T_fem), max(T_fem));
    F3 = scatteredInterpolant(X', Y', Z', T_fem', 'linear', 'nearest');
    fprintf('  [计时] FEM 前处理+求解: %.2f s\n', toc(t_geo_fem));

    %% ----- T_intf_est：弱锚点协议（与训练一致） -----
    rng(42);
    n_weak = 500;
    z_min_weak = H + 0.2*H;  z_max_weak = 2*H;
    X_weak_U = W * rand(1, n_weak);
    Y_weak_U = -L/2 + L * rand(1, n_weak);
    Z_weak_U = z_min_weak + (z_max_weak - z_min_weak) * rand(1, n_weak);
    T_weak_U = F3(X_weak_U, Y_weak_U, Z_weak_U);
    T_interface_est_eval = mean(T_weak_U);
    T_intf_face = mean(T_fem(is_interface));
    fprintf('  [T_intf] 弱锚点FEM均值=%.2f K（采用）, 界面面均值=%.2f K\n', ...
        T_interface_est_eval, T_intf_face);

    %% ----- PINN 前向预测 -----
    t_inf = tic;
    T_pinn = zeros(1, N);

    idx_lower = find(Z < H);
    feat_lower = build_features_lower(X(idx_lower), Y(idx_lower), Z(idx_lower), ...
        pipe_xc, W, L, H, D, n);
    assert(size(feat_lower, 1) == FEAT_DIM_EXPECT, ...
        '特征维度=%d ≠ %d：快照或特征脚本不是 18 维基线', ...
        size(feat_lower, 1), FEAT_DIM_EXPECT);
    T_lower = predict_T_L(net_L, dlarray(feat_lower, 'CB'), ...
        T_cool, T_interface_est_eval, T_half, z_min_L_eval, z_max_L_eval);
    T_pinn(idx_lower) = extractdata(T_lower);

    idx_upper = find(Z >= H);
    feat_upper = build_features_upper(X(idx_upper), Y(idx_upper), Z(idx_upper), W, L, H);
    T_upper = predict_T_U(net_U, dlarray(feat_upper, 'CB'), ...
        T_interface_est_eval, T_half);
    T_pinn(idx_upper) = extractdata(T_upper);
    fprintf('  [计时] PINN 特征+前向: %.3f s\n', toc(t_inf));

    %% ----- 误差分析 -----
    err = abs(T_pinn(:) - T_fem(:));
    fprintf('\n  === 误差 ===\n');
    fprintf('  整体:      mean=%.4f K, median=%.4f K, max=%.4f K\n', ...
        mean(err), median(err), max(err));
    fprintf('  下板内点:   %.4f K\n', mean(err(idx_int_L)));
    fprintf('  下板管壁:   %.4f K\n', mean(err(idx_pipe_L)));
    fprintf('  下板外边界: %.4f K\n', mean(err(idx_ext_L)));
    fprintf('  界面:       %.4f K\n', mean(err(idx_intf_all)));
    fprintf('  上板外边界: %.4f K\n', mean(err(idx_ext_U)));
    fprintf('  上板内点:   %.4f K\n', mean(err(idx_int_U)));
    fprintf('  T_max: FEM=%.4f K, PINN=%.4f K, Δ=%+.4f K\n', ...
        max(T_fem), max(T_pinn), max(T_pinn)-max(T_fem));

    %% ----- M3_ROW 标记行（贴回填表用） -----
    fprintf(['\nM3_ROW|%s|n=%d|D=%.4f|nodes=%d|elems=%d|' ...
        'err_overall=%.4f|median=%.4f|max=%.4f|int_L=%.4f|pipe=%.4f|' ...
        'ext_L=%.4f|intf=%.4f|ext_U=%.4f|int_U=%.4f|' ...
        'T_intf_est=%.4f|T_intf_face=%.4f|Tmax_FEM=%.4f|Tmax_PINN=%.4f\n'], ...
        cname, n, D, N, size(m2.Mesh.Elements,2), ...
        mean(err), median(err), max(err), mean(err(idx_int_L)), ...
        mean(err(idx_pipe_L)), mean(err(idx_ext_L)), mean(err(idx_intf_all)), ...
        mean(err(idx_ext_U)), mean(err(idx_int_U)), ...
        T_interface_est_eval, T_intf_face, max(T_fem), max(T_pinn));

    %% ----- 保存 -----
    save(sprintf('M3_%s.mat', cname), ...
        'T_fem', 'T_pinn', 'err', 'X', 'Y', 'Z', ...
        'idx_int_L', 'idx_pipe_L', 'idx_ext_L', 'idx_intf_all', ...
        'idx_ext_U', 'idx_int_U', 'n', 'D', 'pipe_xc', 'h_bar_m', 'Nu_m_L', ...
        'T_interface_est_eval', 'T_intf_face');
    fprintf('  已保存 M3_%s.mat（耗时 %.1f s）\n', cname, toc(t_start));
end

fprintf('\n=== 参照：6 个在曲线上未见几何的平均整体误差为 6.15 K（Table R6 口径） ===\n');
fprintf('=== 完成。请把 M3_ROW 行贴回。 ===\n');
