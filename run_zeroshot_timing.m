function run_zeroshot_timing
% 泛化测试：加载 D 方案（Hausen）18 维基线网络，对 6 个新几何 zero-shot 预测
%
% ★★★ 20261109 D方案改写（相对 v22 旧版的变化）★★★
%   1) 快照改读 Snapshot_Epoch3000.mat（18 维基线：mean 4.18 / median 2.91 /
%      max 24.50 K）。★ 若该文件曾被 21 维实验覆盖，需先在终态代码
%      （ADD_THROAT_TIER2=false）下重跑 3000 轮恢复，否则维度守卫会报错。
%   2) FEM 参考解全部改用 Hausen 发展段边界 h(y)/T_b(y)（hausenBC.m，
%      R2025a 恒等拆分：ConvectionCoefficient=h(y)、AmbientTemperature=0、
%      Heat=h(y)·T_b(y)），6 个几何逐案重解；每案例 P_hw 按 n、D 重建，
%      QWater = 415.9×n/5（单管吸热≈常数：固定单管流量下 Re·Pr·D 与 D 无关，
%      Nu_m(L)≈12.58 对所有案例相同，h̄_m∝1/D；如需其他假设改此行即可）。
%   3) 管壁判据修复：旧版球面判据（dx²+dy²+dz²，v12 遗留 bug，只抓 y=+L/2
%      端环）→ x-z 平面径向判据（与主脚本 Step 3 一致）。
%   4) ★ 删除旧版"θ_L 动态修正"技巧：该技巧针对 v22 时代 predict_T_L 内
%      硬编码 θ_L=0.40 的旧基线公式；D 方案 predict_T_L 基线只含
%      theta_contact=0.80 与 T_intf_est（θ_L 已退化为训练期 T_L_ref 锚定，
%      不进预测公式）。预测直接喂新几何的 T_intf_est。
%      θ_L 仍由 calc_theta_L 逐案计算并列入汇总表（供论文表 7 报告）。
%   5) T_intf_est 协议与训练完全一致：rng(42) 重放 500 个弱锚点
%      （z∈[1.2H,2H]，y∈[-L/2,L/2]——旧版 y 少写 -L/2 已修），在该案例的
%      Hausen FEM 场上 F3 插值取均值。同时打印 1D 解析估计（h̄_m 版）与
%      界面面均值作诊断对照（1D 高估 ~17 K 的诚实叙事见修改说明 §12）。
%   6) 依赖包内独立文件：hausenBC/h_local/tb_local/calc_theta_L/
%      build_features_lower/build_features_upper/predict_T_L/predict_T_U，
%      请把本脚本放在 PINN_Hausen_D 同一文件夹运行。
%
% 用法: run_zeroshot_timing
% ★ 计时版（20261109）：在原版基础上额外输出——
%   [GPU] 设备型号/计算能力/显存；逐案例 t_FEM（几何+网格+FEM求解+插值器）
%   与 t_infer（特征构建+双网络前向）；末尾 100 次纯前向微基准；
%   平衡点 N* = (t_train + t_FEM,train)/(t_FEM − t_infer)。
%   训练几何（n=5, D=0.017）FEM 锚点耗时 t_FEM_tr 由脚本自动实测，两个选项的 N* 同时输出。

clear; clc; close all;
rng(42);

%% ===== 硬件信息（供论文 §3.6 成本对比表）=====
fprintf('=== 硬件环境 ===\n');
fprintf('  [MATLAB] %s\n', version);
try
    gd = gpuDevice;
    fprintf('  [GPU] %s | 计算能力 CC %s | 显存 %.1f GB\n', ...
        gd.Name, gd.ComputeCapability, gd.TotalMemory/1e9);
catch ME
    fprintf('  [GPU] 不可用: %s\n', ME.message);
end
fprintf('\n');

%% ===== 加载训练好的网络（18 维基线快照）=====
snapfile = 'Snapshot_Epoch3000.mat';

%% ===== M1 消融覆盖块 A（快照切换）—— 无 M1_CONFIG.mat 时完全不动 =====
if exist('M1_CONFIG.mat', 'file')
    CFG = load('M1_CONFIG.mat'); CFG = CFG.CFG;
    if ~isempty(CFG.snapfile), snapfile = CFG.snapfile; end   % Snapshot_M1_<tag>_Epoch3000.mat
end
assert(exist(snapfile, 'file') == 2, '找不到 %s', snapfile);
S = load(snapfile);
net_L = S.snapshot.net_L;
net_U = S.snapshot.net_U;
fprintf('已加载网络: %s（源 epoch %d）\n', snapfile, S.snapshot.epoch);
fprintf('  net_L: %d 层, net_U: %d 层\n', ...
    numel(net_L.Layers), numel(net_U.Layers));
fprintf('  ★ 要求: 18 维基线快照（mean 4.18/median 2.91/max 24.50 K）\n\n');

%% ===== 6 个泛化案例 =====
case_n    = [3,  4,  6,  7,  8,  9];
case_D    = [0.019, 0.018, 0.016, 0.015, 0.014, 0.013];
case_name = {'case1_n3_D019', 'case2_n4_D018', 'case3_n6_D016', ...
             'case4_n7_D015', 'case5_n8_D014', 'case6_n9_D013'};
n_cases   = numel(case_n);

%% ===== 固定参数（与主脚本一致）=====
W = 0.2;  L = 0.4;  H = 0.02;
k_plate = 0.5;   k_block = 80;
Q_heat  = 500/(W*L*H);
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;
k_water = 0.598;
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;
T_center = (T_cool + T_air + 80)/2;   %#ok<NASGU> % 保留与主脚本一致的定义
T_half   = (T_air + 80 - T_cool)/2;
tol = 1e-3;

% 训练时的下板 z_n 范围（评估固定值，与 evaluate_snapshot_v5 一致）
z_min_L_eval = 0.0050;
z_max_L_eval = 0.9950;

% 特征维度守卫：18 = 基线（ADD_THROAT_TIER2=false）
FEAT_DIM_EXPECT = 18;

%% ===== 结果存储 =====
results = struct();
results.case_name    = strings(n_cases, 1);
results.n            = zeros(n_cases, 1);
results.D            = zeros(n_cases, 1);
results.Re           = zeros(n_cases, 1);
results.Nu_m         = zeros(n_cases, 1);           % ★ Hausen Nu_m(L)
results.h_bar_m      = zeros(n_cases, 1);           % ★ 沿程均值 h̄_m(L)
results.theta_L_raw  = nan(n_cases, 1);
results.theta_L_new  = nan(n_cases, 1);             % raw + δ(0.055)
results.T_intf_1D    = nan(n_cases, 1);             % 1D 解析估计（诊断）
results.T_intf_est   = nan(n_cases, 1);             % 弱锚点 FEM 均值（使用）
results.T_intf_face  = nan(n_cases, 1);             % 界面面均值（诊断）
results.FEM_mean     = zeros(n_cases, 1);
results.FEM_range    = zeros(n_cases, 1);
results.err_overall  = zeros(n_cases, 1);
results.err_median   = zeros(n_cases, 1);           % ★ 新增中位数
results.err_max      = zeros(n_cases, 1);           % ★ 新增最大值
results.err_int_L    = zeros(n_cases, 1);
results.err_pipe     = zeros(n_cases, 1);
results.err_ext_L    = zeros(n_cases, 1);
results.err_intf     = zeros(n_cases, 1);
results.err_ext_U    = zeros(n_cases, 1);
results.err_int_U    = zeros(n_cases, 1);
results.elapsed_sec  = zeros(n_cases, 1);

%% ===== 逐个案例 =====
fprintf('========================================\n');
fprintf('=== Zero-Shot 泛化测试（%d 个案例，Hausen D方案）===\n', n_cases);
fprintf('========================================\n');

for ic = 1:n_cases
    t_start = tic;
    n = case_n(ic);
    D = case_D(ic);
    cname = case_name{ic};

    fprintf('\n【案例 %d/%d】%s (n=%d, D=%.4f m)\n', ...
        ic, n_cases, cname, n, D);
    fprintf('----------------------------------------\n');

    %% ----- Hausen 物理参数（每案例重建 P_hw） -----
    edgeGap = 1.1*D/2;
    P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
                  'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
                  'QWater', 415.9 * n / 5);   % ★ 单管吸热≈常数假设（见文件头说明）
    Re = 4*m_dot/(pi*D*mu);
    [~, ~, h_bar_m, Nu_m_L] = hausenBC(L, P_hw);        % 沿程平均
    [h_in,  Tb_in ] = hausenBC(0.02, P_hw);             % 近入口
    [h_out, Tb_out] = hausenBC(L-0.02, P_hw);           % 近出口

    fprintf('  Re=%.1f, Nu_m(L)=%.2f, h̄_m(L)=%.1f W/(m²·K)\n', Re, Nu_m_L, h_bar_m);
    fprintf('  h_loc: 入口侧 %.1f → 出口侧 %.1f;  T_b: %.3f → %.3f K\n', ...
        h_in, h_out, Tb_in, Tb_out);

    %% ----- 管道位置 -----
    if n == 1
        pipe_xc = W/2;
    else
        pipe_xc = linspace(edgeGap, W-edgeGap, n);
    end

    % 间距检查
    if n > 1
        spacing = diff(pipe_xc);
        if min(spacing) < D
            fprintf('  ⚠️ 管道重叠 (min spacing=%.4f < D=%.4f)，跳过\n', ...
                min(spacing), D);
            results.case_name(ic) = string(cname);
            results.n(ic) = n;
            results.D(ic) = D;
            continue;
        end
    end

    t_geo_fem = tic;   % ★计时
    %% ----- 几何 + 网格（与主脚本同一构造，面编号一致） -----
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

    %% ----- 配点分类（★ x-z 平面径向判据，与主脚本 Step 3 一致） -----
    is_pipe = false(1,N);
    for kk = 1:n
        dx = X - pipe_xc(kk);  dz = Z - H/2;      % ★ 管轴沿 y：判据与 y 无关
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

    idx_int_L      = find(is_int_lower);
    idx_int_U      = find(is_int_upper);
    idx_pipe_L     = find(is_pipe);
    idx_ext_L      = find(is_ext & (Z < H));
    idx_ext_U      = find(is_ext & (Z >= H));
    idx_intf_all   = find(is_interface);

    fprintf('  配点: 下板内=%d, 管壁=%d, 下板边界=%d, 界面=%d\n', ...
        numel(idx_int_L), numel(idx_pipe_L), numel(idx_ext_L), numel(idx_intf_all));

    %% ----- FEM 参考解（★ Hausen h(y)/T_b(y) 管壁边界） -----
    m2 = femodel(AnalysisType="thermalSteady", Geometry=g);
    m2.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
    m2.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
    m2.CellLoad(2) = cellLoad(Heat=Q_heat);
    m2.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
        faceLoad(ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
    % ★ R2025a：faceLoad 的 AmbientTemperature 只接受标量；用恒等拆分
    %   h(y)·(T − T_b(y)) = h(y)·T − h(y)·T_b(y)
    hFace  = @(location,~) h_local(location.y + L/2, P_hw);
    TbFace = @(location,~) tb_local(location.y + L/2, P_hw);
    m2.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
        AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));
    m2 = generateMesh(m2, Hface={1:n, D/5}, GeometricOrder="linear");
    T_fem = reshape(solve(m2).Temperature, 1, []);
    fprintf('  FEM(Hausen): 均值=%.2f K, 极差=%.2f K\n', ...
        mean(T_fem), max(T_fem)-min(T_fem));

    % 全场三维插值器（本案例 Hausen FEM → 弱锚点取值，与训练同协议）
    F3 = scatteredInterpolant(X', Y', Z', T_fem', 'linear', 'nearest');
    n_nodes(ic) = N;
    n_elems(ic) = size(m2.Mesh.Elements, 2);   % ★ 记录自由度规模（供成本分析）
    t_FEM(ic) = toc(t_geo_fem);   % ★计时：几何+网格+FEM求解+插值器
    fprintf('  [计时] FEM 前处理+求解: %.2f s\n', t_FEM(ic));

    %% ----- 1D 上板解析（h̄_m 版，仅诊断对照用） -----
    A_pipe_total = n * pi * D * L;
    alpha = A_pipe_total / (W*L);
    R_cond = (H/2) / k_plate;
    R_conv = 1 / (h_bar_m * alpha);              % ★ 沿程平均 h̄_m
    R_series = R_cond + R_conv;
    R_bottom_air = 1 / h_ext;
    R_parallel = 1 / (1/R_series + 1/R_bottom_air);
    h_eff_upper = 1 / R_parallel;    % 2026-11-09：去除 round(.../5)*5 取整（纯诊断量，避免人为台阶；旧值 65/70 → 连续值）

    num = Q_heat*H + h_eff_upper*T_cool + h_ext*Q_heat*H^2/(2*k_block) + ...
          h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
    den = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
    b_coef = num / den;
    a_coef = h_eff_upper * (b_coef - T_cool) / k_block;   %#ok<NASGU>

    %% ----- T_intf_est：弱锚点协议（与训练一致） -----
    rng(42);                                    % 重放，保证各案例点集一致
    n_weak = 500;
    z_min_weak = H + 0.2*H;  z_max_weak = 2*H;
    X_weak_U = W * rand(1, n_weak);
    Y_weak_U = -L/2 + L * rand(1, n_weak);      % ★ 修正旧版 y∈[0,L] 遗留
    Z_weak_U = z_min_weak + (z_max_weak - z_min_weak) * rand(1, n_weak);
    T_weak_U = F3(X_weak_U, Y_weak_U, Z_weak_U);

    %% ----- M1 消融覆盖块 B（界面温度源）—— 无 M1_CONFIG.mat 时完全不动 -----
    %  与训练同口径：analytic_1D 配置下替换 T_weak_U 本体，下一行 mean 自动取 1D 值。
    %  ★ 本脚本第 241 行 h_eff_upper 未取整（连续值，注释注明纯诊断）；训练主脚本
    %    第 282 行用 round(.../5)*5，故此处按训练口径重算 a/b 系数再生成 1D 抛物线。
    if exist('M1_CONFIG.mat', 'file')
        CFG = load('M1_CONFIG.mat'); CFG = CFG.CFG;
        if strcmp(CFG.intf_source, 'analytic_1D')
            h_eff_tr  = round(1 / R_parallel / 5) * 5;
            b_coef_tr = (Q_heat*H + h_eff_tr*T_cool + h_ext*Q_heat*H^2/(2*k_block) + ...
                         h_ext*h_eff_tr*T_cool*H/k_block + h_ext*T_air) / ...
                        (h_eff_tr + h_ext*h_eff_tr*H/k_block + h_ext);
            a_coef_tr = h_eff_tr * (b_coef_tr - T_cool) / k_block;
            s_weak    = Z_weak_U - H;
            T_weak_1D = -Q_heat*s_weak.^2/(2*k_block) + a_coef_tr*s_weak + b_coef_tr;
            fprintf('  M1: 界面源=1D 解析，mean(T_weak_U) %.2f → %.2f K\n', ...
                mean(T_weak_U), mean(T_weak_1D));
            T_weak_U = T_weak_1D;
        end
    end
    T_interface_est_eval = mean(T_weak_U);

    % 诊断对照：1D 解析值 与 界面面均值
    T_intf_1D   = b_coef;
    T_intf_face = mean(T_fem(is_interface));
    fprintf('  [T_intf] 1D解析=%.2f K, 弱锚点FEM均值=%.2f K（采用）, 界面面均值=%.2f K, 1D偏差=%.2f K\n', ...
        T_intf_1D, T_interface_est_eval, T_intf_face, T_intf_1D - T_intf_face);

    %% ----- θ_L（仅供论文表 7 报告；★ 不进预测公式） -----
    theta_L_raw = calc_theta_L(n, D, W, H, k_plate, h_bar_m, h_ext, T_cool, T_air);
    theta_L_new = theta_L_raw + 0.055;          % δ 经验修正（与主脚本一致）

    fprintf('  [θ_L] raw=%.4f, +δ=%.4f（仅报告用）\n', theta_L_raw, theta_L_new);
    fprintf('  z_min_L=%.4f, z_max_L=%.4f\n', z_min_L_eval, z_max_L_eval);

    t_inf = tic;   % ★计时
    %% ----- PINN 前向预测 -----
    T_pinn = zeros(1, N);

    is_lower_side = Z < H;
    idx_lower = find(is_lower_side);
    feat_lower = build_features_lower(X(idx_lower), Y(idx_lower), Z(idx_lower), ...
        pipe_xc, W, L, H, D, n);
    assert(size(feat_lower, 1) == FEAT_DIM_EXPECT, ...
        '特征维度=%d ≠ %d：请确认 build_features_lower 的 ADD_THROAT_TIER2=false 且快照为 18 维基线', ...
        size(feat_lower, 1), FEAT_DIM_EXPECT);
    T_lower = predict_T_L(net_L, dlarray(feat_lower, 'CB'), ...
        T_cool, T_interface_est_eval, T_half, z_min_L_eval, z_max_L_eval);
    T_pinn(idx_lower) = extractdata(T_lower);

    is_upper_side = Z >= H;
    idx_upper = find(is_upper_side);
    feat_upper = build_features_upper(X(idx_upper), Y(idx_upper), Z(idx_upper), W, L, H);
    T_upper = predict_T_U(net_U, dlarray(feat_upper, 'CB'), ...
        T_interface_est_eval, T_half);   % ★ 与训练/评估一致：上下板同一 T_intf_est
    T_pinn(idx_upper) = extractdata(T_upper);

    fprintf('  PINN: 下板 min=%.2f, max=%.2f, mean=%.2f K\n', ...
        min(T_pinn(idx_lower)), max(T_pinn(idx_lower)), mean(T_pinn(idx_lower)));
    t_infer(ic) = toc(t_inf);   % ★计时：特征构建+双网络前向
    fprintf('  [计时] PINN 特征+前向: %.3f s\n', t_infer(ic));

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

    elapsed = toc(t_start);
    fprintf('  耗时: %.1f 秒\n', elapsed);

    %% ----- 误差最大值定位（精细化区域判断） -----
    [max_err_val, idx_max] = max(err);
    X_max = X(idx_max); Y_max = Y(idx_max); Z_max = Z(idx_max);

    region_name = 'Unknown';
    if ismember(idx_max, idx_int_L),         region_name = 'Lower interior';
    elseif ismember(idx_max, idx_pipe_L),    region_name = 'Pipe wall';
    elseif ismember(idx_max, idx_ext_L),     region_name = 'Lower outer boundary';
    elseif ismember(idx_max, idx_intf_all),  region_name = 'Interface';
    elseif ismember(idx_max, idx_ext_U),     region_name = 'Upper outer boundary';
    elseif ismember(idx_max, idx_int_U),     region_name = 'Upper interior';
    end

    pipe_dist = min(abs(X_max - pipe_xc));
    D_norm = pipe_dist / D;

    is_near_x_edge = (X_max < 0.01) || (X_max > W - 0.01);
    is_near_y_edge = (Y_max < -L/2 + 0.01) || (Y_max > L/2 - 0.01);
    is_near_z_bottom = (Z_max < 0.01);
    is_near_z_top = (Z_max > 2*H - 0.01);
    is_near_edge = is_near_x_edge || is_near_y_edge || is_near_z_bottom || is_near_z_top;

    is_near_interface = abs(Z_max - H) < 0.002;
    is_near_pipe = D_norm < 1.0;

    difficulty_tags = {};
    if is_near_pipe
        difficulty_tags{end+1} = 'Near pipe';
    end
    if is_near_edge
        if is_near_x_edge
            difficulty_tags{end+1} = sprintf('Near x-boundary (X=%.4f)', X_max);
        end
        if is_near_y_edge
            difficulty_tags{end+1} = sprintf('Near y-boundary (Y=%.4f)', Y_max);
        end
        if is_near_z_bottom
            difficulty_tags{end+1} = 'Near bottom (Z=0)';
        end
        if is_near_z_top
            difficulty_tags{end+1} = 'Near top (Z=2H)';
        end
    end
    if is_near_interface
        difficulty_tags{end+1} = 'Near interface (Z=H)';
    end

    [~, k_pipe_near] = min(abs(X_max - pipe_xc));
    X_pipe_near = pipe_xc(k_pipe_near);
    offset_from_pipe_x = X_max - X_pipe_near;

    fprintf('\n  ★ 误差最大值定位:\n');
    fprintf('     值        = %.4f K\n', max_err_val);
    fprintf('     坐标      = (X=%.4f, Y=%.4f, Z=%.4f) m\n', X_max, Y_max, Z_max);
    fprintf('     区域      = %s\n', region_name);
    fprintf('     最近管道  = #%d (X=%.4f m)\n', k_pipe_near, X_pipe_near);
    fprintf('     距管心    = %.4f m (= %.2f × D)\n', pipe_dist, D_norm);
    fprintf('     X 方向偏移 = %.4f m (relative to pipe #%d)\n', offset_from_pipe_x, k_pipe_near);
    fprintf('     靠近边界  = %s\n', string(is_near_edge));
    fprintf('     靠近界面  = %s\n', string(is_near_interface));
    fprintf('     靠近管壁  = %s\n', string(is_near_pipe));
    fprintf('     ★ 困难叠加 = %s\n', strjoin(difficulty_tags, ' + '));

    %% ----- 存储结果 -----
    results.case_name(ic)    = string(cname);
    results.n(ic)            = n;
    results.D(ic)            = D;
    results.Re(ic)           = Re;
    results.Nu_m(ic)         = Nu_m_L;
    results.h_bar_m(ic)      = h_bar_m;
    results.theta_L_raw(ic)  = theta_L_raw;
    results.theta_L_new(ic)  = theta_L_new;
    results.T_intf_1D(ic)    = T_intf_1D;
    results.T_intf_est(ic)   = T_interface_est_eval;
    results.T_intf_face(ic)  = T_intf_face;
    results.FEM_mean(ic)     = mean(T_fem);
    results.FEM_range(ic)    = max(T_fem) - min(T_fem);
    results.err_overall(ic)  = mean(err);
    results.err_median(ic)   = median(err);
    results.err_max(ic)      = max(err);
    results.err_int_L(ic)    = mean(err(idx_int_L));
    results.err_pipe(ic)     = mean(err(idx_pipe_L));
    results.err_ext_L(ic)    = mean(err(idx_ext_L));
    results.err_intf(ic)     = mean(err(idx_intf_all));
    results.err_ext_U(ic)    = mean(err(idx_ext_U));
    results.err_int_U(ic)    = mean(err(idx_int_U));
    results.elapsed_sec(ic)  = elapsed;

    %% ----- 可视化 -----
    SCALE_font = 9;

    %% ============ 统一的布局参数 ============
    FIG_W = 1800;  FIG_H = 500;

    POS_A  = [0.030, 0.14, 0.200, 0.72];
    POS_B  = [0.320, 0.14, 0.200, 0.72];
    POS_C  = [0.610, 0.14, 0.200, 0.72];

    CB_A   = [0.255, 0.14, 0.012, 0.72];
    CB_B   = [0.545, 0.14, 0.012, 0.72];
    CB_C   = [0.835, 0.14, 0.012, 0.72];

    VIEW_AZ = 37.5;
    VIEW_EL = 30;

    % --- 图 1：散点三联图 ---
    fig1 = figure('Position', [50, 50, FIG_W, FIG_H], 'Color', 'w');

    % --- 子图 (a)：FEM 参考解 ---
    ax1 = axes('Parent', fig1, 'Position', POS_A);
    scatter3(X, Y, Z, 8, T_fem, 'filled');
    view(ax1, VIEW_AZ, VIEW_EL); axis(ax1, 'equal');
    xlabel('X(m)', 'FontSize', SCALE_font);
    ylabel('Y(m)', 'FontSize', SCALE_font);
    zlabel('Z(m)', 'FontSize', SCALE_font);
    ax1.FontSize = 7;
    title('(a) FEM reference', 'FontSize', SCALE_font+1, 'FontWeight', 'bold');
    bar_max = ceil(max(T_fem) / 5) * 5;
    clim(ax1, [ceil(min(T_fem)), bar_max]);
    colormap(ax1, 'jet');
    CB_TICKS_LOCAL = linspace(ceil(min(T_fem)), bar_max, 5);
    cb1 = colorbar(ax1, 'Position', CB_A, 'Ticks', CB_TICKS_LOCAL);
    cb1.Label.String = '(K)';
    cb1.Label.FontSize = SCALE_font;
    cb1.FontSize = SCALE_font;

    % --- 子图 (b)：PINN 预测 ---
    ax2 = axes('Parent', fig1, 'Position', POS_B);
    scatter3(X, Y, Z, 8, T_pinn, 'filled');
    view(ax2, VIEW_AZ, VIEW_EL); axis(ax2, 'equal');
    xlabel('X(m)', 'FontSize', SCALE_font);
    ylabel('Y(m)', 'FontSize', SCALE_font);
    zlabel('Z(m)', 'FontSize', SCALE_font);
    ax2.FontSize = 7;
    title('(b) PINN prediction', 'FontSize', SCALE_font+1, 'FontWeight', 'bold');
    bar_max = ceil(max(T_pinn) / 5) * 5;
    clim(ax2, [ceil(min(T_pinn)), bar_max]);
    colormap(ax2, 'jet');
    CB_TICKS_LOCAL = linspace(ceil(min(T_pinn)), bar_max, 5);
    cb2 = colorbar(ax2, 'Position', CB_B, 'Ticks', CB_TICKS_LOCAL);
    cb2.Label.String = '(K)';
    cb2.Label.FontSize = SCALE_font;
    cb2.FontSize = SCALE_font;

    % --- 子图 (c)：绝对误差 ---
    ax3 = axes('Parent', fig1, 'Position', POS_C);
    scatter3(X, Y, Z, 8, err, 'filled');
    view(ax3, VIEW_AZ, VIEW_EL); axis(ax3, 'equal');
    xlabel('X(m)', 'FontSize', SCALE_font);
    ylabel('Y(m)', 'FontSize', SCALE_font);
    zlabel('Z(m)', 'FontSize', SCALE_font);
    ax3.FontSize = 7;
    title(sprintf('(c) Absolute error\n(mean=%.2f, median=%.2f, max=%.2f)', ...
        mean(err), median(err), max(err)), ...
        'FontSize', SCALE_font+1, 'FontWeight', 'bold');
    err_max = ceil(max(err) / 5) * 5;
    clim(ax3, [0, err_max]);
    colormap(ax3, 'jet');
    CB_TICKS_ERR_LOCAL = linspace(0, err_max, 5);
    cb3 = colorbar(ax3, 'Position', CB_C, 'Ticks', CB_TICKS_ERR_LOCAL);
    cb3.Label.String = '(K)';
    cb3.Label.FontSize = SCALE_font;
    cb3.FontSize = SCALE_font;

    exportgraphics(fig1, sprintf('GenZeroShot_%s.png', cname), 'Resolution', 300);
    close(fig1);
    fprintf('  已保存 GenZeroShot_%s.png\n', cname);

    % --- 图 100：3D 云图（pdeplot3D） ---
    fig100 = figure('Position', [50, 50, FIG_W, FIG_H], 'Color', 'w');

    % --- 子图 (a)：FEM 云图 ---
    ax1b = axes('Parent', fig100, 'Position', POS_A);
    pdeplot3D(mesh, 'ColorMapData', T_fem, 'FaceAlpha', 1.0, 'Mesh', 'off');
    view(ax1b, VIEW_AZ, VIEW_EL);
    axis(ax1b, 'equal');
    ax1b.XAxis.Visible = 'on';
    ax1b.YAxis.Visible = 'on';
    ax1b.ZAxis.Visible = 'on';
    ax1b.FontSize = 7;
    xlabel('X(m)', 'FontSize', SCALE_font);
    ylabel('Y(m)', 'FontSize', SCALE_font);
    zlabel('Z(m)', 'FontSize', SCALE_font);
    remove_triad(ax1b);
    title('(a) FEM reference', 'FontSize', SCALE_font+1, ...
        'FontWeight', 'bold', 'FontName', 'Arial');
    bar_max = ceil(max(T_fem) / 5) * 5;
    clim(ax1b, [ceil(min(T_fem)), bar_max]);
    colormap(ax1b, 'jet');
    CB_TICKS_LOCAL = linspace(ceil(min(T_fem)), bar_max, 5);
    cb1b = colorbar(ax1b, 'Position', CB_A, 'Ticks', CB_TICKS_LOCAL);
    cb1b.Label.String = '(K)';
    cb1b.Label.FontSize = SCALE_font;
    cb1b.FontSize = SCALE_font;

    % --- 子图 (b)：PINN 云图 ---
    ax2b = axes('Parent', fig100, 'Position', POS_B);
    pdeplot3D(mesh, 'ColorMapData', T_pinn, 'FaceAlpha', 1.0, 'Mesh', 'off');
    view(ax2b, VIEW_AZ, VIEW_EL);
    axis(ax2b, 'equal');
    ax2b.XAxis.Visible = 'on';
    ax2b.YAxis.Visible = 'on';
    ax2b.ZAxis.Visible = 'on';
    ax2b.FontSize = 7;
    xlabel('X(m)', 'FontSize', SCALE_font);
    ylabel('Y(m)', 'FontSize', SCALE_font);
    zlabel('Z(m)', 'FontSize', SCALE_font);
    remove_triad(ax2b);
    title('(b) PINN prediction', 'FontSize', SCALE_font+1, ...
        'FontWeight', 'bold', 'FontName', 'Arial');
    bar_max = ceil(max(T_pinn) / 5) * 5;
    clim(ax2b, [ceil(min(T_pinn)), bar_max]);
    colormap(ax2b, 'jet');
    CB_TICKS_LOCAL = linspace(ceil(min(T_pinn)), bar_max, 5);
    cb2b = colorbar(ax2b, 'Position', CB_B, 'Ticks', CB_TICKS_LOCAL);
    cb2b.Label.String = '(K)';
    cb2b.Label.FontSize = SCALE_font;
    cb2b.FontSize = SCALE_font;

    % --- 子图 (c)：误差云图 ---
    ax3b = axes('Parent', fig100, 'Position', POS_C);
    pdeplot3D(mesh, 'ColorMapData', err, 'FaceAlpha', 1.0, 'Mesh', 'off');
    view(ax3b, VIEW_AZ, VIEW_EL);
    axis(ax3b, 'equal');
    ax3b.XAxis.Visible = 'on';
    ax3b.YAxis.Visible = 'on';
    ax3b.ZAxis.Visible = 'on';
    ax3b.FontSize = 7;
    xlabel('X(m)', 'FontSize', SCALE_font);
    ylabel('Y(m)', 'FontSize', SCALE_font);
    zlabel('Z(m)', 'FontSize', SCALE_font);
    remove_triad(ax3b);
    title(sprintf('(c) Absolute error\n(mean=%.2f, median=%.2f, max=%.2f)', ...
        mean(err), median(err), max(err)), ...
        'FontSize', SCALE_font+1, 'FontWeight', 'bold', 'FontName', 'Arial');
    err_max = ceil(max(err) / 5) * 5;
    clim(ax3b, [0, err_max]);
    colormap(ax3b, 'jet');
    CB_TICKS_ERR_LOCAL = linspace(0, err_max, 5);
    cb3b = colorbar(ax3b, 'Position', CB_C, 'Ticks', CB_TICKS_ERR_LOCAL);
    cb3b.Label.String = '(K)';
    cb3b.Label.FontSize = SCALE_font;
    cb3b.FontSize = SCALE_font;

    exportgraphics(fig100, sprintf('Contour_GenZeroShot_%s.png', cname), 'Resolution', 300);
    close(fig100);
    fprintf('  已保存 Contour_GenZeroShot_%s.png\n', cname);

    % 保存案例数据
    save(sprintf('GenZeroShot_%s.mat', cname), ...
        'T_fem', 'T_pinn', 'err', 'X', 'Y', 'Z', ...
        'idx_int_L', 'idx_pipe_L', 'idx_ext_L', 'idx_intf_all', ...
        'idx_ext_U', 'idx_int_U', 'n', 'D', 'pipe_xc', 'h_bar_m', 'Nu_m_L', ...
        'theta_L_raw', 'theta_L_new', 'T_intf_1D', 'T_interface_est_eval', 'T_intf_face');
end

%% ===== 汇总表 1：Hausen 参数与 θ_L =====
fprintf('\n\n========================================\n');
fprintf('=== Zero-Shot 泛化测试汇总（Hausen D方案）===\n');
fprintf('========================================\n\n');

fprintf('%-16s %3s %8s %7s %7s %9s %9s %9s\n', ...
    '案例', 'n', 'D(m)', 'Nu_m', 'h̄_m', 'θ_L_raw', 'θ_L_new', 'T_intf');
fprintf('%s\n', repmat('-', 1, 86));
for ic = 1:n_cases
    if results.n(ic) == 0, continue; end
    fprintf('%-16s %3d %8.4f %7.2f %7.1f %9.4f %9.4f %9.2f\n', ...
        results.case_name(ic), results.n(ic), results.D(ic), ...
        results.Nu_m(ic), results.h_bar_m(ic), results.theta_L_raw(ic), ...
        results.theta_L_new(ic), results.T_intf_est(ic));
end

%% ===== 汇总表 2：误差分布 =====
fprintf('\n--- 误差分布 (K) ---\n');
fprintf('%-16s %10s %10s %10s %10s %10s %10s\n', ...
    '案例', '整体mean', 'median', 'max', '下板内', '管壁', '界面');
fprintf('%s\n', repmat('-', 1, 100));
for ic = 1:n_cases
    if results.n(ic) == 0, continue; end
    fprintf('%-16s %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f\n', ...
        results.case_name(ic), ...
        results.err_overall(ic), results.err_median(ic), results.err_max(ic), ...
        results.err_int_L(ic), results.err_pipe(ic), results.err_intf(ic));
end

fprintf('\n--- 其他区域 (K) ---\n');
fprintf('%-16s %10s %10s %10s\n', '案例', '外边界', '上板内', '上板边界');
for ic = 1:n_cases
    if results.n(ic) == 0, continue; end
    fprintf('%-16s %10.4f %10.4f %10.4f\n', ...
        results.case_name(ic), results.err_ext_L(ic), ...
        results.err_int_U(ic), results.err_ext_U(ic));
end

%% ===== 汇总表 3：T_intf 三口径对照（1D 高估的诚实证据） =====
fprintf('\n--- T_intf 口径对照 (K)：1D 解析 vs 弱锚点 FEM 均值 vs 界面面均值 ---\n');
fprintf('%-16s %10s %10s %10s %10s\n', '案例', '1D解析', '弱锚点', '界面面', '1D偏差');
for ic = 1:n_cases
    if results.n(ic) == 0, continue; end
    fprintf('%-16s %10.2f %10.2f %10.2f %+10.2f\n', ...
        results.case_name(ic), results.T_intf_1D(ic), ...
        results.T_intf_est(ic), results.T_intf_face(ic), ...
        results.T_intf_1D(ic) - results.T_intf_face(ic));
end

%% ===== 保存汇总 =====
save('GenZeroShot_Summary.mat', 'results', 'case_n', 'case_D', 'case_name');
fprintf('\n已保存 GenZeroShot_Summary.mat\n');

%% ===== 泛化性判断 =====
fprintf('\n=== 泛化性判断 ===\n');
valid = results.n > 0;
mean_overall = mean(results.err_overall(valid));
fprintf('  %d 案例平均整体误差: %.2f K\n', sum(valid), mean_overall);
if mean_overall < 6
    fprintf('  ✅✅ 强泛化（< 6 K）\n');
elseif mean_overall < 8
    fprintf('  ✅ 良好泛化（6~8 K）\n');
elseif mean_overall < 12
    fprintf('  ⚠️ 中等泛化（8~12 K）\n');
else
    fprintf('  ❌ 弱泛化（> 12 K）\n');
end

%% ===== θ_L 与误差的相关性 =====
fprintf('\n=== θ_L 与整体误差的相关性 ===\n');
try
    rho = corr(results.theta_L_new(valid), results.err_overall(valid));
    fprintf('  θ_L vs 整体误差 相关系数: %.4f\n', rho);
catch
    fprintf('  （无 Statistics Toolbox，跳过）\n');
end

%% ===== 训练几何（n=5, D=0.017）FEM 计时（平衡点选项一的一次性成本）=====
fprintf('\n=== 训练几何 FEM 计时（n=5, D=0.017，与训练同一构造协议）===\n');
n_tr = 5;  D_tr = 0.017;
edgeGap_tr = 1.1*D_tr/2;
P_hw_tr = struct('mDot', m_dot, 'D', D_tr, 'kW', k_water, 'mu', mu, ...
                 'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n_tr, ...
                 'QWater', 415.9);
t_tr = tic;
g_tr = multicuboid(W, L, [H H], ZOffset=[0 H]);
g_tr = fegeometry(translate(g_tr, [W/2, 0, 0]));
gCyl_tr = fegeometry(multicylinder(D_tr/2, L));
gCyl_tr = rotate(gCyl_tr, 90, [0 0 0], [1 0 0]);
gPipes_tr = fegeometry;
for kk = linspace(edgeGap_tr, W-edgeGap_tr, n_tr)
    gPipes_tr = union(gPipes_tr, translate(gCyl_tr, [kk, L/2, H/2]));
end
g_tr = subtract(g_tr, gPipes_tr);
m_tr = femodel(AnalysisType="thermalSteady", Geometry=g_tr);
m_tr.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
m_tr.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
m_tr.CellLoad(2) = cellLoad(Heat=Q_heat);
m_tr.FaceLoad([n_tr+1, (n_tr+3):g_tr.NumFaces]) = ...
    faceLoad(ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
hFace_tr  = @(location,~) h_local(location.y + L/2, P_hw_tr);
TbFace_tr = @(location,~) tb_local(location.y + L/2, P_hw_tr);
m_tr.FaceLoad(1:n_tr) = faceLoad(ConvectionCoefficient=hFace_tr, ...
    AmbientTemperature=0, Heat=@(location,~) hFace_tr(location).*TbFace_tr(location));
m_tr = generateMesh(m_tr, Hface={1:n_tr, D_tr/5}, GeometricOrder="linear");
T_fem_tr = reshape(solve(m_tr).Temperature, 1, []);   %#ok<NASGU>
t_FEM_tr = toc(t_tr);
n_nodes_tr = size(m_tr.Mesh.Nodes, 2);
fprintf('  训练几何: %d 节点, FEM 前处理+求解 = %.2f s\n', n_nodes_tr, t_FEM_tr);

%% ===== PINN 前向微基准（100 次重复，供论文成本表 t_infer 列）=====
% 用最后一案（case6）的 feat_lower/feat_upper：剔除特征构建与首次调用 JIT 开销，
% 只测纯前向；wait(gpuDevice) 保证 GPU 异步执行计入计时。
fprintf('\n=== PINN 前向微基准 ===\n');
try
    gd0 = gpuDevice;  has_gpu = true;
catch
    has_gpu = false;
end
dl_fL = dlarray(feat_lower, 'CB');
dl_fU = dlarray(feat_upper, 'CB');
for r = 1:3   % 预热
    predict_T_L(net_L, dl_fL, T_cool, T_interface_est_eval, T_half, z_min_L_eval, z_max_L_eval);
    predict_T_U(net_U, dl_fU, T_interface_est_eval, T_half);
end
if has_gpu, wait(gd0); end
n_rep = 100;
tmb = tic;
for r = 1:n_rep
    predict_T_L(net_L, dl_fL, T_cool, T_interface_est_eval, T_half, z_min_L_eval, z_max_L_eval);
    predict_T_U(net_U, dl_fU, T_interface_est_eval, T_half);
end
if has_gpu, wait(gd0); end
t_infer_fine = toc(tmb)/n_rep;
fprintf('  微基准（case6 规模，不含特征构建）: %d 次重复平均 %.4f s/次\n', n_rep, t_infer_fine);

%% ===== 计时汇总与平衡点 =====
fprintf('\n========================================\n');
fprintf('=== 计时汇总（供论文 §3.6 成本对比表）===\n');
fprintf('========================================\n');
fprintf('%-16s %8s %9s %10s %12s\n', '案例', 'n', '节点数', 't_FEM(s)', 't_infer(s)');
for ic2 = 1:n_cases
    fprintf('%-16s %8d %9d %10.2f %12.3f\n', case_name{ic2}, case_n(ic2), n_nodes(ic2), t_FEM(ic2), t_infer(ic2));
end
fprintf('\n--- 规模敏感性（供论文 §3.6：t_FEM 随自由度增长，t_infer 近似常数）---\n');
fprintf('  节点数范围: %d – %d（%.2f×）\n', min(n_nodes), max(n_nodes), max(n_nodes)/min(n_nodes));
fprintf('  t_FEM 范围: %.1f – %.1f s（%.2f×）\n', min(t_FEM), max(t_FEM), max(t_FEM)/min(t_FEM));
fprintf('  t_infer 范围: %.3f – %.3f s（%.2f×）\n', min(t_infer), max(t_infer), max(t_infer)/min(t_infer));
try
    fprintf('  corr(节点数, t_FEM) = %.3f\n', corr(n_nodes(:), t_FEM(:)));
catch
end
t_FEM_mean   = mean(t_FEM);
t_infer_mean = mean(t_infer);
fprintf('均值: t_FEM = %.2f s（范围 %.1f–%.1f），t_infer(含特征) = %.3f s，纯前向微基准 = %.4f s\n', ...
    t_FEM_mean, min(t_FEM), max(t_FEM), t_infer_mean, t_infer_fine);

t_train = 3028.4;        % 终态训练日志（输出记录(5).txt，3000 epoch 纯训练耗时）
% t_FEM_tr 为上方实测的训练几何 FEM 前处理+求解耗时
N_star_no_anchor = t_train / (t_FEM_mean - t_infer_fine);
N_star_anchor    = (t_train + t_FEM_tr) / (t_FEM_mean - t_infer_fine);
fprintf('平衡点（选项二，不计锚点成本）: N* = t_train/(t_FEM − t_infer) = %.0f 次查询\n', N_star_no_anchor);
fprintf('平衡点（选项一，含训练几何 FEM 锚点 %.2f s）: N* = (t_train + t_FEM,tr)/(t_FEM − t_infer) = %.0f 次查询\n', ...
    t_FEM_tr, N_star_anchor);

fprintf('\n完成！\n');
end

%% ================================================================
%% 辅助函数：删除 pdeplot3D 的红色三轴标架
%% ================================================================
function remove_triad(ax)
    h_triad = findall(ax, 'Tag', 'triad');
    if ~isempty(h_triad)
        delete(h_triad);
    end
end
