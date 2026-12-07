% run_M3_Qheat.m — M3 答复（iii）：非几何参数 Q_heat ±20% 的 FEM 参考 + PINN 评估
%
% 目的：审稿人 M3 建议"变化一个非几何参数（如 Q_heat ±20%）"。本脚本在
%   训练几何（n=5, D=0.017）上将体积热源 Q_heat 改为 0.8× 与 1.2×
%   （3.125e5 → 2.500e5 / 3.750e5 W/m³，总功率 500 → 400 / 600 W），
%   各解一次 FEM 参考并用 18 维基线快照做预测。
%
% 物理一致性（关键）：稳态线性问题中全场温升严格正比于 Q，因此
%   水侧吸热 QWater 按同一比例缩放（415.9 → 332.72 / 499.08 W，
%   与基线 83.2% 分流一致）；Hausen 的 h(y) 不变（流量/几何未变），
%   T_b(y) 由 tb_local 随 QWater 自动缩放。脚本打印入口/出口 T_b 供核对。
%
% 预测口径：Q 不进网络特征（build_features_* 无 Q），只经界面温度基线
%   T_intf_est 进入 predict_T_L/T_U。本脚本对每个 Q' 按生产同一协议
%   （rng(42) 重放 500 个弱锚点、在该 Q' 的 FEM 场上 F3 插值取均值）
%   重取 T_intf_est，再前向。网络本体与归一化常数（T_half 等）不动——
%   正如答复信所述，此测试检验"学习到的残差在载荷变化下是否仍然有效"。
%
% ★ 依赖：与 run_zeroshot_timing.m 同文件夹（hausenBC/h_local/tb_local/
%   calc_theta_L/build_features_lower/build_features_upper/predict_T_L/
%   predict_T_U），Snapshot_Epoch3000.mat 必须为 18 维基线快照。
%
% 输出：M3_ROW 标记行（贴回填表）+ M3_Qheat_080.mat / M3_Qheat_120.mat。
%
% 用法: run_M3_Qheat

clear; clc; close all;
rng(42);

%% ===== 固定参数（与主脚本一致）=====
W = 0.2;  L = 0.4;  H = 0.02;
k_plate = 0.5;   k_block = 80;
Q_base  = 500/(W*L*H);          % 3.125e5 W/m³（总功率 500 W）
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;
k_water = 0.598;
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;
T_half   = (T_air + 80 - T_cool)/2;   % 训练归一化常数，不随 Q 改变
tol = 1e-3;
z_min_L_eval = 0.0050;
z_max_L_eval = 0.9950;
FEAT_DIM_EXPECT = 18;

%% ===== 训练几何 + Q 扫描 =====
n = 5;  D = 0.017;
QW_base = 415.9;                % 基线水侧吸热（500 W × 83.2%）
Qscale_list = [0.8, 1.2];
case_name   = {'Qheat_080', 'Qheat_120'};
n_cases     = numel(Qscale_list);

%% ===== 加载网络 =====
snapfile = 'Snapshot_Epoch3000.mat';
assert(exist(snapfile, 'file') == 2, '找不到 %s', snapfile);
S = load(snapfile);
net_L = S.snapshot.net_L;
net_U = S.snapshot.net_U;
fprintf('已加载网络: %s（源 epoch %d）\n', snapfile, S.snapshot.epoch);
fprintf('★ 请确认该快照为 18 维基线（mean 4.18/median 2.91/max 24.50 K）\n\n');

fprintf('========================================\n');
fprintf('=== M3 Q_heat ±20%% 测试（n=5, D=0.017） ===\n');
fprintf('========================================\n');

for ic = 1:n_cases
    t_start = tic;
    qs = Qscale_list(ic);
    cname = case_name{ic};
    Q_heat  = Q_base * qs;
    QWater  = QW_base * qs;     % 线性问题：水侧吸热同比例缩放

    fprintf('\n【案例 %d/%d】%s：Q_heat=%.4e W/m³（%.0f%%），总功率 %.0f W\n', ...
        ic, n_cases, cname, Q_heat, qs*100, Q_heat*W*L*H);
    fprintf('----------------------------------------\n');

    %% ----- Hausen 物理参数（h 不变，T_b 随 QWater 缩放） -----
    edgeGap = 1.1*D/2;
    P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
                  'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
                  'QWater', QWater);
    [~, ~, h_bar_m, Nu_m_L] = hausenBC(L, P_hw);
    [~, Tb_in]  = hausenBC(0.02, P_hw);
    [~, Tb_out] = hausenBC(L-0.02, P_hw);
    fprintf('  Nu_m(L)=%.2f, h̄_m(L)=%.1f W/(m²·K)（与基线相同）\n', Nu_m_L, h_bar_m);
    fprintf('  T_b: 入口侧 %.3f → 出口侧 %.3f K（QWater=%.2f W）\n', Tb_in, Tb_out, QWater);

    %% ----- 管道位置 -----
    pipe_xc = linspace(edgeGap, W-edgeGap, n);

    %% ----- 几何 + 网格（与主脚本同一构造） -----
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

    %% ----- 配点分类 -----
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

    %% ----- FEM 参考解（Q' + 缩放后的 Hausen T_b） -----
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

    %% ----- T_intf_est：弱锚点协议（在该 Q' 的 FEM 场上，与训练一致） -----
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

    %% ----- PINN 前向预测（网络不动，Q 仅经 T_intf_est 进入） -----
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

    %% ----- M3_ROW 标记行 -----
    fprintf(['\nM3_ROW|%s|n=%d|D=%.4f|Q=%.6e|QWater=%.2f|nodes=%d|' ...
        'err_overall=%.4f|median=%.4f|max=%.4f|int_L=%.4f|pipe=%.4f|' ...
        'ext_L=%.4f|intf=%.4f|ext_U=%.4f|int_U=%.4f|' ...
        'T_intf_est=%.4f|T_intf_face=%.4f|Tmax_FEM=%.4f|Tmax_PINN=%.4f\n'], ...
        cname, n, D, Q_heat, QWater, N, ...
        mean(err), median(err), max(err), mean(err(idx_int_L)), ...
        mean(err(idx_pipe_L)), mean(err(idx_ext_L)), mean(err(idx_intf_all)), ...
        mean(err(idx_ext_U)), mean(err(idx_int_U)), ...
        T_interface_est_eval, T_intf_face, max(T_fem), max(T_pinn));

    %% ----- 保存 -----
    save(sprintf('M3_%s.mat', cname), ...
        'T_fem', 'T_pinn', 'err', 'X', 'Y', 'Z', ...
        'idx_int_L', 'idx_pipe_L', 'idx_ext_L', 'idx_intf_all', ...
        'idx_ext_U', 'idx_int_U', 'n', 'D', 'Q_heat', 'QWater', ...
        'T_interface_est_eval', 'T_intf_face');
    fprintf('  已保存 M3_%s.mat（耗时 %.1f s）\n', cname, toc(t_start));
end

fprintf('\n=== 参照：基线 Q（500 W）训练几何误差 mean=4.18 / median=2.91 / max=24.50 K ===\n');
fprintf('=== 完成。请把两行 M3_ROW 贴回。 ===\n');
