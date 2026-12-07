function calibrate_optimization_surrogate()
%CALIBRATE_OPTIMIZATION_SURROGATE  PINN 优化路线的一次性离线标定（约 5–8 min）
%   calibrate_optimization_surrogate
%
%   ★ 20261112 修复版：针对首版暴露的两个缺陷——
%     (1) 原 7 个标定点严格共线（D = 0.022 − 0.001n，zero-shot DoE 的
%         设计使然），二次基 [1,n,D,n²,nD,D²] 秩仅 3，MATLAB 基本解把
%         D 的系数塌缩为 0（日志中目标面只剩 7 个离散条带即为此故）；
%     (2) 上板特征不含 (n,D)，PINN 的 Tmax = T_intf + C 中 C 近似为
%         常数（~1.7 K），而 FEM 真值 C = Tmax − T_intf 为 7–9 K 且随
%         几何变化 → 代理面在热端角落有 ~8 K 系统偏差，约束判定失真。
%   本脚本以标准的多保真度差异面（discrepancy surface）思路修复：
%     · 在 7 个既有点之外补 5 个离线点（含三个域角点），构成 12 点
%       满秩 DoE（rank=6），重新拟合 T_intf(n,D) 二次响应面；
%     · 逐点同时记录 Tmax_FEM 与 Tmax_PINN，拟合偏差修正面
%       δ(n,D) = Tmax_FEM − Tmax_PINN，存入同一标定文件。
%   优化循环内仍零 FEM（δ 只是多项式求值）；这 12 次 FEM 求解是代理
%   路线的一次性标定成本，论文中应计入路线 A 的总成本（约 3–6 min）。
%
%   协议与 run_zeroshot_timing / obj_fem_temperature 完全一致：
%   Hausen 发展段边界（恒等拆分）、Hface={1:n, D/5}、QWater=415.9·n/5、
%   rng(42) 重放 500 个上板弱锚点取 FEM 场均值作为 T_intf 协议值。
%
%   输出：Calibration_Surrogate.mat（供 fit_tintf_rs / obj_pinn_temperature
%   自动读取）。重复运行会覆盖旧文件。
%
%   依赖：opt_default_params / build_plate_geometry / hausenBC / h_local /
%   tb_local / obj_pinn_temperature（内含 Snapshot_Epoch3000.mat 缓存加载）。

    clc; close all;
    rng(42);
    t_start_all = tic;

    %% ===== 0. 参数与 12 点满秩 DoE =====
    P = opt_default_params();
    % 前 7 行：既有点（训练几何 + 6 个 zero-shot 案例，共线）；
    % 后 5 行：补点（打破共线，覆盖冷/热角点与域内）
    doe_n = [5; 3; 4; 6; 7; 8; 9;   3; 4; 6; 8; 9];
    doe_D = [0.017; 0.019; 0.018; 0.016; 0.015; 0.014; 0.013; ...
             0.013; 0.013; 0.019; 0.016; 0.019];
    tag   = ["训练"; "case1"; "case2"; "case3"; "case4"; "case5"; "case6"; ...
             "补点A"; "补点B"; "补点C"; "补点D"; "补点E"];
    m = numel(doe_n);

    % 满秩自检
    A0 = [ones(m,1), doe_n, doe_D, doe_n.^2, doe_n.*doe_D, doe_D.^2];
    fprintf('=== PINN 优化代理一次性标定（%d 点 DoE，rank=%d/6）===\n', ...
        m, rank(A0));
    assert(rank(A0) == 6, 'DoE 仍不满秩，请调整补点位置');

    %% ===== 1. 逐点 FEM 真值 + PINN 原始预测 =====
    Tv       = zeros(m,1);   % T_intf 协议值（弱锚点 FEM 均值）
    Tmax_fem = zeros(m,1);
    Tmax_pnn = zeros(m,1);   % 用 FEM 锚定 T_intf 的 PINN 原始 Tmax
    t_fem    = zeros(m,1);
    n_nodes  = zeros(m,1);

    fprintf('\n%-6s %3s %8s %10s %10s %11s %10s %9s %8s\n', ...
        '点', 'n', 'D(m)', 'T_intf', 'Tmax_FEM', 'Tmax_PINN', 'δ=差值', 't_FEM', '节点');
    fprintf('%s\n', repmat('-', 1, 86));

    for k = 1:m
        n = doe_n(k);  D = doe_D(k);

        %% ----- FEM（与 obj_fem_temperature 同一 Hausen 协议） -----
        t1 = tic;
        g = build_plate_geometry(n, D, P);
        mm = femodel(AnalysisType="thermalSteady", Geometry=g);
        mm.MaterialProperties(1) = materialProperties(ThermalConductivity=P.k_plate);
        mm.MaterialProperties(2) = materialProperties(ThermalConductivity=P.k_block);
        mm.CellLoad(2) = cellLoad(Heat=P.Q_heat);
        mm.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
            faceLoad(ConvectionCoefficient=P.h_ext, AmbientTemperature=P.T_air);
        P_hw = struct('mDot', P.m_dot, 'D', D, 'kW', P.k_water, 'mu', P.mu, ...
                      'cp', P.cp_water, 'TIn', P.T_cool, 'L', P.L, 'nPipe', n, ...
                      'QWater', 415.9 * n / 5);
        hFace  = @(location,~) h_local(location.y + P.L/2, P_hw);
        TbFace = @(location,~) tb_local(location.y + P.L/2, P_hw);
        mm.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
            AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));
        mm = generateMesh(mm, Hface={1:n, D/5}, GeometricOrder="linear");
        T_fem = reshape(solve(mm).Temperature, 1, []);
        t_fem(k) = toc(t1);

        X = mm.Mesh.Nodes(1,:);  Y = mm.Mesh.Nodes(2,:);  Z = mm.Mesh.Nodes(3,:);
        n_nodes(k)  = numel(X);
        Tmax_fem(k) = max(T_fem);

        %% ----- T_intf 协议值：rng(42) 重放 500 弱锚点，FEM 场插值取均值 -----
        F3 = scatteredInterpolant(X', Y', Z', T_fem', 'linear', 'nearest');
        rng(42);
        n_weak = 500;
        Xw = P.W * rand(1, n_weak);
        Yw = -P.L/2 + P.L * rand(1, n_weak);
        Zw = (P.H + 0.2*P.H) + (2*P.H - 1.2*P.H) * rand(1, n_weak);
        Tv(k) = mean(F3(Xw, Yw, Zw));

        %% ----- PINN 原始 Tmax（tintf_override 绕过响应面，保证无循环依赖） -----
        Pc = P;
        Pc.tintf_override    = Tv(k);
        Pc.tmax_delta_coeffs = [];
        [~, oc] = obj_pinn_temperature([n, D], 358.15, Pc);
        Tmax_pnn(k) = oc.Tmax;

        fprintf('%-6s %3d %8.4f %10.2f %10.2f %11.2f %+10.2f %9.1f %8d\n', ...
            tag(k), n, D, Tv(k), Tmax_fem(k), Tmax_pnn(k), ...
            Tmax_fem(k) - Tmax_pnn(k), t_fem(k), n_nodes(k));
    end
    delta_v = Tmax_fem - Tmax_pnn;

    %% ===== 2. 拟合 T_intf 与 δ 的二次响应面（12 点满秩） =====
    A = A0;
    coeffs_tintf = A \ Tv;
    coeffs_delta = A \ delta_v;

    res_t = Tv      - A*coeffs_tintf;
    res_d = delta_v - A*coeffs_delta;

    % 留一交叉验证（诚实的外推误差估计）
    loo_t = zeros(m,1);  loo_d = zeros(m,1);
    for k = 1:m
        keep = setdiff(1:m, k);
        loo_t(k) = Tv(k)      - A(k,:)*(A(keep,:) \ Tv(keep));
        loo_d(k) = delta_v(k) - A(k,:)*(A(keep,:) \ delta_v(keep));
    end

    info_tintf = struct('max_resid', max(abs(res_t)), ...
                        'rmse', sqrt(mean(res_t.^2)), ...
                        'max_loo', max(abs(loo_t)));
    info_delta = struct('max_resid', max(abs(res_d)), ...
                        'rmse', sqrt(mean(res_d.^2)), ...
                        'max_loo', max(abs(loo_d)));

    fprintf('\n--- T_intf 响应面（12 点满秩二次）---\n');
    fprintf('  残差: max |r| = %.3f K, RMSE = %.3f K, 留一 max = %.3f K\n', ...
        info_tintf.max_resid, info_tintf.rmse, info_tintf.max_loo);
    fprintf('--- Tmax 偏差修正面 δ(n,D)（δ 范围 %.2f ~ %.2f K）---\n', ...
        min(delta_v), max(delta_v));
    fprintf('  残差: max |r| = %.3f K, RMSE = %.3f K, 留一 max = %.3f K\n', ...
        info_delta.max_resid, info_delta.rmse, info_delta.max_loo);

    %% ===== 3. 完整代理路径自检（RS T_intf + δ 修正 vs FEM 真值） =====
    % 优化循环内的实际预测 = PINN场(T_intf_RS) 的 max + δ_RS；
    % 利用场关于 T_intf 的仿射性，标定点上 = Tmax_PINN + (T_intf_RS − Tv) + δ_RS
    fprintf('\n--- 完整代理路径自检（标定点上，vs FEM 真值）---\n');
    fprintf('%-6s %3s %8s %10s %12s %10s\n', '点', 'n', 'D(m)', 'Tmax_FEM', 'Tmax_代理修正', '误差');
    err_full = zeros(m,1);
    for k = 1:m
        n = doe_n(k);  D = doe_D(k);
        ak = [1, n, D, n^2, n*D, D^2];
        Tmax_surr = Tmax_pnn(k) + (ak*coeffs_tintf - Tv(k)) + ak*coeffs_delta;
        err_full(k) = Tmax_surr - Tmax_fem(k);
        fprintf('%-6s %3d %8.4f %10.2f %12.2f %+10.2f\n', ...
            tag(k), n, D, Tmax_fem(k), Tmax_surr, err_full(k));
    end
    fprintf('  完整代理 Tmax 误差: mean %.2f K, max %.2f K\n', ...
        mean(abs(err_full)), max(abs(err_full)));

    %% ===== 4. 存档 =====
    calib = struct();
    calib.coeffs_tintf = coeffs_tintf;
    calib.coeffs_delta = coeffs_delta;
    calib.info_tintf   = info_tintf;
    calib.info_delta   = info_delta;
    calib.doe = struct('n', doe_n, 'D', doe_D, 'tag', tag, ...
        'T_intf', Tv, 'Tmax_fem', Tmax_fem, 'Tmax_pinn_raw', Tmax_pnn, ...
        'delta', delta_v, 't_fem', t_fem, 'n_nodes', n_nodes, ...
        'err_full_surr', err_full);
    calib.t_calibrate  = toc(t_start_all);
    calib.created      = datestr(now);
    calib.protocol     = ['Hausen D方案 / Hface={1:n,D/5} / QWater=415.9n/5 / ' ...
        'rng(42) 500弱锚点 T_intf / grid 100x80x11 PINN 原始 Tmax'];
    save('Calibration_Surrogate.mat', 'calib');

    fprintf('\n已保存 Calibration_Surrogate.mat（标定墙钟 %.1f s，其中 FEM 合计 %.1f s）\n', ...
        calib.t_calibrate, sum(t_fem));
    fprintf('请重新运行 run_optimization_surrogate。\n');
end
