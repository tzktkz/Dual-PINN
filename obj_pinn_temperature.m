function [ff, out] = obj_pinn_temperature(v, Tstar, P)
%OBJ_PINN_TEMPERATURE  优化目标（PINN 代理路线）：Dual-PINN 前向预测
%   [ff, out] = obj_pinn_temperature(v, Tstar, P)
%   与 obj_fem_temperature 同一优化提法：
%     ff.Fval = |T* − Tmax|，ff.Ineq = Tmax − (T* − P.safety_margin)
%   差异仅在 Tmax 的获得方式：特征构建 + 双网络前向，无 PDE 求解。
%
%   ★ 循环内无 FEM：T_intf_est 由响应面给出（fit_tintf_rs；12 点满秩
%     标定见 calibrate_optimization_surrogate）。
%   ★ 20261112：Tmax = 双网络前向场最大值 + δ(n,D) 偏差修正
%     （P.tmax_delta_coeffs，多保真度差异面；空 = 不修正，回退首版行为）。
%     背景：上板特征不含 (n,D)，原始代理的 Tmax = T_intf + C 中 C 近似
%     常数（~1.7 K），FEM 真值 7–9 K 且随几何变化；δ 面补齐该系统偏差。
%   ★ P.tintf_override 非空时逐点强制指定 T_intf（标定脚本专用，绕过
%     响应面以避免循环依赖）。
%   ★ 评估点两种模式（P.eval_mode）：
%     'grid'（默认）——固定笛卡尔评估网格（nx×ny×nz），剔除管内点，
%                       完全无网格生成，单次查询亚秒级；
%     'mesh'         —— 与 FEM 路线同一网格节点（论文计时口径，
%                       同网格同后处理，仍省掉 PDE 求解）。
%   ★ 快照经 persistent 缓存，只在首次调用时加载一次。
%   依赖：Snapshot_Epoch3000.mat（18 维基线）、build_features_lower/upper、
%         predict_T_L/T_U、build_plate_geometry（mesh 模式）。

    persistent NET_L NET_U
    if isempty(NET_L)
        S = load('Snapshot_Epoch3000.mat');
        NET_L = S.snapshot.net_L;
        NET_U = S.snapshot.net_U;
    end

    n = v(1);  D = v(2);
    assert(n == round(n) && n >= 1, ...
        'obj_pinn_temperature 要求整数管数 n（请确认 surrogateopt 的 intcon=1）');

    %% ----- T_intf_est：响应面（或标定时的逐点覆盖值）-----
    if isfield(P, 'tintf_override') && ~isempty(P.tintf_override)
        T_intf = P.tintf_override;
    else
        c = P.tintf_coeffs;
        T_intf = c(1) + c(2)*n + c(3)*D + c(4)*n^2 + c(5)*n*D + c(6)*D^2;
    end

    edgeGap = 1.1*D/2;
    pipe_xc = linspace(edgeGap, P.W-edgeGap, n);

    %% ----- 评估点 -----
    switch P.eval_mode
        case 'grid'
            xg = linspace(0, P.W, P.grid_nx);
            yg = linspace(-P.L/2, P.L/2, P.grid_ny);
            zg = linspace(0, 2*P.H, P.grid_nz);
            [XX, YY, ZZ] = ndgrid(xg, yg, zg);
            X = XX(:).';  Y = YY(:).';  Z = ZZ(:).';
            % 剔除管内点（管轴沿 y，截面圆心 (pipe_xc, H/2)）
            inside = false(size(X));
            for k = pipe_xc
                inside = inside | ((X-k).^2 + (Z-P.H/2).^2 < (D/2)^2);
            end
            X = X(~inside);  Y = Y(~inside);  Z = Z(~inside);
        case 'mesh'
            g = build_plate_geometry(n, D, P);
            mm = femodel(AnalysisType="thermalSteady", Geometry=g);
            mm = generateMesh(mm, Hface={1:n, D/5}, GeometricOrder="linear");
            X = mm.Mesh.Nodes(1,:);  Y = mm.Mesh.Nodes(2,:);  Z = mm.Mesh.Nodes(3,:);
        otherwise
            error('未知 P.eval_mode: %s（应为 ''grid'' 或 ''mesh''）', P.eval_mode);
    end

    %% ----- 特征 + 双网络前向（与 zero-shot 同一协议）-----
    is_lower = Z < P.H;
    feat_lower = build_features_lower(X(is_lower), Y(is_lower), Z(is_lower), ...
        pipe_xc, P.W, P.L, P.H, D, n);
    assert(size(feat_lower, 1) == 18, ...
        '特征维度=%d ≠ 18：请确认快照为 18 维基线（ADD_THROAT_TIER2=false）', ...
        size(feat_lower, 1));
    T_lower = predict_T_L(NET_L, dlarray(feat_lower, 'CB'), ...
        P.T_cool, T_intf, P.T_half, 0.0050, 0.9950);

    feat_upper = build_features_upper(X(~is_lower), Y(~is_lower), Z(~is_lower), ...
        P.W, P.L, P.H);
    T_upper = predict_T_U(NET_U, dlarray(feat_upper, 'CB'), T_intf, P.T_half);

    T_all = [extractdata(T_lower), extractdata(T_upper)];
    Tmax_raw = max(T_all);

    %% ----- Tmax 偏差修正（δ 面；无标定时不修正） -----
    delta = 0;
    if isfield(P, 'tmax_delta_coeffs') && ~isempty(P.tmax_delta_coeffs)
        d = P.tmax_delta_coeffs;
        delta = d(1) + d(2)*n + d(3)*D + d(4)*n^2 + d(5)*n*D + d(6)*D^2;
    end
    Tmax = Tmax_raw + delta;

    ff.Fval = abs(Tstar - Tmax);
    ff.Ineq = Tmax - (Tstar - P.safety_margin);

    if nargout > 1
        out = struct('Tmax', Tmax, 'Tmax_raw', Tmax_raw, 'delta', delta, ...
                     'T_intf_est', T_intf, 'n', n, 'D', D, ...
                     'T_all', T_all, 'X', X, 'Y', Y, 'Z', Z);
    end

    %% ----- 评估日志（供论文迭代过程图；仅优化循环内开启） -----
    if isfield(P, 'log_tag') && ~isempty(P.log_tag)
        opt_log_eval(P.log_tag, n, D, ff.Fval, ff.Ineq);
    end
end
