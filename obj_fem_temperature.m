function [ff, out] = obj_fem_temperature(v, Tstar, P)
%OBJ_FEM_TEMPERATURE  优化目标（FEM 真值路线）：Hausen 边界三维 PDE 求解
%   [ff, out] = obj_fem_temperature(v, Tstar, P)
%   v = [n, D]：管数（整数，surrogateopt intcon=1 保证）与管径 [m]
%   ff.Fval = |T* − Tmax|        —— 目标：最高温度尽量接近 T*
%   ff.Ineq = Tmax − Tmax_allow  —— 非线性约束 ≤ 0：不超过允许温度
%     （无裕度时 Tmax_allow = T*；P.safety_margin > 0 时收紧为 T* − margin）
%   out.Tmax / out.results / out.model 供交叉验证与绘图
%
%   与 run_generalization_zeroshot / run_zeroshot_timing 完全同一 FEM 协议：
%   同一几何构造（build_plate_geometry）、同一网格控制 Hface={1:n, D/5}、
%   同一 Hausen 发展段管壁边界（hausenBC 恒等拆分，R2025a 标量限制规避）、
%   QWater = 415.9×n/5（单管吸热≈常数假设，见 zero-shot 脚本文件头）。

    n = v(1);  D = v(2);
    assert(n == round(n) && n >= 1, ...
        'obj_fem_temperature 要求整数管数 n（请确认 surrogateopt 的 intcon=1）');

    %% ----- 几何 + 模型 -----
    g = build_plate_geometry(n, D, P);
    m = femodel(AnalysisType="thermalSteady", Geometry=g);
    m.MaterialProperties(1) = materialProperties(ThermalConductivity=P.k_plate);
    m.MaterialProperties(2) = materialProperties(ThermalConductivity=P.k_block);
    m.CellLoad(2) = cellLoad(Heat=P.Q_heat);

    % 外表面自然对流（除管壁与界面外的全部面）
    m.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
        faceLoad(ConvectionCoefficient=P.h_ext, AmbientTemperature=P.T_air);

    % 管壁 Hausen 发展段边界（恒等拆分 h(y)·(T−T_b(y)) = h(y)·T − h(y)·T_b(y)）
    P_hw = struct('mDot', P.m_dot, 'D', D, 'kW', P.k_water, 'mu', P.mu, ...
                  'cp', P.cp_water, 'TIn', P.T_cool, 'L', P.L, 'nPipe', n, ...
                  'QWater', 415.9 * n / 5);
    hFace  = @(location,~) h_local(location.y + P.L/2, P_hw);
    TbFace = @(location,~) tb_local(location.y + P.L/2, P_hw);
    m.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
        AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));

    %% ----- 网格 + 求解 -----
    m = generateMesh(m, Hface={1:n, D/5}, GeometricOrder="linear");
    R = solve(m);

    Tmax = max(R.Temperature);
    ff.Fval = abs(Tstar - Tmax);
    ff.Ineq = Tmax - (Tstar - P.safety_margin);

    if nargout > 1
        out = struct('Tmax', Tmax, 'results', R, 'model', m, ...
                     'n', n, 'D', D);
    end

    %% ----- 评估日志（供论文迭代过程图；仅优化循环内开启） -----
    if isfield(P, 'log_tag') && ~isempty(P.log_tag)
        opt_log_eval(P.log_tag, n, D, ff.Fval, ff.Ineq);
    end
end
