%% run_optimization_surrogate.m
% 基于 surrogateopt 的双路线设计优化对比（MathWorks 官例
% "Design Optimization for Reaching Target Temperature" 的 Hausen D 方案复刻）
%
% 目的：验证尽管 Dual-PINN 单点预测与 FEM 存在若干 K 误差，其驱动的
%   优化仍能获得与 FEM 驱动相同或等效的可行优化结果——代理模型的
%   准确性与高效性的闭环证据（呼应论文 §3.6 成本分析）。
%
% 优化提法（与官例一致）：
%   min_{n,D} |T* − max T(x,y,z; n,D)|
%   s.t.  max T ≤ T*（达到但不超过目标温度），T* = 358.15 K
%         3 ≤ n ≤ 9（整数），0.013 ≤ D ≤ 0.019 m
%   ★ 设计域取论文 zero-shot 验证过的范围（官例为 1≤n≤9、0.005≤D≤0.019，
%     超出部分属外推，如需扩大请先补 zero-shot 验证）。
%
% 两条路线：
%   路线 A（PINN 代理）：obj_pinn_temperature —— 特征+双网络前向，
%     T_intf_est 由响应面给出、Tmax 经 δ(n,D) 偏差面修正，循环内无 FEM；
%   路线 B（FEM 真值）：obj_fem_temperature —— 与 zero-shot 同一 Hausen
%     FEM 协议，单次 13–32 s，全程约 30–90 min（可置 RUN_FEM_ROUTE=false
%     先只看路线 A）。
%   路线 A 结束后自动用 FEM 复核其最优设计；若真值超限，按超限量+0.5 K
%   安全裕度自动重跑一次路线 A（保守代理的标准做法）并再次复核。
%
% ★ 20261112 修复版（相对首版的变化）：
%   1) 新增一次性标定 calibrate_optimization_surrogate（12 点满秩 DoE）：
%      首版 7 个标定点严格共线（D = 0.022−0.001n），二次基秩仅 3，D 效应
%      塌缩（日志中目标面只剩 7 个条带）；现于首次运行前自动执行标定
%      （约 5–8 min，一次性成本），生成 Calibration_Surrogate.mat。
%   2) 新增 Tmax 偏差修正面 δ(n,D) = Tmax_FEM − Tmax_PINN（多保真度差异
%      面）：修复上板特征不含 (n,D) 导致的 ~8 K 系统低偏（首版目标面
%      封顶 5.29 K、ObjectiveLimit 不可达）。
%   3) 修复 surrogateopt 输出字段名（R2025a 为 output.funccount，
%      首版 output.funcCount 报错导致复核段未执行）。
%   4) 新增 SAVE_HISTORY 开关：目标函数逐次记录评估日志
%      （opt_log_eval），每段优化结束后自绘论文用迭代收敛图
%      （opt_plot_history，可行/超限采样点 + 最优可行值下降曲线 +
%      ObjectiveLimit 参考线，对数纵轴，Times 字体，300 dpi PNG + .fig），
%      并同时导出官方 surrogateoptplot 图窗（save_surrogateoptplot）；
%      等高图与最优温度场图同步升级为 300 dpi 导出。
%
% 用法：把本文件与包内其他 .m 放在同一文件夹，整文件 F5 或分节运行
%   （辅助函数全部为独立文件，分节运行无可见性问题）。
%   依赖工具箱：Global Optimization（surrogateopt）、PDE（FEM 路线）、
%   Deep Learning（dlnetwork 前向）。

clear; clc; close all
rng(42)

%% ===== 0. 开关与共享参数 =====
RUN_PINN_ROUTE   = true;    % 路线 A：PINN 代理（快，~1–8 min）
RUN_FEM_ROUTE    = true;    % 路线 B：FEM 真值（慢，~30–90 min）
AUTO_MARGIN      = true;    % 路线 A 结果 FEM 复核超限时，自动加裕度重跑
DRAW_LANDSCAPE   = true;    % 画 PINN 目标面等高图（便宜）
SAVE_HISTORY     = true;    % 记录逐次评估并导出论文用迭代过程图（300 dpi）

P = opt_default_params();

Tstar = 358.15;           % 目标温度（85 °C，与官例及论文术语表 T* 一致）
lb = [3; 0.013];  ub = [9; 0.019];  intcon = 1;

opts = optimoptions('surrogateopt', ...
    'ObjectiveLimit', 0.1, ...        % 与官例一致：|Tmax−T*| ≤ 0.1 即停
    'PlotFcn', 'surrogateoptplot', ...
    'Display', 'iter');
% 若有 Parallel Computing Toolbox 可加速路线 B（牺牲可复现性）：
% opts.UseParallel = true;

FEAS = {'超限', '可行'};   % 可行性标签（下标 = (Tmax<=Tstar)+1）

%% ===== 1. 标定加载（路线 A 的基线输入 + Tmax 偏差修正）=====
if exist('Calibration_Surrogate.mat', 'file') ~= 2
    fprintf(['首次运行：未找到 Calibration_Surrogate.mat，\n' ...
        '先执行一次性标定 calibrate_optimization_surrogate（约 5–8 min）...\n\n']);
    calibrate_optimization_surrogate;
end
[P.tintf_coeffs, rs_info] = fit_tintf_rs(true);
P.tmax_delta_coeffs = rs_info.delta_coeffs;

%% ===== 2. 路线 A：PINN 代理驱动优化 =====
if RUN_PINN_ROUTE
    fprintf('========================================\n');
    fprintf('=== 路线 A：PINN 代理（%s 评估点，δ 修正）===\n', P.eval_mode);
    fprintf('========================================\n');
    P.safety_margin = 0;
    if SAVE_HISTORY
        delete('OptLog_A_PINN.mat');          % 清掉上一轮残档
        P.log_tag = 'A_PINN';
        fh_before_A = findall(0, 'Type', 'figure');
    end
    t0 = tic;
    [sol_pinn, fval_pinn, flag_pinn, output_pinn] = surrogateopt( ...
        @(v) obj_pinn_temperature(v, Tstar, P), lb, ub, intcon, opts);
    t_opt_pinn = toc(t0);
    if SAVE_HISTORY
        P.log_tag = '';
        opt_plot_history('A_PINN', 'Route A: Dual-PINN surrogate');
        save_surrogateoptplot(fh_before_A, 'Optimization_surrogateoptplot_RouteA.png');
    end
    if isfield(output_pinn, 'funccount'), nfcA = output_pinn.funccount;
    elseif isfield(output_pinn, 'funcCount'), nfcA = output_pinn.funcCount;
    else, nfcA = NaN; end
    fprintf(['\n路线 A 完成: n*=%d, D*=%.4f m, fval=%.4f K, ' ...
        '评估 %d 次, 墙钟 %.1f s（%.2f s/次）\n'], ...
        sol_pinn(1), sol_pinn(2), fval_pinn, nfcA, ...
        t_opt_pinn, t_opt_pinn/max(nfcA,1));

    %% ----- 2b. FEM 复核路线 A 最优设计；超限则自动加裕度重跑 -----
    tpA = pinn_tmax_at(sol_pinn, Tstar, P);
    [~, chk] = obj_fem_temperature(sol_pinn, Tstar, P);
    fprintf('FEM 复核: 真实 Tmax = %.2f K（PINN 自评 %.2f K，差 %+.2f K），%s\n', ...
        chk.Tmax, tpA, chk.Tmax - tpA, FEAS{(chk.Tmax <= Tstar) + 1});

    if AUTO_MARGIN && chk.Tmax > Tstar
        violation = chk.Tmax - Tstar;
        P.safety_margin = violation + 0.5;
        fprintf('\n★ 触发安全裕度重跑：margin = %.2f K（超限 %.2f + 0.5 缓冲）\n', ...
            P.safety_margin, violation);
        if SAVE_HISTORY
            delete('OptLog_A2_margin.mat');
            P.log_tag = 'A2_margin';
            fh_before_A2 = findall(0, 'Type', 'figure');
        end
        t0 = tic;
        [sol_pinn, fval_pinn, flag_pinn, output_pinn] = surrogateopt( ...
            @(v) obj_pinn_temperature(v, Tstar, P), lb, ub, intcon, opts);
        t_opt_pinn = t_opt_pinn + toc(t0);
        if SAVE_HISTORY
            P.log_tag = '';
            opt_plot_history('A2_margin', ...
                'Route A (rerun): Dual-PINN surrogate with safety margin');
            save_surrogateoptplot(fh_before_A2, ...
                'Optimization_surrogateoptplot_RouteA2.png');
        end
        tpA = pinn_tmax_at(sol_pinn, Tstar, P);
        [~, chk] = obj_fem_temperature(sol_pinn, Tstar, P);
        fprintf('裕度重跑: n*=%d, D*=%.4f m; FEM 复核 Tmax = %.2f K，%s\n', ...
            sol_pinn(1), sol_pinn(2), chk.Tmax, FEAS{(chk.Tmax <= Tstar) + 1});
        if chk.Tmax > Tstar
            fprintf(['⚠ 复核仍超限 %.2f K：δ 面在该区域残差偏大，' ...
                '可再加大 P.safety_margin 或在标定 DoE 中局部加点。\n'], ...
                chk.Tmax - Tstar);
        end
    end
end

%% ===== 3. 路线 B：FEM 真值驱动优化 =====
if RUN_FEM_ROUTE
    fprintf('\n========================================\n');
    fprintf('=== 路线 B：FEM 真值（参照，较慢）===\n');
    fprintf('========================================\n');
    P.safety_margin = 0;   % 真值路线不需要裕度
    if SAVE_HISTORY
        delete('OptLog_B_FEM.mat');
        P.log_tag = 'B_FEM';
        fh_before_B = findall(0, 'Type', 'figure');
    end
    t0 = tic;
    [sol_fem, fval_fem, flag_fem, output_fem] = surrogateopt( ...
        @(v) obj_fem_temperature(v, Tstar, P), lb, ub, intcon, opts);
    t_opt_fem = toc(t0);
    if SAVE_HISTORY
        P.log_tag = '';
        opt_plot_history('B_FEM', 'Route B: FEM truth');
        save_surrogateoptplot(fh_before_B, 'Optimization_surrogateoptplot_RouteB.png');
    end
    if isfield(output_fem, 'funccount'), nfcB = output_fem.funccount;
    elseif isfield(output_fem, 'funcCount'), nfcB = output_fem.funcCount;
    else, nfcB = NaN; end
    fprintf(['\n路线 B 完成: n*=%d, D*=%.4f m, fval=%.4f K, ' ...
        '评估 %d 次, 墙钟 %.1f s（%.2f s/次）\n'], ...
        sol_fem(1), sol_fem(2), fval_fem, nfcB, ...
        t_opt_fem, t_opt_fem/max(nfcB,1));
end

%% ===== 4. 交叉验证汇总 =====
fprintf('\n========================================\n');
fprintf('=== 双路线交叉验证汇总 ===\n');
fprintf('========================================\n');
fprintf('%-14s %4s %8s %12s %14s %10s\n', ...
    '设计', 'n', 'D(m)', 'Tmax_PINN', 'Tmax_FEM真值', '可行(FEM)');
if RUN_PINN_ROUTE
    tpA = pinn_tmax_at(sol_pinn, Tstar, P);
    [~, cfA] = obj_fem_temperature(sol_pinn, Tstar, P);
    fprintf('%-14s %4d %8.4f %12.2f %14.2f %10s\n', 'PINN 最优', ...
        sol_pinn(1), sol_pinn(2), tpA, cfA.Tmax, FEAS{(cfA.Tmax <= Tstar) + 1});
end
if RUN_FEM_ROUTE
    tpB = pinn_tmax_at(sol_fem, Tstar, P);
    [~, cfB] = obj_fem_temperature(sol_fem, Tstar, P);
    fprintf('%-14s %4d %8.4f %12.2f %14.2f %10s\n', 'FEM 最优', ...
        sol_fem(1), sol_fem(2), tpB, cfB.Tmax, FEAS{(cfB.Tmax <= Tstar) + 1});
end
if RUN_PINN_ROUTE && RUN_FEM_ROUTE
    fprintf('\n设计差异: Δn = %d, ΔD = %.4f m\n', ...
        sol_pinn(1) - sol_fem(1), sol_pinn(2) - sol_fem(2));
    fprintf('FEM 真值口径: PINN 最优 |Tmax−T*| = %.3f K vs FEM 最优 %.3f K\n', ...
        abs(cfA.Tmax - Tstar), abs(cfB.Tmax - Tstar));
    fprintf('优化墙钟: PINN %.1f s vs FEM %.1f s（加速 %.0f×）\n', ...
        t_opt_pinn, t_opt_fem, t_opt_fem / t_opt_pinn);
    fprintf('（另：路线 A 的一次性标定成本见 Calibration_Surrogate.mat，约 5–8 min）\n');
end

%% ===== 5. PINN 目标面等高图（n 整数 × D 网格）=====
if DRAW_LANDSCAPE && RUN_PINN_ROUTE
    fprintf('\n绘制 PINN 目标面等高图 ...\n');
    nn = 3:9;  dd = linspace(0.013, 0.019, 13);
    TM = zeros(numel(dd), numel(nn));
    Pdraw = P;  Pdraw.safety_margin = 0;
    for i = 1:numel(nn)
        for j = 1:numel(dd)
            TM(j, i) = pinn_tmax_at([nn(i), dd(j)], Tstar, Pdraw);
        end
    end
    figure('Name', 'PINN Tmax(n,D) 与最优设计', 'Position', [80 80 760 560]);
    contourf(nn, dd*1000, TM, 20, 'LineColor', 'none');  hold on
    [~, hC] = contour(nn, dd*1000, TM, [Tstar Tstar], 'r-', 'LineWidth', 2);
    hC.DisplayName = sprintf('T_{max} = T^* = %.2f K (feasibility boundary)', Tstar);
    hP = plot(sol_pinn(1), sol_pinn(2)*1000, 'p', 'MarkerSize', 15, ...
        'MarkerFaceColor', [0.95 0.60 0.10], 'MarkerEdgeColor', 'k', ...
        'LineWidth', 1.0, 'DisplayName', 'PINN optimum');
    hLeg = [hC, hP];
    if RUN_FEM_ROUTE
        hM = plot(sol_fem(1), sol_fem(2)*1000, 's', 'MarkerSize', 11, ...
            'MarkerFaceColor', 'm', 'MarkerEdgeColor', 'k', ...
            'LineWidth', 1.0, 'DisplayName', 'FEM optimum');
        hLeg = [hC, hP, hM];
    end
    xlabel('Number of pipes {\itn}');  ylabel('Pipe diameter {\itD} (mm)');
    title('PINN-predicted T_{max}({\itn}, {\itD}) landscape and optima');
    cb = colorbar;  cb.Label.String = 'T_{max} (K)';
    legend(hLeg, 'Location', 'southeast');   % 显式句柄列表：色带不进图例
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 10);
    exportgraphics(gcf, 'Optimization_Landscape_PINN.png', 'Resolution', 300);
end

%% ===== 6. 最优设计温度场（FEM 复核解）与存档 =====
if RUN_PINN_ROUTE
    [~, best] = obj_fem_temperature(sol_pinn, Tstar, P);
    figure('Name', 'FEM field of PINN optimum');
    pdeplot3D(best.results.Mesh, ColorMapData=best.results.Temperature);
    remove_triad(gca);
    cb = colorbar;  cb.Label.String = '{\itT} (K)';
    title(sprintf(['FEM-verified temperature field of the PINN optimum ' ...
        '({\\itn} = %d, {\\itD} = %.1f mm), {\\itT}_{max} = %.2f K'], ...
        sol_pinn(1), sol_pinn(2)*1000, best.Tmax));
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 10);
    exportgraphics(gcf, 'Optimization_Optimum_PINN_FEMfield.png', 'Resolution', 300);
end

S = struct('P', P, 'Tstar', Tstar, 'rs_info', rs_info);
if RUN_PINN_ROUTE
    S.sol_pinn = sol_pinn;  S.fval_pinn = fval_pinn;
    S.output_pinn = output_pinn;  S.t_opt_pinn = t_opt_pinn;
end
if RUN_FEM_ROUTE
    S.sol_fem = sol_fem;  S.fval_fem = fval_fem;
    S.output_fem = output_fem;  S.t_opt_fem = t_opt_fem;
end
save('Optimization_Results.mat', '-struct', 'S');
fprintf('\n已保存 Optimization_Results.mat（+ 图 PNG）。\n');
