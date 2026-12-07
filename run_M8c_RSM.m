% run_M8c_RSM.m — M8(c)：1D 模型上的响应面（RSM）作为代理替代方案的对比实验
%
% 目的：审稿人 M8 选项 (c) "a response surface over the 1D model"。本脚本：
%   1) 在 (n,D) 设计域 n∈[3,9]、D∈[0.013,0.019] 上用 9 点设计（CCD 型：
%      4 角点 + 4 轴点 + 中心）评估论文 §2.5 的 1D 界面温度模型；
%   2) 拟合二次响应面（归一化变量），报告拟合保真度（R²、拟合残差、LOO）——
%      预期拟合误差 << 1 K，即 "RSM over 1D" ≈ 1D 模型本身；
%   3) 在 7 个已有 FEM 参考的几何（Table R8 口径：连续 h_eff、未取整）+
%      1 个离曲线几何（n=5, D=0.013，FEM 界面面均值 360.2397 K，来自
%      run_M3_offcurve.m）上对比 RSM 预测 vs FEM；
%   4) 盲点演示：T_1D(n=5, D=0.017) 与 T_1D(n=5, D=0.013) 之差（h̄_m·A_pipe
%      不变 ⇒ 1D/RSM 完全无法区分）vs FEM 界面之差（≈20 K）。
%
% 1D 模型公式与 run_zeroshot_timing.m 第 239–253 行逐行一致（连续 h_eff，
% 与答复信 Table R8 同口径）；h̄_m 由 hausenBC.m 按生产同一 P_hw 约定计算。
% ★ 依赖：hausenBC.m（与本脚本同文件夹，PINN_Hausen_D 目录即可）。纯案头
%   计算，无需 FEM、无需网络快照，秒级完成。
%
% 输出：M8C_FIT / M8C_ROW / M8C_BLIND 标记行（贴回给我填答复信）+
%   M8c_RSM.mat。
%
% 用法: run_M8c_RSM

clear; clc;
rng(42);

%% ===== 固定参数（与主脚本一致）=====
W = 0.2;  L = 0.4;  H = 0.02;
k_plate = 0.5;   k_block = 80;
Q_heat  = 500/(W*L*H);
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;
k_water = 0.598;
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;

%% ===== 1D 界面温度模型（生产口径，连续 h_eff）=====
T1D = @(n, D) local_T1D(n, D, W, L, H, k_plate, k_block, Q_heat, ...
    m_dot, mu, cp_water, k_water, h_ext, T_cool, T_air);

%% ===== 9 点 DoE（CCD 型）并评估 1D 模型 =====
n0 = 6;  D0 = 0.016;  dn = 3;  dD = 0.003;   % 归一化中心与半径
DoE = [3 0.013; 3 0.019; 9 0.013; 9 0.019; ...   % 角点
       6 0.013; 6 0.019; 3 0.016; 9 0.016; ...   % 轴点
       6 0.016];                                  % 中心
n_doe = size(DoE, 1);
T_doe = zeros(n_doe, 1);
for i = 1:n_doe
    T_doe(i) = T1D(DoE(i,1), DoE(i,2));
end
fprintf('=== DoE 1D 评估（%d 点）===\n', n_doe);
for i = 1:n_doe
    fprintf('  n=%d, D=%.4f → T_1D = %.4f K\n', DoE(i,1), DoE(i,2), T_doe(i));
end

%% ===== 拟合二次响应面（归一化变量 u,v ∈ [-1,1]）=====
u = (DoE(:,1) - n0)/dn;
v = (DoE(:,2) - D0)/dD;
A = [ones(n_doe,1), u, v, u.^2, u.*v, v.^2];
c = A \ T_doe;
T_fit = A*c;
res = T_doe - T_fit;
R2 = 1 - sum(res.^2)/sum((T_doe-mean(T_doe)).^2);
% LOO（帽子矩阵）
H_hat = A * ((A'*A) \ A');
hlev = diag(H_hat);
e_loo = res ./ (1 - hlev);
fprintf('\n=== RSM 拟合保真度 ===\n');
fprintf('  R² = %.6f,  最大拟合残差 = %.4f K,  LOO 最大 = %.4f K\n', ...
    R2, max(abs(res)), max(abs(e_loo)));
fprintf('M8C_FIT|R2=%.6f|maxfit=%.4f|loo_max=%.4f\n', R2, max(abs(res)), max(abs(e_loo)));

RSM = @(n, D) [1, (n-n0)/dn, (D-D0)/dD, ((n-n0)/dn)^2, ...
    ((n-n0)/dn)*((D-D0)/dD), ((D-D0)/dD)^2] * c;

%% ===== 在 7 个参考几何 + 1 个离曲线几何上对比 =====
% T_FEM = Hausen FEM 界面面均值（Table R8 / run_M3_offcurve 实测）
EVAL = { ...
  'Training',  5, 0.017, 340.19; ...
  'case1_n3',  3, 0.019, 351.93; ...
  'case2_n4',  4, 0.018, 344.28; ...
  'case3_n6',  6, 0.016, 338.61; ...
  'case4_n7',  7, 0.015, 338.33; ...
  'case5_n8',  8, 0.014, 339.25; ...
  'case6_n9',  9, 0.013, 340.49; ...
  'offcurve',  5, 0.013, 360.2397 };
n_ev = size(EVAL, 1);
fprintf('\n=== RSM(1D) vs FEM 界面温度 ===\n');
fprintf('%-12s %3s %7s %9s %9s %9s %10s %10s\n', ...
    'case', 'n', 'D', 'RSM', 'T_1D直算', 'FEM', 'RSM-FEM', '1D-FEM');
dev_rsm = zeros(n_ev,1); dev_1d = zeros(n_ev,1);
for i = 1:n_ev
    nm = EVAL{i,1}; nn = EVAL{i,2}; dd = EVAL{i,3}; tf = EVAL{i,4};
    t_rsm = RSM(nn, dd);
    t_1d  = T1D(nn, dd);
    dev_rsm(i) = t_rsm - tf;
    dev_1d(i)  = t_1d  - tf;
    fprintf('%-12s %3d %7.4f %9.3f %9.3f %9.3f %+10.3f %+10.3f\n', ...
        nm, nn, dd, t_rsm, t_1d, tf, dev_rsm(i), dev_1d(i));
    fprintf('M8C_ROW|%s|n=%d|D=%.4f|RSM=%.4f|T1D=%.4f|FEM=%.4f|dev_RSM=%+.4f|dev_1D=%+.4f\n', ...
        nm, nn, dd, t_rsm, t_1d, tf, dev_rsm(i), dev_1d(i));
end
fprintf('\n  全部 8 例：RSM-FEM 平均绝对偏差 = %.2f K（1D 直算 %.2f K）\n', ...
    mean(abs(dev_rsm)), mean(abs(dev_1d)));
fprintf('  6 个未见几何：RSM-FEM 平均绝对偏差 = %.2f K\n', mean(abs(dev_rsm(2:7))));
fprintf('M8C_SUM|meanabs_all=%.4f|meanabs_unseen=%.4f|train_dev=%+.4f|offcurve_dev=%+.4f\n', ...
    mean(abs(dev_rsm)), mean(abs(dev_rsm(2:7))), dev_rsm(1), dev_rsm(8));

%% ===== 盲点演示：1D/RSM 无法区分离曲线构型 =====
t_tr  = T1D(5, 0.017);
t_off = T1D(5, 0.013);
fprintf('\n=== 盲点演示 ===\n');
fprintf('  T_1D(n=5,D=0.017) = %.4f K,  T_1D(n=5,D=0.013) = %.4f K,  差 = %+.2e K\n', ...
    t_tr, t_off, t_off - t_tr);
fprintf('  FEM 界面（同两构型）: 340.19 vs 360.24 K,  差 = +20.05 K\n');
fprintf('M8C_BLIND|dT1D=%+.2e|dFEM=+20.05\n', t_off - t_tr);

save('M8c_RSM.mat', 'DoE', 'T_doe', 'c', 'R2', 'res', 'e_loo', 'EVAL', 'dev_rsm', 'dev_1d');
fprintf('\n已保存 M8c_RSM.mat。请把 M8C_FIT / M8C_ROW / M8C_SUM / M8C_BLIND 行贴回。\n');

%% ===== 局部函数：1D 界面温度（与 run_zeroshot_timing 第 239–253 行一致）=====
function b_coef = local_T1D(n, D, W, L, H, k_plate, k_block, Q_heat, ...
    m_dot, mu, cp_water, k_water, h_ext, T_cool, T_air)
    P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
                  'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
                  'QWater', 415.9 * n / 5);
    [~, ~, h_bar_m] = hausenBC(L, P_hw);
    alpha = n * pi * D * L / (W*L);
    R_cond = (H/2) / k_plate;
    R_conv = 1 / (h_bar_m * alpha);
    R_series = R_cond + R_conv;
    R_bottom_air = 1 / h_ext;
    R_parallel = 1 / (1/R_series + 1/R_bottom_air);
    h_eff_upper = 1 / R_parallel;          % 连续值（Table R8 口径，不取整）
    num = Q_heat*H + h_eff_upper*T_cool + h_ext*Q_heat*H^2/(2*k_block) + ...
          h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
    den = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
    b_coef = num / den;
end
