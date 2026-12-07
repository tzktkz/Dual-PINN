function [net_L, net_U, q_history, metrics] = train_M2_inverse(...
    X, Y, Z, N, ...
    pipe_xc, W, L, H, D, n, tol, ...
    idx_int_L, idx_int_U, idx_pipe_L, idx_ext_L, idx_ext_U, ...
    idx_intf_all, idx_intf_minus, idx_intf_plus, ...
    X_extra_U, Y_extra_U, Z_extra_U, ...
    X_weak_U, Y_weak_U, Z_weak_U, T_weak_U, ...
    nx, ny, nz, ...
    k_plate, k_block, Q_heat, ...
    h_pipe_bar, h_ext, T_cool, T_air, ...
    T_center, T_half, ...
    T_pipe_pseudo, T_ext_pseudo, n_ext_orig, ...
    idx_pipe_anchor, P_hw, ...
    net_L0, net_U0, MEAS, h_eff_upper, theta_L, ...
    numEpochs, lr_q, case_tag, DELTA_CAL, N_STAGE_A, q_scan_grid, ...
    F_cal_090, F_cal_100)
% =========================================================================
% train_M2_inverse.m —— M2 反问题演示专用训练（train_PINN_v40_nosup_v2.m 的
% 最小修改副本；配点/特征/镜像/GPU 迁移等全部沿用生产代码）
% ★★★ 20261205 M2 反问题（热源强度辨识）★★★
%   与生产 train 的差异：
%   (1) 网络不从零初始化：net_L0/net_U0 为已训练快照（迁移/再标定场景）；
%   (2) 新增可学习标量 q_mult（初值 1.0 = 标称 500 W），独立 adam 状态、
%       独立学习率 lr_q，每步更新后夹在物理括号 [0.5, 1.6]（250–800 W）；
%   (3) T_intf_est/T_L_ref 不再由弱锚点给出（那是 FEM 来源），改由 1D 解析
%       模型在 loss 内部随 q_mult 即时计算（见 loss_M2_inverse.m 改动 1/2）；
%   (4) 权重：target 满权重从头用（微调，不用 super→target 斜坡）；
%       weak_U / pipe_data / outer_data 置零（无 FEM 标签），新增 lam.meas；
%   (5) 学习率：lr_max = 1e-4（微调比从零训练温和），warmup 100 epoch，
%       余弦到 1e-5；numEpochs 由入参给定；
%   (6) T_b 仿射系数 dTb_dq 预计算 + 仿射性/h 无关性数值自检打印；
%   (7) 快照文件名带 case_tag（★ 绝不覆盖生产 Snapshot_Epoch*.mat）；
%   (8) 记录 q_history / meas_history，metrics 增加 q_final。
%   (9) ★ v2：新增入参 DELTA_CAL（1D 锚点的标称偏差标定，约 16 K），
%       传入 loss 修正 T_intf_est 水平——无此标定时 q 在冷侧-only 测量下
%       反向漂移（首跑实测 q→0.69@q_true=1.2）。
%   (10) ★ v3：两阶段"先辨识、后精修"。v2 联合优化实测仍欠收敛
%       （q 冲到 1.055 后随网络 warmup 结束被抢拟合，滑回 0.978：
%       L_meas≈0.15 已低于噪声地板 σ²=0.25，q 的梯度信号消失，且
%       PDE 源/管道 Robin/T_L_ref 等物理项在冻结场附近把 q 拉回标称 1.0）。
%       Stage A-0：q 网格扫描（冻结快照网络、仅 L_meas，纯前向）取初值；
%       Stage A（1..N_STAGE_A）：冻结网络，lamA 仅 meas 非零，只更新 q；
%       Stage B（N_STAGE_A+1..numEpochs）：q 锁定，lam 满权重，只更新网络。
%       Stage A 中底面测点 z_norm=0 对 q 零梯度（天然无偏），管冠测点
%       经 T_base(q) 通道提供 ~35 K/单位 q 增益（vs σ=0.5 K），可辨识性强。
%       新增入参：N_STAGE_A、q_scan_grid（扫描网格向量）。
%   (11) ★ v4：两点调试标定（two-point commissioning calibration）。
%       v3 实测不对称：q̂120=1.2467(+3.9%) 但 q̂080=1.02（真值 0.8，+27.5%）。
%       联立两条扫描曲线解出根因=快照在管冠测点的系统性冷偏差
%       （≈3–4 K，与无锚韧带最大误差区同址）+ 增益失配 r≈1.76。
%       两者都是建模期可知量：用两个【已知】调试载荷（q=0.9/1.0，
%       由 run 端 FEM 供给 F_cal_090/F_cal_100，σ_cal=0.1 K 时均噪声）
%       对每个测点做仿射校正 T̂=a·p+b；测试载荷 0.8/1.2 均在标定区间
%       之外，属外推辨识。新增入参：F_cal_090、F_cal_100。
% =========================================================================

% ============ 清洗索引（与生产一致） ============
idx_int_L      = idx_int_L(idx_int_L >= 1 & idx_int_L == floor(idx_int_L));
idx_int_U      = idx_int_U(idx_int_U >= 1 & idx_int_U == floor(idx_int_U));
idx_pipe_L     = idx_pipe_L(idx_pipe_L >= 1 & idx_pipe_L == floor(idx_pipe_L));
idx_ext_L      = idx_ext_L(idx_ext_L >= 1 & idx_ext_L == floor(idx_ext_L));
idx_ext_U      = idx_ext_U(idx_ext_U >= 1 & idx_ext_U == floor(idx_ext_U));
idx_intf_all   = idx_intf_all(idx_intf_all >= 1 & idx_intf_all == floor(idx_intf_all));
idx_intf_minus = idx_intf_minus(idx_intf_minus >= 1 & idx_intf_minus == floor(idx_intf_minus));
idx_intf_plus  = idx_intf_plus(idx_intf_plus >= 1 & idx_intf_plus == floor(idx_intf_plus));
idx_pipe_anchor = idx_pipe_anchor(idx_pipe_anchor >= 1 & idx_pipe_anchor == floor(idx_pipe_anchor));

Q_nom_W = Q_heat * W * L * H;   % 标称总功率 [W]（打印用）

% ★ M2：起点参考（1D 解析在 q=1 标称下的界面温度；训练中由 loss 随 q 重算）
num0 = Q_heat*H + h_eff_upper*T_cool + h_ext*Q_heat*H^2/(2*k_block) + ...
       h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
den0 = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
T_intf_est0 = num0 / den0 - DELTA_CAL;                % ★ v2：δ_cal 标定
T_L_ref0 = T_cool + theta_L * (T_intf_est0 - T_cool);
fprintf('★ M2 反问题 [%s]: T_intf_1D(q=1)=%.2f K（δ_cal=%.2f 标定后 %.2f K）, θ_L=%.3f → T_L_ref(q=1)=%.2f K\n', ...
    case_tag, num0/den0, DELTA_CAL, T_intf_est0, theta_L, T_L_ref0);
fprintf('★ M2 反问题 [%s]: 初值 q_mult=1.0（Q=%.1f W），lr_q=%.1e，%d epoch（Stage A 辨识 %d + Stage B 精修 %d）\n', ...
    case_tag, Q_nom_W, lr_q, numEpochs, N_STAGE_A, numEpochs - N_STAGE_A);

feat_fn_L = @(x,y,z) build_features_lower(x, y, z, pipe_xc, W, L, H, D, n);
feat_fn_U = @(x,y,z) build_features_upper(x, y, z, W, L, H);

% ★ M2：网络初始化 = 已训练快照
net_L = net_L0;
net_U = net_U0;

% ============ 配点数据（与生产一致） ============
X_L  = X(idx_int_L);  Y_L  = Y(idx_int_L);  Z_L  = Z(idx_int_L);
X_eL = X(idx_ext_L);  Y_eL = Y(idx_ext_L);  Z_eL = Z(idx_ext_L);
X_p  = X(idx_pipe_L); Y_p  = Y(idx_pipe_L); Z_p  = Z(idx_pipe_L);
X_if = X(idx_intf_all); Y_if = Y(idx_intf_all); Z_if = Z(idx_intf_all);

XYZ_int_L = dlarray(feat_fn_L(X_L, Y_L, Z_L), 'CB');
k_int_L = dlarray(k_plate * ones(1, numel(idx_int_L)), 'CB');
Q_int_L = dlarray(zeros(1, numel(idx_int_L)), 'CB');

X_U_all = [X(idx_int_U), X_extra_U];
Y_U_all = [Y(idx_int_U), Y_extra_U];
Z_U_all = [Z(idx_int_U), Z_extra_U];
XYZ_int_U = dlarray(feat_fn_U(X_U_all, Y_U_all, Z_U_all), 'CB');
k_int_U = dlarray(k_block * ones(1, numel(X_U_all)), 'CB');
Q_int_U = dlarray(Q_heat * ones(1, numel(X_U_all)), 'CB');

XYZ_pipe_L = dlarray(feat_fn_L(X_p, Y_p, Z_p), 'CB');
n_pipe_L = dlarray([nx(idx_pipe_L); ny(idx_pipe_L); nz(idx_pipe_L)], 'CB');
k_pipe_L_v = dlarray(k_plate * ones(1, numel(idx_pipe_L)), 'CB');

% 管壁 Robin 的逐点 h(y)、T_b(y)（与生产一致）
[h_pipe_v, T_b_v] = hausenBC(Y_p + L/2, P_hw);
h_pipe_v_dl = dlarray(reshape(h_pipe_v, 1, []), 'CB');
T_b_v_dl    = dlarray(reshape(T_b_v,    1, []), 'CB');

% ★ M2：T_b 对载荷的仿射系数预计算 + 自检
%   h 与 QWater 无关（Hausen 相关式只含 Re/Pr/D/L——Re 由流量决定）；
%   T_b(y) 对 QWater 仿射（沿程能量平衡），用 ×1.1/×0.9 两点数值核实。
P_hw_q110 = P_hw;  P_hw_q110.QWater = 1.1 * P_hw.QWater;
P_hw_q090 = P_hw;  P_hw_q090.QWater = 0.9 * P_hw.QWater;
[h_p10, T_b_p10] = hausenBC(Y_p + L/2, P_hw_q110);
[h_m10, T_b_m10] = hausenBC(Y_p + L/2, P_hw_q090);
dTb_dq = (T_b_p10 - T_b_v) / 0.1;                    % 每单位 q_mult 的 T_b 增量 [K]
aff_err = max(abs(T_b_m10 - (T_b_v - 0.1*dTb_dq)));  % 仿射性残差（应 ~0）
h_drift = max(abs(h_p10 - h_pipe_v));                % h 漂移（应严格 0）
fprintf('★ M2 冷却通道自检: max|dT_b/dq|=%.3f K, 仿射残差(×0.9)=%.2e K, h 漂移=%.2e (应≈0)\n', ...
    max(abs(dTb_dq)), aff_err, h_drift);
dTb_dq_dl = dlarray(reshape(dTb_dq, 1, []), 'CB');

% L19 锚点特征（lam.pipe_data=0，仅保持签名/诊断连续）
XYZ_pipe_anchor = dlarray(feat_fn_L(X(idx_pipe_anchor), Y(idx_pipe_anchor), ...
                                    Z(idx_pipe_anchor)), 'CB');

XYZ_ext_L = dlarray(feat_fn_L(X_eL, Y_eL, Z_eL), 'CB');
n_ext_L = dlarray([nx(idx_ext_L); ny(idx_ext_L); nz(idx_ext_L)], 'CB');
k_ext_L_v = dlarray(k_plate * ones(1, numel(idx_ext_L)), 'CB');

XYZ_ext_U = dlarray(feat_fn_U(X(idx_ext_U), Y(idx_ext_U), Z(idx_ext_U)), 'CB');
n_ext_U = dlarray([nx(idx_ext_U); ny(idx_ext_U); nz(idx_ext_U)], 'CB');
k_ext_U_v = dlarray(k_block * ones(1, numel(idx_ext_U)), 'CB');

XYZ_intf_all_L = dlarray(feat_fn_L(X_if, Y_if, Z_if), 'CB');
XYZ_intf_all_U = dlarray(feat_fn_U(X_if, Y_if, Z_if), 'CB');
XYZ_intf_minus = dlarray(feat_fn_L(X(idx_intf_minus), Y(idx_intf_minus), Z(idx_intf_minus)), 'CB');
XYZ_intf_plus  = dlarray(feat_fn_U(X(idx_intf_plus), Y(idx_intf_plus), Z(idx_intf_plus)), 'CB');
XYZ_upper_internal = dlarray(feat_fn_U(X(idx_int_U), Y(idx_int_U), Z(idx_int_U)), 'CB');
XYZ_weak_U = dlarray(feat_fn_U(X_weak_U, Y_weak_U, Z_weak_U), 'CB');
T_weak_U_dl = dlarray(reshape(T_weak_U, 1, []), 'CB');

% ★ M2：稀疏测量（全部在下板：管冠 + 底面 → 下板网络特征）
XYZ_meas  = dlarray(feat_fn_L(MEAS.X, MEAS.Y, MEAS.Z), 'CB');
T_meas_dl = dlarray(reshape(MEAS.T, 1, []), 'CB');
fprintf('★ M2 测量点 [%s]: %d 个（管冠 %d + 底面 %d），σ=%.2f K\n', ...
    case_tag, numel(MEAS.T), MEAS.n_pipe_meas, MEAS.n_bot_meas, MEAS.sigma);

tau_pipe = [zeros(1, numel(idx_pipe_L)); ones(1, numel(idx_pipe_L)); zeros(1, numel(idx_pipe_L))];
tau_pipe = dlarray(tau_pipe, 'CB');
tau_ext_L = compute_tangent(n_ext_L);
tau_ext_U = compute_tangent(n_ext_U);

T_pipe_pseudo_dl = dlarray(reshape(T_pipe_pseudo, 1, []), 'CB');
T_ext_pseudo_dl  = dlarray(reshape(T_ext_pseudo,  1, []), 'CB');

% ============ 镜像点特征（仅 x 镜像，与生产一致） ============
XYZ_int_L_mX = dlarray(feat_fn_L(W - X_L, Y_L, Z_L), 'CB');
XYZ_ext_L_mX = dlarray(feat_fn_L(W - X_eL, Y_eL, Z_eL), 'CB');
XYZ_pipe_L_mX = dlarray(feat_fn_L(W - X_p, Y_p, Z_p), 'CB');
XYZ_intf_L_mX = dlarray(feat_fn_L(W - X_if, Y_if, Z_if), 'CB');
XYZ_int_U_mX = dlarray(feat_fn_U(W - X_U_all, Y_U_all, Z_U_all), 'CB');
XYZ_ext_U_mX = dlarray(feat_fn_U(W - X(idx_ext_U), Y(idx_ext_U), Z(idx_ext_U)), 'CB');

% ★ M2：可学习标量 q_mult
q_mult = dlarray(1.0);

if canUseGPU
    fprintf('使用 GPU 加速...\n');
    vars = {'XYZ_int_L','k_int_L','Q_int_L','XYZ_int_U','k_int_U','Q_int_U', ...
            'XYZ_pipe_L','n_pipe_L','k_pipe_L_v','tau_pipe', ...
            'h_pipe_v_dl','T_b_v_dl','XYZ_pipe_anchor', ...
            'XYZ_ext_L','n_ext_L','k_ext_L_v','tau_ext_L', ...
            'XYZ_ext_U','n_ext_U','k_ext_U_v','tau_ext_U', ...
            'XYZ_intf_all_L','XYZ_intf_all_U','XYZ_intf_minus','XYZ_intf_plus', ...
            'XYZ_upper_internal','XYZ_weak_U','T_weak_U_dl', ...
            'XYZ_int_L_mX','XYZ_ext_L_mX', ...
            'XYZ_pipe_L_mX','XYZ_intf_L_mX', ...
            'XYZ_int_U_mX','XYZ_ext_U_mX', ...
            'T_pipe_pseudo_dl','T_ext_pseudo_dl', ...
            'dTb_dq_dl','XYZ_meas','T_meas_dl'};        % ★ M2 新增三个
    for i = 1:length(vars)
        eval(sprintf('%s = gpuArray(%s);', vars{i}, vars{i}));
    end
    q_mult = gpuArray(q_mult);
end

% ============ 权重配置（★ M2：满权重微调 + 稀疏测量；无 FEM 标签） ============
target = struct();
target.pde_L        = 3.0;
target.pipe_L       = 1000.0;
target.outer_L      = 2000.0;
target.monotonic    = 2.0;
target.temp_lb      = 200.0;
target.intf         = 100.0;
target.network_cons = 100.0;
target.pde_U        = 0.01;
target.outer_U      = 50.0;
target.upper_unif   = 40.0;
target.weak_U       = 0.0;      % ★ M2：无 FEM 弱锚点
target.grad_pen     = 1e-3;
target.sym          = 200.0;
target.guide_U      = 20.0;
target.tL_ref       = 30000.0;
target.res_L        = 3.0;
target.outer_temp_L = 3000.0;
target.int_temp_L   = 1000.0;
target.pipe_data    = 0.0;      % ★ M2：无 FEM 管壁伪标签
target.outer_data   = 0.0;      % ★ M2：无 FEM 外边界伪标签
target.meas         = 5000.0;   % ★ M2：32 个稀疏测量（与生产 outer_data 同量级）

lam = target;   % ★ M2：微调直接用满权重，不用 super→target 斜坡

lr_max = 1e-4;  lr_min = 1e-5;  lr_warmup_epochs = 100;   % ★ M2：微调学习率

% ============ ★ v3 Stage A-0：q 网格扫描（冻结快照网络、仅 L_meas） ============
% lamA：除 meas 外全部置零——冻结场下 PDE 源/Robin/T_L_ref 等项对 q 的梯度
% 会把 q 拉回标称 1.0（v2 联合优化失败根因之二），Stage A 必须屏蔽。
lamA = lam;
fnsA = fieldnames(lamA);
for k = 1:numel(fnsA)
    if ~strcmp(fnsA{k}, 'meas'), lamA.(fnsA{k}) = 0.0; end
end

% ============ ★ v4：两点调试标定——计算测点仿射系数 (a_i, b_i) ============
% 先用恒等校正（a=1,b=0）取冻结快照在 q=0.9/1.0 下的原始测点预测，
% 再与调试读数 F_cal 配准；Δp≈0 的测点（底面，z_norm=0）退化为纯偏置。
n_m = size(XYZ_meas, 2);
a_id = dlarray(ones(1, n_m), 'CB');   b_id = dlarray(zeros(1, n_m), 'CB');
if canUseGPU, a_id = gpuArray(a_id);  b_id = gpuArray(b_id); end
p_cal = zeros(2, n_m);
for icc = 1:2
    if icc == 1, q_c = 0.9; else, q_c = 1.0; end
    q_cc = dlarray(q_c);
    if canUseGPU, q_cc = gpuArray(q_cc); end
    [~,~,~,~, dC] = dlfeval(@loss_M2_inverse, ...
        net_L, net_U, ...
        XYZ_int_L, k_int_L, Q_int_L, ...
        XYZ_int_U, k_int_U, Q_int_U, ...
        XYZ_pipe_L, n_pipe_L, k_pipe_L_v, tau_pipe, ...
        h_pipe_v_dl, T_b_v_dl, XYZ_pipe_anchor, ...
        XYZ_ext_L, n_ext_L, k_ext_L_v, tau_ext_L, ...
        XYZ_ext_U, n_ext_U, k_ext_U_v, tau_ext_U, ...
        XYZ_intf_all_L, XYZ_intf_all_U, XYZ_intf_minus, XYZ_intf_plus, ...
        XYZ_upper_internal, ...
        XYZ_weak_U, T_weak_U_dl, ...
        h_ext, T_cool, T_air, ...
        k_plate, k_block, Q_heat, W, L, H, ...
        T_center, T_half, lamA, T_L_ref0, D, ...
        XYZ_int_L_mX, ...
        XYZ_ext_L_mX, ...
        XYZ_pipe_L_mX, ...
        XYZ_intf_L_mX, ...
        XYZ_int_U_mX, ...
        XYZ_ext_U_mX, ...
        T_pipe_pseudo_dl, T_ext_pseudo_dl, n_ext_orig, ...
        q_cc, dTb_dq_dl, XYZ_meas, T_meas_dl, h_eff_upper, theta_L, DELTA_CAL, ...
        a_id, b_id);
    p_cal(icc,:) = dC.T_meas_pred_raw;
end
F090 = F_cal_090(:).';   F100 = F_cal_100(:).';
dp_cal = p_cal(2,:) - p_cal(1,:);
a_cal = ones(1, n_m);   b_cal = zeros(1, n_m);
idx_lin = abs(dp_cal) > 1e-3;                    % 管冠点：仿射（水平+增益）校正
a_cal(idx_lin) = (F100(idx_lin) - F090(idx_lin)) ./ dp_cal(idx_lin);
b_cal(idx_lin) = F100(idx_lin) - a_cal(idx_lin) .* p_cal(2,idx_lin);
idx_off = ~idx_lin;                              % 底面点：纯偏置校正
b_cal(idx_off) = F100(idx_off) - p_cal(2,idx_off);
fprintf(['★ M2 [%s] 两点调试标定: 仿射点 %d/%d（a: mean=%.3f range %.2f–%.2f）, ' ...
         '偏置点 %d（b: mean=%.2f K）\n'], ...
    case_tag, nnz(idx_lin), n_m, mean(a_cal(idx_lin)), min(a_cal(idx_lin)), ...
    max(a_cal(idx_lin)), nnz(idx_off), mean(b_cal(idx_off)));
a_cal_dl = dlarray(a_cal, 'CB');   b_cal_dl = dlarray(b_cal, 'CB');
if canUseGPU, a_cal_dl = gpuArray(a_cal_dl);  b_cal_dl = gpuArray(b_cal_dl); end

fprintf('★ M2 [%s] Stage A-0：q 扫描 %d 点（%.2f:%.2f:%.2f，冻结网络，仅 L_meas）\n', ...
    case_tag, numel(q_scan_grid), q_scan_grid(1), q_scan_grid(2)-q_scan_grid(1), q_scan_grid(end));
Lscan = zeros(1, numel(q_scan_grid));
for is = 1:numel(q_scan_grid)
    q_try = dlarray(q_scan_grid(is));
    if canUseGPU, q_try = gpuArray(q_try); end
    [~,~,~,~, dA] = dlfeval(@loss_M2_inverse, ...
        net_L, net_U, ...
        XYZ_int_L, k_int_L, Q_int_L, ...
        XYZ_int_U, k_int_U, Q_int_U, ...
        XYZ_pipe_L, n_pipe_L, k_pipe_L_v, tau_pipe, ...
        h_pipe_v_dl, T_b_v_dl, XYZ_pipe_anchor, ...
        XYZ_ext_L, n_ext_L, k_ext_L_v, tau_ext_L, ...
        XYZ_ext_U, n_ext_U, k_ext_U_v, tau_ext_U, ...
        XYZ_intf_all_L, XYZ_intf_all_U, XYZ_intf_minus, XYZ_intf_plus, ...
        XYZ_upper_internal, ...
        XYZ_weak_U, T_weak_U_dl, ...
        h_ext, T_cool, T_air, ...
        k_plate, k_block, Q_heat, W, L, H, ...
        T_center, T_half, lamA, T_L_ref0, D, ...
        XYZ_int_L_mX, ...
        XYZ_ext_L_mX, ...
        XYZ_pipe_L_mX, ...
        XYZ_intf_L_mX, ...
        XYZ_int_U_mX, ...
        XYZ_ext_U_mX, ...
        T_pipe_pseudo_dl, T_ext_pseudo_dl, n_ext_orig, ...
        q_try, dTb_dq_dl, XYZ_meas, T_meas_dl, h_eff_upper, theta_L, DELTA_CAL, ...
        a_cal_dl, b_cal_dl);
    Lscan(is) = double(dA.L_meas);
    fprintf('   q=%.2f → L_meas=%.4e\n', q_scan_grid(is), Lscan(is));
end
[~, imin] = min(Lscan);
q_mult = dlarray(q_scan_grid(imin));   % ★ 扫描最小值作为 Stage A 初值
if canUseGPU, q_mult = gpuArray(q_mult); end
fprintf('★ 扫描最小值: q=%.2f（L_meas=%.4e）→ 以此为 Stage A 初值\n', ...
    q_scan_grid(imin), Lscan(imin));

avgG_L = []; avgG2_L = []; avgG_U = []; avgG2_U = [];
avgQ = []; avgQ2_Q = [];
q_stageA = NaN;                     % ★ v3：Stage A 收官时赋值
CurrentBestLoss = 1e6;
loss_history            = zeros(1, numEpochs);
loss_normalized_history = zeros(1, numEpochs);
loss_phys_history       = zeros(1, numEpochs);
q_history               = zeros(1, numEpochs);   % ★ M2
meas_history            = zeros(1, numEpochs);   % ★ M2

sym_history   = zeros(1, numEpochs);
intf_history  = zeros(1, numEpochs);
tl_history    = zeros(1, numEpochs);
piped_history = zeros(1, numEpochs);
outd_history  = zeros(1, numEpochs);

if canUseGPU, wait(gpuDevice); end
t_train = tic;

for epoch = 1:numEpochs
    isStageA = (epoch <= N_STAGE_A);              % ★ v3：Stage A 冻网辨识 q
    if mod(epoch-1, 500) == 0, rng(42 + epoch); end
    if isStageA
        lr = lr_q;                                % 打印占位（网络不更新）
    else
        epB = epoch - N_STAGE_A;                  % Stage B 内计 epoch
        nB  = numEpochs - N_STAGE_A;
        if epB < lr_warmup_epochs
            lr = lr_max * epB / lr_warmup_epochs;
        else
            progress = (epB - lr_warmup_epochs) / (nB - lr_warmup_epochs);
            lr = lr_min + (lr_max - lr_min) * 0.5 * (1 + cos(pi * progress));
        end
    end
    if isStageA, lam_eff = lamA; else, lam_eff = lam; end   % ★ v3

    [loss, grad_L, grad_U, grad_q, diag] = dlfeval(@loss_M2_inverse, ...
        net_L, net_U, ...
        XYZ_int_L, k_int_L, Q_int_L, ...
        XYZ_int_U, k_int_U, Q_int_U, ...
        XYZ_pipe_L, n_pipe_L, k_pipe_L_v, tau_pipe, ...
        h_pipe_v_dl, T_b_v_dl, XYZ_pipe_anchor, ...
        XYZ_ext_L, n_ext_L, k_ext_L_v, tau_ext_L, ...
        XYZ_ext_U, n_ext_U, k_ext_U_v, tau_ext_U, ...
        XYZ_intf_all_L, XYZ_intf_all_U, XYZ_intf_minus, XYZ_intf_plus, ...
        XYZ_upper_internal, ...
        XYZ_weak_U, T_weak_U_dl, ...
        h_ext, T_cool, T_air, ...
        k_plate, k_block, Q_heat, W, L, H, ...
        T_center, T_half, lam_eff, T_L_ref0, D, ...
        XYZ_int_L_mX, ...
        XYZ_ext_L_mX, ...
        XYZ_pipe_L_mX, ...
        XYZ_intf_L_mX, ...
        XYZ_int_U_mX, ...
        XYZ_ext_U_mX, ...
        T_pipe_pseudo_dl, T_ext_pseudo_dl, n_ext_orig, ...
        q_mult, dTb_dq_dl, XYZ_meas, T_meas_dl, h_eff_upper, theta_L, DELTA_CAL, ...
        a_cal_dl, b_cal_dl);   % ★ M2 尾参（v4 追加测点标定系数）

    loss_val = double(extractdata(loss));
    loss_history(epoch) = loss_val;
    loss_normalized_history(epoch) = loss_val / lam.tL_ref;
    q_history(epoch)   = diag.q_mult;      % ★ M2
    meas_history(epoch) = diag.L_meas;     % ★ M2

    loss_phys_val = lam_eff.pde_L * diag.L_pde_L + lam_eff.pde_U * diag.L_pde_U + ...
                    lam_eff.pipe_L * diag.L_pipe_L + lam_eff.outer_L * diag.L_outer_L + ...
                    lam_eff.outer_U * diag.L_outer_U + lam_eff.intf * diag.L_intf + ...
                    lam_eff.upper_unif * diag.L_upvar + lam_eff.network_cons * diag.L_tc + ...
                    lam_eff.grad_pen * diag.L_grad_pen + lam_eff.monotonic * diag.L_mono + ...
                    lam_eff.temp_lb * diag.L_tlb + lam_eff.sym * diag.L_sym + ...
                    lam_eff.guide_U * diag.L_guide_U + lam_eff.weak_U * diag.L_weak + ...
                    lam_eff.res_L * diag.L_res_L + lam_eff.outer_temp_L * diag.L_outer_temp_L + ...
                    lam_eff.int_temp_L * diag.L_int_temp_L + ...
                    lam_eff.pipe_data * diag.L_pipe_data + ...
                    lam_eff.outer_data * diag.L_outer_data + ...
                    lam_eff.meas * diag.L_meas;                  % ★ M2
    loss_phys_history(epoch) = loss_phys_val;

    sym_history(epoch)   = diag.L_sym;
    intf_history(epoch)  = diag.L_intf;
    tl_history(epoch)    = diag.T_mean_L;
    piped_history(epoch) = diag.L_pipe_data;
    outd_history(epoch)  = diag.L_outer_data;

    if loss_val < CurrentBestLoss, CurrentBestLoss = loss_val; end

    grad_L_ok = grad_is_finite(grad_L);
    grad_U_ok = grad_is_finite(grad_U);
    grad_q_ok = isfinite(double(extractdata(grad_q)));       % ★ M2
    loss_ok = isfinite(loss_val);

    if grad_L_ok && grad_U_ok && grad_q_ok && loss_ok
        if isStageA
            % ★ v3 Stage A：冻结网络，仅用 L_meas 更新 q
            [q_mult, avgQ, avgQ2_Q] = adamupdate(q_mult, grad_q, avgQ, avgQ2_Q, epoch, lr_q);
            % 物理括号：q_mult ∈ [0.5, 1.6]（250–800 W）
            q_mult = dlarray(min(max(double(extractdata(q_mult)), 0.5), 1.6));
            if canUseGPU, q_mult = gpuArray(q_mult); end
        else
            % ★ v3 Stage B：q 锁定在 Stage A 结果，仅精修网络
            [net_L, avgG_L, avgG2_L] = adamupdate(net_L, grad_L, avgG_L, avgG2_L, epoch - N_STAGE_A, lr);
            [net_U, avgG_U, avgG2_U] = adamupdate(net_U, grad_U, avgG_U, avgG2_U, epoch - N_STAGE_A, lr);
        end
    else
        fprintf('⚠️ Ep%d 跳过更新: loss=%.3e\n', epoch, loss_val);
        avgG_L = []; avgG2_L = []; avgG_U = []; avgG2_U = []; avgQ = []; avgQ2_Q = [];
    end

    if epoch == N_STAGE_A   % ★ v3：Stage A 收官，锁定 q
        q_stageA = double(extractdata(q_mult));
        fprintf(['\n★★ Stage A 完成 [%s]: q 锁定为 %.4f（Q̂=%.1f W），T_intf_1D=%.2f K，' ...
                 '进入 Stage B（网络精修，q 不再更新） ★★\n\n'], ...
            case_tag, q_stageA, q_stageA * Q_nom_W, diag.T_intf_est);
    end

    if epoch == 1
        fprintf('\n===== Ep1 详细损失 [%s] =====\n', case_tag);
        fn = fieldnames(diag);
        for k = 1:numel(fn)
            vv = double(diag.(fn{k}));
            flag = '';
            if any(isnan(vv)), flag = '  ← NaN!'; end
            if any(isinf(vv)), flag = [flag '  ← Inf!']; end
            if numel(vv) > 1   % ★ v4：向量诊断量只报摘要（T_meas_pred_raw 等）
                fprintf('  %-14s = [%d 元向量, mean=%.4e]%s\n', fn{k}, numel(vv), mean(vv), flag);
            else
                fprintf('  %-14s = %.4e%s\n', fn{k}, vv, flag);
            end
        end
        fprintf('================================\n\n');
    end

    if mod(epoch, 50) == 0     % ★ M2：每 50 epoch 报 q 收敛轨迹（生产为 100）
        if isStageA, stage_tag = 'A'; else, stage_tag = 'B'; end   % ★ v3
        fprintf(['Ep%s %4d | LR=%.2e | Loss=%.4e | L_meas=%.3e | ' ...
                 'q=%.4f (Q=%.1f W) | T_intf_1D=%.2f | PDE_L=%.3e | Pipe=%.3e | ' ...
                 'Intf=%.3e | TL=%.2f | TU=%.2f\n'], ...
            stage_tag, epoch, lr, loss_val, diag.L_meas, ...
            diag.q_mult, diag.q_mult * Q_nom_W, diag.T_intf_est, ...
            diag.L_pde_L, diag.L_pipe_L, diag.L_intf, diag.T_mean_L, diag.T_mean_U);
    end

    if mod(epoch, 500) == 0
        snapshot = struct();
        snapshot.epoch = epoch;
        snapshot.net_L = net_L;
        snapshot.net_U = net_U;
        snapshot.loss_history = loss_history(1:epoch);
        snapshot.q_history = q_history(1:epoch);            % ★ M2
        snapshot.q_mult  = double(extractdata(q_mult));     % ★ M2
        snapshot.diag = diag;
        snapshot.lam = lam;
        snapshot.lr = lr;
        snapname = sprintf('Snapshot_M2INV_%s_Epoch%04d.mat', case_tag, epoch);  % ★ 不覆盖生产快照
        save(snapname, 'snapshot');
        fprintf('  → 已保存 %s\n', snapname);
    end
end

if canUseGPU, wait(gpuDevice); end
t_train = toc(t_train);
fprintf('\n★ [%s] 微调耗时: %.1f s = %.1f min（%d epoch = A:%d + B:%d，%.3f s/epoch）\n', ...
    case_tag, t_train, t_train/60, numEpochs, N_STAGE_A, numEpochs - N_STAGE_A, t_train/numEpochs);
fprintf('★ [%s] 反演结果: q_mult = %.4f → Q̂ = %.1f W（Stage A 锁定值 %.4f，初值 1.0 / %.1f W）\n\n', ...
    case_tag, q_history(end), q_history(end) * Q_nom_W, q_stageA, Q_nom_W);

% ============ metrics ============
metrics = struct();
metrics.loss_history            = loss_history;
metrics.loss_normalized_history = loss_normalized_history;
metrics.loss_phys_history       = loss_phys_history;
metrics.best_loss               = CurrentBestLoss;
metrics.q_history               = q_history;               % ★ M2
metrics.meas_history            = meas_history;            % ★ M2
metrics.q_final                 = q_history(end);          % ★ M2
metrics.q_stageA                = q_stageA;                % ★ v3
metrics.q_scan_grid             = q_scan_grid;             % ★ v3（答复信可辨识性曲线）
metrics.q_scan_Lmeas            = Lscan;                   % ★ v3
metrics.N_STAGE_A               = N_STAGE_A;               % ★ v3
metrics.a_cal                   = a_cal;                   % ★ v4 测点仿射校正
metrics.b_cal                   = b_cal;                   % ★ v4
metrics.F_cal_090               = F_cal_090;               % ★ v4 调试读数
metrics.F_cal_100               = F_cal_100;               % ★ v4
metrics.T_L_ref0                = T_L_ref0;
metrics.sym_history   = sym_history;
metrics.intf_history  = intf_history;
metrics.tl_history    = tl_history;
metrics.train_time_sec        = t_train;
metrics.train_time_per_epoch  = t_train/numEpochs;

end

% ===== 内部函数（与生产 train 一致） =====
function ok = grad_is_finite(g)
    ok = true;  visit(g);
    function visit(x)
        if ~ok, return; end
        if isempty(x), return; end
        if istable(x)
            for r = 1:height(x)
                for c = 1:width(x)
                    visit(x{r, c});
                end
            end
        elseif isa(x, 'dlarray')
            v = extractdata(x);
            if ~all(isfinite(v(:))), ok = false; end
        elseif iscell(x)
            for k = 1:numel(x), visit(x{k}); end
        elseif isstruct(x)
            fns = fieldnames(x);
            for k = 1:numel(fns), visit(x.(fns{k})); end
        elseif isnumeric(x) || islogical(x)
            if ~all(isfinite(x(:))), ok = false; end
        end
    end
end

function tau = compute_tangent(n)
    n_val = extractdata(n);
    tau = zeros(size(n_val));
    for i = 1:size(n_val,2)
        ni = n_val(:,i);
        if abs(ni(3)) < 0.9
            t = cross(ni, [0;0;1]);
        else
            t = cross(ni, [1;0;0]);
        end
        t = t / norm(t);
        tau(:,i) = t;
    end
    tau = dlarray(tau, 'CB');
end
