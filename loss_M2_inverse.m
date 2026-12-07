function [loss, grad_L, grad_U, grad_q, diag] = loss_M2_inverse(...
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
    T_center, T_half, lam, T_L_ref_unused, D, ...
    XYZ_int_L_mX, ...
    XYZ_ext_L_mX, ...
    XYZ_pipe_L_mX, ...
    XYZ_intf_L_mX, ...
    XYZ_int_U_mX, ...
    XYZ_ext_U_mX, ...
    T_pipe_pseudo_dl, T_ext_pseudo_dl, n_ext_orig, ...
    q_mult, dTb_dq_dl, XYZ_meas, T_meas_dl, h_eff_upper, theta_L, DELTA_CAL, ...
    a_cal_dl, b_cal_dl)
% =========================================================================
% loss_M2_inverse.m —— M2 反问题演示专用损失（loss_nosup_v2.m 的最小修改副本）
% ★★★ 20261205 M2 反问题（热源强度辨识）★★★
%   场景：板在未知载荷 q_true·500 W 下运行；没有任何 FEM 标签
%        （weak_U / pipe_data / outer_data 权重全部置零），只有 32 个稀疏
%        “热电偶”测量（管冠 20 + 底面 12，全部在下板，含 σ=0.5 K 噪声）。
%   未知量：q_mult（dlarray 标量，Q_heat 的倍率），随网络一起 adam 更新。
%
%   相对 loss_nosup_v2 的改动（逐条对应，训练脚本 train_M2_inverse.m 同步）：
%   (1) T_intf_est：不再取弱锚点均值（生产代码第 45 行，那是 FEM 来源），
%       改由 1D 解析模型在当前 q_mult 下即时计算——b_coef 对 Q 仿射，
%       保持 dlarray 使梯度 ∂L/∂q_mult 可流（不再 double(extractdata())）；
%   (2) T_L_ref：随 q_mult 每步重算（T_cool + θ_L·(T_intf_est−T_cool)），
%       入参 T_L_ref_unused 仅占位保持签名对齐；
%   (3) T_base 系列：改为显式 dlarray 运算（常数 × dlarray 标量），
%       保证 q_mult → T_intf_est → T_base → T_pred 的梯度链不断；
%   (4) 上板 PDE 源项：Q_eff = q_mult·Q_int_U（q_mult 直接进入物理残差，
%       上板场的曲率直接约束 q）；
%   (5) 管壁 Robin 的 T_b：T_b(y;q) = T_b(y;1) + (q_mult−1)·dTb_dq(y)，
%       dTb_dq 由 train_M2_inverse 用 hausenBC 在 ×1.1/×1.0 两点预计算
%       （仿射性在 train 中数值自检）；h(y) 与 QWater 无关，保持不变；
%   (6) 新增 L_meas：32 个稀疏测量点的数据项（权重 lam.meas）；
%   (7) 新增输出 grad_q = dlgradient(loss, q_mult)；
%       diag 增加 L_meas / q_mult / T_intf_est 三个记录量。
%   (8) ★ v2 修复（首跑 q 反向漂移的诊断结论）：1D 锚点必须带标称偏差
%       标定 δ_cal（= b_coef(q=1) − 训练标定界面温度，约 16 K，即手稿
%       §3.7 的 δ 校正机制；建模期已知量，不用 Q_true 信息）。无标定时
%       冷侧-only 测量下 q 不可辨识：1D 水平偏差 +16 K ≈ +130 W 的等效
%       载荷，优化器会向【降低】q 的方向拟合冷侧数据（q→0.69 而非 1.2）。
%   其余所有物理项、权重结构、归一化与 loss_nosup_v2 逐行一致。
% =========================================================================

EPS_SQ = 1e-12;
sx = 2/W;  sy = 2/L;  sz = 1/H;
denom = T_air - T_cool;
clamp_fn = @(x) 2.0 * tanh(x / 2.0);

% ============================================================
% 物理基线（★ M2：T_intf_est 由 1D 解析模型在当前 q_mult 下给出，可微）
%   b_coef(q) = num(q)/den，num 对 Q 仿射 → T_intf_est 对 q_mult 仿射
% ============================================================
coef_scale_L = 0.40;
coef_scale_U = 0.10;   % ★ 与 loss_nosup_v2 / predict_T_U 一致
theta_contact = 0.80;

Q_eff_vol = q_mult * Q_heat;                          % 当前估计的体热源 [W/m³]
num_1d = Q_eff_vol*H + h_eff_upper*T_cool + ...
         h_ext*Q_eff_vol*H^2/(2*k_block) + ...
         h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
den_1d = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
T_intf_est = num_1d / den_1d - DELTA_CAL;             % dlarray 标量（随 q_mult 可微；★ v2：δ_cal 标定）

T_intf_L_eff = T_cool + theta_contact * (T_intf_est - T_cool);
T_L_ref = T_cool + theta_L * (T_intf_est - T_cool);   % ★ M2：随 q_mult 跟踪

z_n_L_all  = extractdata(XYZ_int_L(3,:));
z_min_L    = double(min(z_n_L_all(:)));
z_max_L    = double(max(z_n_L_all(:)));
z_span     = max(z_max_L - z_min_L, 1e-6);

z_norm = @(z_n) max(0, min(1, (z_n - z_min_L) / z_span));

z_n_L    = extractdata(XYZ_int_L(3,:));
z_n_pipe = extractdata(XYZ_pipe_L(3,:));
z_n_eL   = extractdata(XYZ_ext_L(3,:));
z_n_if   = extractdata(XYZ_intf_all_L(3,:));
z_n_im   = extractdata(XYZ_intf_minus(3,:));
z_n_anchor = extractdata(XYZ_pipe_anchor(3,:));

% ★ M2：T_base 用显式 dlarray 运算（常数向量为普通 dlarray，标量为可微量），
%   梯度链 q_mult → T_intf_est → T_intf_L_eff → T_base 保持连通
T_base_L    = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_L),    'CB');
T_pipe_base = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_pipe), 'CB');
T_eL_base   = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_eL),   'CB');
T_ifL_base  = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_if),   'CB');
T_im_base   = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_im),   'CB');
T_anchor_base = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_anchor), 'CB');

T_base_U_int  = T_intf_est .* dlarray(ones(1, size(XYZ_int_U, 2)),          'CB');
T_base_U_ext  = T_intf_est .* dlarray(ones(1, size(XYZ_ext_U, 2)),          'CB');
T_base_U_ui   = T_intf_est .* dlarray(ones(1, size(XYZ_upper_internal, 2)), 'CB');
T_base_U_plus = T_intf_est .* dlarray(ones(1, size(XYZ_intf_plus, 2)),      'CB');
T_base_U_all  = T_intf_est .* dlarray(ones(1, size(XYZ_intf_all_U, 2)),     'CB');

% ★ M2：管壁 Robin 的水温随 q_mult 仿射修正（h(y) 与 QWater 无关，不变）
T_b_eff = T_b_v_dl + (q_mult - 1) .* dTb_dq_dl;

% ============================================================
% 前向
% ============================================================
T_int_L = T_base_L  + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_int_L));
T_int_U = T_base_U_int + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_int_U));
T_pipe_L = T_pipe_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_L));
T_anchor_pred = T_anchor_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_anchor));
T_ext_L  = T_eL_base   + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_ext_L));
T_ext_U  = T_base_U_ext + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_ext_U));
T_upper_int = T_base_U_ui + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_upper_internal));
T_intf_L = T_ifL_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_intf_all_L));
T_intf_U = T_base_U_all + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_intf_all_U));
T_intf_minus = T_im_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_intf_minus));
T_intf_plus  = T_base_U_plus + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_intf_plus));

% ============================================================
% 残差惩罚
% ============================================================
r_L = clamp_fn(forward(net_L, XYZ_int_L));
sdf_n_L = XYZ_int_L(6,:);
z_n_res = XYZ_int_L(3,:);
w_sdf = 0.05 + 2.95 * (1 - exp(-(sdf_n_L.^2)/0.1));
w_z   = 1 + 2 * exp(-((z_n_res - z_min_L).^2) / 0.01);
w_res_L = w_sdf .* w_z;

r_mean_expected = (T_L_ref - mean(T_base_L)) / (T_half * coef_scale_L);
r_residual = r_L - r_mean_expected;    % 只惩罚围绕期望均值的波动
L_res_L = sqrt(mean(w_res_L .* r_residual.^2) + EPS_SQ);

% ============================================================
% 下板 PDE
% ============================================================
gL = dlgradient(sum(T_int_L), XYZ_int_L, EnableHigherDerivatives=true);
T_x = sx * gL(1,:);  T_y = sy * gL(2,:);  T_z = sz * gL(3,:);
Txx = sx * dlgradient(sum(T_x), XYZ_int_L, EnableHigherDerivatives=true);
Tyy = sy * dlgradient(sum(T_y), XYZ_int_L, EnableHigherDerivatives=true);
Tzz = sz * dlgradient(sum(T_z), XYZ_int_L, EnableHigherDerivatives=true);
Txx = Txx(1,:); Tyy = Tyy(1,:); Tzz = Tzz(1,:);
lap = Txx + Tyy + Tzz;
pde_L = (-k_int_L .* lap + Q_int_L) / Q_heat;
L_pde_L = sqrt(mean(pde_L.^2) + EPS_SQ);

% ============================================================
% 上板 PDE（★ M2：源项随 q_mult —— 场曲率直接约束未知热源）
% ============================================================
gU = dlgradient(sum(T_int_U), XYZ_int_U, EnableHigherDerivatives=true);
TxU = sx * gU(1,:);  TyU = sy * gU(2,:);  TzU = sz * gU(3,:);
TxxU = sx * dlgradient(sum(TxU), XYZ_int_U, EnableHigherDerivatives=true);
TyyU = sy * dlgradient(sum(TyU), XYZ_int_U, EnableHigherDerivatives=true);
TzzU = sz * dlgradient(sum(TzU), XYZ_int_U, EnableHigherDerivatives=true);
TxxU = TxxU(1,:); TyyU = TyyU(1,:); TzzU = TzzU(1,:);
lapU = TxxU + TyyU + TzzU;
pde_U = (-k_int_U .* lapU + q_mult .* Q_int_U) / Q_heat;   % ★ q_mult·Q_heat 源项
L_pde_U = sqrt(mean(pde_U.^2) + EPS_SQ);

% ============================================================
% 管壁 Robin（逐点 h(y)，★ M2：T_b 随 q_mult 仿射修正）
%   物理式: -k·dT/dn = h(y)·(T - T_b(y;q))
% ============================================================
gP = dlgradient(sum(T_pipe_L), XYZ_pipe_L, EnableHigherDerivatives=true);
Tx_p = sx * gP(1,:);  Ty_p = sy * gP(2,:);  Tz_p = sz * gP(3,:);
Tn_p = n_pipe_L(1,:).*Tx_p + n_pipe_L(2,:).*Ty_p + n_pipe_L(3,:).*Tz_p;
res_p = -k_pipe_L_v .* Tn_p - h_pipe_v_dl .* (T_pipe_L - T_b_eff);
L_pipe_L = sqrt(mean((res_p ./ (h_pipe_v_dl * denom)).^2) + EPS_SQ);

% ============================================================
% 外边界 L
% ============================================================
gEL = dlgradient(sum(T_ext_L), XYZ_ext_L, EnableHigherDerivatives=true);
Tx_eL = sx * gEL(1,:);  Ty_eL = sy * gEL(2,:);  Tz_eL = sz * gEL(3,:);
Tn_eL = n_ext_L(1,:).*Tx_eL + n_ext_L(2,:).*Ty_eL + n_ext_L(3,:).*Tz_eL;
res_eL = -k_ext_L_v .* Tn_eL - h_ext * (T_ext_L - T_air);
L_outer_L = sqrt(mean((res_eL / (h_ext * denom)).^2) + EPS_SQ);

sdf_ext_L = XYZ_ext_L(6,:);
w_ot = 1 - 0.9 * exp(-(sdf_ext_L.^2) / 0.1);
L_outer_temp_L = sqrt(mean(w_ot .* ((T_ext_L - T_eL_base) / denom).^2) + EPS_SQ);

w_int_temp = exp(-z_n_res / 0.25) .* (1 - exp(-(sdf_n_L.^2) / 0.05));
L_int_temp_L = sqrt(mean(w_int_temp .* ((T_int_L - T_base_L) / denom).^2) + EPS_SQ);

% ============================================================
% 外边界 U
% ============================================================
gEU = dlgradient(sum(T_ext_U), XYZ_ext_U, EnableHigherDerivatives=true);
Tx_eU = sx * gEU(1,:);  Ty_eU = sy * gEU(2,:);  Tz_eU = sz * gEU(3,:);
Tn_eU = n_ext_U(1,:).*Tx_eU + n_ext_U(2,:).*Ty_eU + n_ext_U(3,:).*Tz_eU;
res_eU = -k_ext_U_v .* Tn_eU - h_ext * (T_ext_U - T_air);
L_outer_U = sqrt(mean((res_eU / (h_ext * denom)).^2) + EPS_SQ);

% ============================================================
% 界面
% ============================================================
L_tc = sqrt(mean(((T_intf_L - T_intf_U) / denom).^2) + EPS_SQ);
gMinus = dlgradient(sum(T_intf_minus), XYZ_intf_minus, EnableHigherDerivatives=true);
Tz_minus = sz * gMinus(3,:);
gPlus = dlgradient(sum(T_intf_plus), XYZ_intf_plus, EnableHigherDerivatives=true);
Tz_plus = sz * gPlus(3,:);
if size(Tz_minus,2) == size(Tz_plus,2)
    flux_res = k_block * Tz_plus - k_plate * Tz_minus;
else
    flux_res = k_block * mean(Tz_plus) - k_plate * mean(Tz_minus);
end
k_eff = 2*k_plate*k_block/(k_plate+k_block);
L_flux = sqrt(mean((flux_res / (k_eff * denom / H)).^2) + EPS_SQ);
L_intf = L_tc + L_flux;
T_um = mean(T_upper_int);
L_upvar = sqrt(mean(((T_upper_int - T_um) / denom).^2) + EPS_SQ);
L_upper_unif = L_upvar;
L_netcons = L_tc;

% ============================================================
% 正则化
% ============================================================
gL_sq = T_x.^2 + T_y.^2 + T_z.^2;
gU_sq = TxU.^2 + TyU.^2 + TzU.^2;
gs = (denom / H)^2;
L_grad_pen = sqrt(mean(gL_sq) + EPS_SQ)/sqrt(gs) + sqrt(mean(gU_sq) + EPS_SQ)/sqrt(gs);
L_mono = sqrt(mean(max(0, -T_z).^2) + EPS_SQ) / (denom / H);
L_tlb = sqrt(mean((max(0, T_cool - T_int_L) / denom).^2) + EPS_SQ);
T_U_lower_bound = T_air + 40;
L_guide_U = sqrt(mean((max(0, T_U_lower_bound - T_upper_int) / denom).^2) + EPS_SQ);
L_tL_ref = sqrt(((mean(T_int_L) - T_L_ref) / denom).^2 + EPS_SQ);   % ★ T_L_ref 随 q 跟踪

% ============================================================
% 弱监督（★ M2 反问题：lam.weak_U = 0，保留计算仅维持 diag 字段连续）
% ============================================================
T_weak_pred = T_center + T_half * forward(net_U, XYZ_weak_U);
L_weak_U = sqrt(mean(((T_weak_pred - T_weak_U_dl) / 100).^2) + EPS_SQ);

% ============================================================
% 伪监督（★ M2 反问题：lam.pipe_data = lam.outer_data = 0，
%   场景设定为无任何 FEM 稠密标签；保留计算仅维持 diag 字段连续）
% ============================================================
L_pipe_data = sqrt(mean(((T_anchor_pred - T_pipe_pseudo_dl) / denom).^2) + EPS_SQ);
L_outer_data = sqrt(mean(((T_ext_L(1:n_ext_orig) - T_ext_pseudo_dl) / denom).^2) + EPS_SQ);

% ============================================================
% ★ M2：稀疏测量数据项（32 个“热电偶”，全部在下板 → 下板网络）
% ★ v4：两点调试标定（commissioning calibration）——测点仿射校正
%   T̂_i(q) = a_i·p_i(q) + b_i，其中 (a_i,b_i) 由两个【已知】调试载荷
%   （q=0.9/1.0，测试载荷 0.8/1.2 均在标定区间之外）下的 FEM 读数与
%   冻结快照预测配准得到；底面点 Δp=0 退化为纯偏置校正。
%   诊断依据：v3 实测 q̂120=1.2467/q̂080=1.02 不对称——快照在管冠测点的
%   系统性冷偏差（≈3–4 K，无锚韧带区）等效于载荷偏低，增益失配 r≈1.76。
% ============================================================
z_n_meas = extractdata(XYZ_meas(3,:));
T_base_meas = T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_meas), 'CB');
T_meas_pred_raw = T_base_meas + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_meas));
T_meas_pred = a_cal_dl .* T_meas_pred_raw + b_cal_dl;   % ★ v4：测点标定
L_meas = sqrt(mean(((T_meas_pred - T_meas_dl) / denom).^2) + EPS_SQ);

% ============================================================
% 对称性（仅 x 镜像，与 loss_nosup_v2 一致）
% ============================================================
L_sym_X_L = sqrt(mean(((T_int_L - (T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_L),'CB') + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_int_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_ext_L = sqrt(mean(((T_ext_L - (T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_eL),'CB') + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_ext_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_pipe = sqrt(mean(((T_pipe_L - (T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_pipe),'CB') + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_intf = sqrt(mean(((T_intf_L - (T_cool + (T_intf_L_eff - T_cool) .* dlarray(z_norm(z_n_if),'CB') + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_intf_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_U = sqrt(mean(((T_int_U - (T_base_U_int + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_int_U_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_ext_U = sqrt(mean(((T_ext_U - (T_base_U_ext + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_ext_U_mX)))) / denom).^2) + EPS_SQ);
L_sym = L_sym_X_L + L_sym_X_ext_L + L_sym_X_pipe + L_sym_X_intf + L_sym_X_U + L_sym_X_ext_U;

% ============================================================
% 总损失（★ M2：+ lam.meas·L_meas）
% ============================================================
loss = lam.pde_L * L_pde_L + lam.pde_U * L_pde_U + ...
       lam.pipe_L * L_pipe_L + lam.outer_L * L_outer_L + lam.outer_U * L_outer_U + ...
       lam.intf * L_intf + lam.upper_unif * L_upper_unif + lam.network_cons * L_netcons + ...
       lam.grad_pen * L_grad_pen + lam.monotonic * L_mono + lam.temp_lb * L_tlb + ...
       lam.sym * L_sym + ...
       lam.guide_U * L_guide_U + ...
       lam.weak_U * L_weak_U + ...
       lam.tL_ref * L_tL_ref + ...
       lam.res_L * L_res_L + lam.outer_temp_L * L_outer_temp_L + lam.int_temp_L * L_int_temp_L + ...
       lam.pipe_data  * L_pipe_data + ...
       lam.outer_data * L_outer_data + ...
       lam.meas * L_meas;                                   % ★ M2

grad_L = dlgradient(loss, net_L.Learnables);
grad_U = dlgradient(loss, net_U.Learnables);
grad_q = dlgradient(loss, q_mult);                          % ★ M2

diag = struct();
diag.L_pde_L        = double(extractdata(L_pde_L));
diag.L_pde_U        = double(extractdata(L_pde_U));
diag.L_pipe_L       = double(extractdata(L_pipe_L));
diag.L_outer_L      = double(extractdata(L_outer_L));
diag.L_outer_U      = double(extractdata(L_outer_U));
diag.L_intf         = double(extractdata(L_intf));
diag.L_tc           = double(extractdata(L_tc));
diag.L_flux         = double(extractdata(L_flux));
diag.L_upvar        = double(extractdata(L_upvar));
diag.L_grad_pen     = double(extractdata(L_grad_pen));
diag.L_mono         = double(extractdata(L_mono));
diag.L_tlb          = double(extractdata(L_tlb));
diag.L_tL_ref       = double(extractdata(L_tL_ref));
diag.L_res_L        = double(extractdata(L_res_L));
diag.L_outer_temp_L = double(extractdata(L_outer_temp_L));
diag.L_guide_U      = double(extractdata(L_guide_U));
diag.L_weak         = double(extractdata(L_weak_U));
diag.L_sym          = double(extractdata(L_sym));
diag.T_mean_L       = double(extractdata(mean(T_int_L)));
diag.T_mean_U       = double(extractdata(mean(T_int_U)));
diag.L_int_temp_L   = double(extractdata(L_int_temp_L));
diag.L_pipe_data    = double(extractdata(L_pipe_data));
diag.L_outer_data   = double(extractdata(L_outer_data));
diag.L_meas         = double(extractdata(L_meas));          % ★ M2
diag.T_meas_pred_raw = double(extractdata(T_meas_pred_raw)); % ★ v4：供 train 计算标定系数
diag.q_mult         = double(extractdata(q_mult));          % ★ M2
diag.T_intf_est     = double(extractdata(T_intf_est));      % ★ M2
end
