function [loss, grad_L, grad_U, diag] = loss_nosup_v2(...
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
    T_center, T_half, lam, T_L_ref, D, ...
    XYZ_int_L_mX, ...
    XYZ_ext_L_mX, ...
    XYZ_pipe_L_mX, ...
    XYZ_intf_L_mX, ...
    XYZ_int_U_mX, ...
    XYZ_ext_U_mX, ...
    T_pipe_pseudo_dl, T_ext_pseudo_dl, n_ext_orig)
% 20261004-v22: 回退 v20 基线（无 θ_contact_ext）
%
% ★★★ 20261108 D方案（Hausen h(y)/T_b(y)）★★★
%   (a) 签名：标量 h_pipe → 逐点 h_pipe_v / T_b_v（1×N_pipe dlarray，
%       由 train 脚本用 hausenBC(Y+L/2, P_hw) 计算）；新增 XYZ_pipe_anchor；
%       删除全部 *_mY 入参（y 镜像）。
%   (b) 管壁 Robin：-k·dT/dn = h(y)·(T - T_b(y))，逐点 h、逐点 T_b；
%       归一化同步改为逐点 h_pipe_v（入口侧 h 大，避免该项主导）。
%   (c) L19 数据损失改在沿程多站位锚点子集（XYZ_pipe_anchor）上评估，
%       标签 T_pipe_pseudo_dl 已与之对齐（不再全管壁点监督——
%       旧做法依赖"y 向不变"假设，Hausen 下失效）。
%   (d) L_sym：删除全部 y 对称分量（Hausen 下 T(y)≠T(-y)，是错误的
%       物理先验）；保留 x 镜像分量（管道关于 x=W/2 对称仍成立）。
%   硬约束基线（T_base_fn、T_L_ref、coef_scale、theta_contact）不变。

EPS_SQ = 1e-12;
sx = 2/W;  sy = 2/L;  sz = 1/H;
denom = T_air - T_cool;
clamp_fn = @(x) 2.0 * tanh(x / 2.0);

% ============================================================
% 物理基线
% ============================================================
T_intf_est = double(extractdata(mean(T_weak_U_dl)));
coef_scale_L = 0.40;
coef_scale_U = 0.10;   % ★ 2026-11-09: 0.05→0.10（修正权限 ±5→±10 K，覆盖上板顶面 +6 K 所需；须与 predict_T_U 一致）
theta_contact = 0.80;

T_intf_L_eff = T_cool + theta_contact * (T_intf_est - T_cool);

z_n_L_all  = extractdata(XYZ_int_L(3,:));
z_min_L    = double(min(z_n_L_all(:)));
z_max_L    = double(max(z_n_L_all(:)));
z_span     = max(z_max_L - z_min_L, 1e-6);

z_norm = @(z_n) max(0, min(1, (z_n - z_min_L) / z_span));

T_base_fn = @(z_n) T_cool + (T_intf_L_eff - T_cool) * z_norm(z_n);

z_n_L    = extractdata(XYZ_int_L(3,:));
z_n_pipe = extractdata(XYZ_pipe_L(3,:));
z_n_eL   = extractdata(XYZ_ext_L(3,:));
z_n_if   = extractdata(XYZ_intf_all_L(3,:));
z_n_im   = extractdata(XYZ_intf_minus(3,:));
z_n_anchor = extractdata(XYZ_pipe_anchor(3,:));          % ★ D方案

T_base_L    = dlarray(T_base_fn(z_n_L),    'CB');
T_pipe_base = dlarray(T_base_fn(z_n_pipe), 'CB');
T_eL_base   = dlarray(T_base_fn(z_n_eL),   'CB');
T_ifL_base  = dlarray(T_base_fn(z_n_if),   'CB');
T_im_base   = dlarray(T_base_fn(z_n_im),   'CB');
T_anchor_base = dlarray(T_base_fn(z_n_anchor), 'CB');    % ★ D方案

T_base_U_int  = dlarray(T_intf_est * ones(1, size(XYZ_int_U, 2)),          'CB');
T_base_U_ext  = dlarray(T_intf_est * ones(1, size(XYZ_ext_U, 2)),          'CB');
T_base_U_ui   = dlarray(T_intf_est * ones(1, size(XYZ_upper_internal, 2)), 'CB');
T_base_U_plus = dlarray(T_intf_est * ones(1, size(XYZ_intf_plus, 2)),      'CB');
T_base_U_all  = dlarray(T_intf_est * ones(1, size(XYZ_intf_all_U, 2)),     'CB');

% ============================================================
% 前向
% ============================================================
T_int_L = T_base_L  + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_int_L));
T_int_U = T_base_U_int + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_int_U));
T_pipe_L = T_pipe_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_L));
T_anchor_pred = T_anchor_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_anchor));  % ★ D方案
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
% 上板 PDE
% ============================================================
gU = dlgradient(sum(T_int_U), XYZ_int_U, EnableHigherDerivatives=true);
TxU = sx * gU(1,:);  TyU = sy * gU(2,:);  TzU = sz * gU(3,:);
TxxU = sx * dlgradient(sum(TxU), XYZ_int_U, EnableHigherDerivatives=true);
TyyU = sy * dlgradient(sum(TyU), XYZ_int_U, EnableHigherDerivatives=true);
TzzU = sz * dlgradient(sum(TzU), XYZ_int_U, EnableHigherDerivatives=true);
TxxU = TxxU(1,:); TyyU = TyyU(1,:); TzzU = TzzU(1,:);
lapU = TxxU + TyyU + TzzU;
pde_U = (-k_int_U .* lapU + Q_int_U) / Q_heat;
L_pde_U = sqrt(mean(pde_U.^2) + EPS_SQ);

% ============================================================
% 管壁 Robin（★ D方案：逐点 h(y)、逐点 T_b(y)）
%   物理式: -k·dT/dn = h(y)·(T - T_b(y))
%   归一化用逐点 h_pipe_v：入口侧 h 大、出口侧 h 小，
%   使各 y 位置对损失的相对权重一致，不被入口高 h 主导。
% ============================================================
gP = dlgradient(sum(T_pipe_L), XYZ_pipe_L, EnableHigherDerivatives=true);
Tx_p = sx * gP(1,:);  Ty_p = sy * gP(2,:);  Tz_p = sz * gP(3,:);
Tn_p = n_pipe_L(1,:).*Tx_p + n_pipe_L(2,:).*Ty_p + n_pipe_L(3,:).*Tz_p;
res_p = -k_pipe_L_v .* Tn_p - h_pipe_v_dl .* (T_pipe_L - T_b_v_dl);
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
L_tL_ref = sqrt(((mean(T_int_L) - T_L_ref) / denom).^2 + EPS_SQ);

% ============================================================
% 弱监督
% ============================================================
T_weak_pred = T_center + T_half * forward(net_U, XYZ_weak_U);
L_weak_U = sqrt(mean(((T_weak_pred - T_weak_U_dl) / 100).^2) + EPS_SQ);

% ============================================================
% 伪监督（★ D方案：L19 在 y=0 锚点子集上评估）
% ============================================================
L_pipe_data = sqrt(mean(((T_anchor_pred - T_pipe_pseudo_dl) / denom).^2) + EPS_SQ);
L_outer_data = sqrt(mean(((T_ext_L(1:n_ext_orig) - T_ext_pseudo_dl) / denom).^2) + EPS_SQ);

% ============================================================
% 对称性（★ D方案：只保留 x 镜像分量；y 对称已全部删除）
%   x → W-x：5 管关于 x=W/2 对称、外边界 x 对称，Hausen 下依然成立。
%   y → -y ：Hausen 边界下物理上不再成立（入口冷舌、出口高温），删除。
% ============================================================
L_sym_X_L = sqrt(mean(((T_int_L - (T_base_L + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_int_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_ext_L = sqrt(mean(((T_ext_L - (T_eL_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_ext_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_pipe = sqrt(mean(((T_pipe_L - (T_pipe_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_intf = sqrt(mean(((T_intf_L - (T_ifL_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_intf_L_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_U = sqrt(mean(((T_int_U - (T_base_U_int + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_int_U_mX)))) / denom).^2) + EPS_SQ);
L_sym_X_ext_U = sqrt(mean(((T_ext_U - (T_base_U_ext + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_ext_U_mX)))) / denom).^2) + EPS_SQ);
L_sym = L_sym_X_L + L_sym_X_ext_L + L_sym_X_pipe + L_sym_X_intf + L_sym_X_U + L_sym_X_ext_U;

% ============================================================
% 总损失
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
       lam.outer_data * L_outer_data;

grad_L = dlgradient(loss, net_L.Learnables);
grad_U = dlgradient(loss, net_U.Learnables);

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
end
