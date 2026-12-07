function [loss, grad_L, grad_U, diag] = loss_datadriven_v1(...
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
% loss_datadriven_v1 — R1-M8(a) 纯数据驱动对照损失
% 答复信承诺："(a) a purely data-driven network (same architecture, supervised
%   only by the FEM anchors of the same geometries, no physics terms)"
%
% 协议（与双网络基线逐项对齐，可写进答复信）：
%   保留 —— 标签均为 Hausen FEM 温度的 3 项监督损失，权重与 ramp 调度不变：
%     · L19  L_pipe_data   管壁沿程 8 站位锚点（λ: 600→2000）
%     · L20  L_outer_data  外表面锚点（λ: 1500→5000）
%     ·      L_weak_U      上板弱锚点 500 点（λ: 3000→3000）
%   移除 —— 全部物理/边界/界面/对称/正则项：
%     pde_L/pde_U、管壁 Robin、外边界对流 L/U、界面温度+通量连续、
%     upper_unif、network_cons、grad_pen、monotonic、temp_lb、guide_U、
%     x 对称、res_L、outer_temp_L、int_temp_L，
%     以及标量 T_L_ref 锚定项（其参考值来自 1D 模型 + δ 标定，并非 FEM 标签，
%     严格意义上的"supervised only by the FEM anchors"不含它）。
%   不变 —— 双网络架构与硬约束基线（T_base 链、coef_scale、theta_contact、
%     clamp）属"same architecture"范畴；T_intf_est = mean(T_weak_U) 仍来自
%     FEM 弱锚点，两个模型完全一致。
%   已知不一致保留 —— L_weak_U 仍用 T_center+T_half*forward 裸输出
%     （与基线逐字节一致，保证对照归因纯净）。
%
% 签名与 loss_nosup_v2 完全相同（53 参，与 train 的 dlfeval 调用逐一对齐）；
% 未使用的入参仅为保持接口一致，不参与任何计算。

EPS_SQ = 1e-12;
denom = T_air - T_cool;
clamp_fn = @(x) 2.0 * tanh(x / 2.0);

% ============================================================
% 硬约束基线链（与 loss_nosup_v2 相同——这是架构，不是损失项）
% ============================================================
T_intf_est = double(extractdata(mean(T_weak_U_dl)));
coef_scale_L = 0.40;
coef_scale_U = 0.10;   % 与 predict_T_U 一致
theta_contact = 0.80;

T_intf_L_eff = T_cool + theta_contact * (T_intf_est - T_cool);

z_n_L_all  = extractdata(XYZ_int_L(3,:));
z_min_L    = double(min(z_n_L_all(:)));
z_max_L    = double(max(z_n_L_all(:)));
z_span     = max(z_max_L - z_min_L, 1e-6);
z_norm    = @(z_n) max(0, min(1, (z_n - z_min_L) / z_span));
T_base_fn = @(z_n) T_cool + (T_intf_L_eff - T_cool) * z_norm(z_n);

% ============================================================
% 前向：3 条监督支路（+2 条均值诊断支路，不进损失）
% ============================================================
z_n_anchor  = extractdata(XYZ_pipe_anchor(3,:));
T_anchor_base = dlarray(T_base_fn(z_n_anchor), 'CB');
T_anchor_pred = T_anchor_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_pipe_anchor));

z_n_eL   = extractdata(XYZ_ext_L(3,:));
T_eL_base = dlarray(T_base_fn(z_n_eL), 'CB');
T_ext_L  = T_eL_base + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_ext_L));

% 上板弱锚：与 v2 完全相同的裸输出（T_center+T_half*forward，无 clamp/基线）
T_weak_pred = T_center + T_half * forward(net_U, XYZ_weak_U);

% 诊断支路：全场均值温度（监控无监督区域是否漂移；不进入 loss）
T_int_L = dlarray(T_base_fn(extractdata(XYZ_int_L(3,:))), 'CB') ...
        + T_half*coef_scale_L * clamp_fn(forward(net_L, XYZ_int_L));
T_int_U = dlarray(T_intf_est * ones(1, size(XYZ_int_U, 2)), 'CB') ...
        + T_half*coef_scale_U * clamp_fn(forward(net_U, XYZ_int_U));

% ============================================================
% 三项 FEM 锚点监督（公式与 v2 逐字节一致）
% ============================================================
L_pipe_data  = sqrt(mean(((T_anchor_pred - T_pipe_pseudo_dl) / denom).^2) + EPS_SQ);
L_outer_data = sqrt(mean(((T_ext_L(1:n_ext_orig) - T_ext_pseudo_dl) / denom).^2) + EPS_SQ);
L_weak_U     = sqrt(mean(((T_weak_pred - T_weak_U_dl) / 100).^2) + EPS_SQ);

loss = lam.pipe_data * L_pipe_data + ...
       lam.outer_data * L_outer_data + ...
       lam.weak_U * L_weak_U;

grad_L = dlgradient(loss, net_L.Learnables);
grad_U = dlgradient(loss, net_U.Learnables);

% ============================================================
% 诊断：字段名与 v2 对齐；被移除的物理项置 NaN
% （Ep1 详细打印会自动加 "← NaN!" 标记，自证这些项未参与）
% ============================================================
diag = struct();
diag.L_pde_L        = NaN;   % 已移除：下板 PDE 残差
diag.L_pde_U        = NaN;   % 已移除：上板 PDE 残差
diag.L_pipe_L       = NaN;   % 已移除：管壁 Robin
diag.L_outer_L      = NaN;   % 已移除：下板外边界对流
diag.L_outer_U      = NaN;   % 已移除：上板外边界对流
diag.L_intf         = NaN;   % 已移除：界面连续（温度+通量）
diag.L_tc           = NaN;
diag.L_flux         = NaN;
diag.L_upvar        = NaN;   % 已移除：上板均匀性
diag.L_grad_pen     = NaN;   % 已移除：梯度惩罚
diag.L_mono         = NaN;   % 已移除：单调性
diag.L_tlb          = NaN;   % 已移除：温度下界
diag.L_tL_ref       = NaN;   % 已移除：标量 T_L_ref 锚定（1D 模型衍生）
diag.L_res_L        = NaN;   % 已移除：残差波动惩罚
diag.L_outer_temp_L = NaN;   % 已移除：外边界温度拉向基线
diag.L_guide_U      = NaN;   % 已移除：上板下界引导
diag.L_sym          = NaN;   % 已移除：x 镜像对称
diag.L_int_temp_L   = NaN;   % 已移除：内部温度拉向基线
diag.L_weak         = double(extractdata(L_weak_U));
diag.L_pipe_data    = double(extractdata(L_pipe_data));
diag.L_outer_data   = double(extractdata(L_outer_data));
diag.T_mean_L       = double(extractdata(mean(T_int_L)));
diag.T_mean_U       = double(extractdata(mean(T_int_U)));
end
