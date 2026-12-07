function T_pred = predict_T_L(net_L, feat_L, T_cool, T_intf_est, T_half, z_min_L, z_max_L)
% 复现训练时的下板前向公式：
%   T = T_base_L + T_half * coef_scale_L * clamp_fn(net_L(feat))
% 其中：
%   T_base_L = T_cool + (T_intf_L_eff - T_cool) * z_norm
%   T_intf_L_eff = T_cool + theta_contact * (T_intf_est - T_cool)
%   z_norm = (z_n - z_min_L) / (z_max_L - z_min_L)
%   clamp_fn = 2 * tanh(x/2)
%
% 20261002-v2: coef_scale_L 同步 0.35；修正 z_norm(z_n) 笔误 → z_norm(z_n_vec)

    % ---- 与 loss_nosup_v2 完全一致的常量 ----
    coef_scale_L = 0.40;   % ★ 必须与 loss_nosup_v2 一致
    clamp_fn = @(x) 2.0 * tanh(x / 2.0);
    theta_contact = 0.80;

    T_intf_L_eff = T_cool + theta_contact * (T_intf_est - T_cool);

    z_span = max(z_max_L - z_min_L, 1e-6);
    z_norm = @(z_n) max(0, min(1, (z_n - z_min_L) / z_span));

    if isa(feat_L, 'dlarray')
        z_n_vec = extractdata(feat_L(3,:));
    else
        z_n_vec = feat_L(3,:);
    end

    % ★ 线性基线
    T_base = T_cool + (T_intf_L_eff - T_cool) * z_norm(z_n_vec);
    T_base = dlarray(T_base, 'CB');

    T_pred = T_base + T_half * coef_scale_L * clamp_fn(forward(net_L, feat_L));
end