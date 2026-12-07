function T_pred = predict_T_U(net_U, feat_U, T_intf_est, T_half)
% 复现训练时的上板前向公式：T = T_intf_est + T_half*coef_scale_U*clamp_fn(net_U(feat))
    coef_scale_U = 0.10;   % ★ 2026-11-09: 0.05→0.10，必须与 loss_nosup_v2 一致
    clamp_fn = @(x) 2.0 * tanh(x / 2.0);
    T_base = dlarray(T_intf_est * ones(1, size(feat_U, 2)), 'CB');
    T_pred = T_base + T_half * coef_scale_U * clamp_fn(forward(net_U, feat_U));
end