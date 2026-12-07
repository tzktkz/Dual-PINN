function T_pred = predict_PINN_v34(net_L, net_U, X, Y, Z, N, ...
    pipe_xc, W, L, H, D, n, tol, T_center, T_half)
    feat_L = build_features_lower(X, Y, Z, pipe_xc, W, L, H, D, n);
    feat_U = build_features_upper(X, Y, Z, W, L, H);
    
    T_L = T_center + T_half * extractdata(forward(net_L, dlarray(feat_L, 'CB')));
    T_U = T_center + T_half * extractdata(forward(net_U, dlarray(feat_U, 'CB')));
    
    T_pred = zeros(1, N);
    mask_L = Z < H;
    T_pred(mask_L) = T_L(mask_L);
    T_pred(~mask_L) = T_U(~mask_L);
end