function feat = build_features_upper(x, y, z, W, L, H)
% ★ 20261108 D方案（Hausen h(y)/T_b(y)）：y_n 由 2*abs(y)/L 改为有符号 2*y/L
%    理由同 build_features_lower：Hausen 边界下物理场沿 y 不对称，
%    |y| 特征会硬编码错误的对称性。特征维度不变（8）。

    x_n = 2*x/W - 1;
    y_n = 2*y/L;                       % ★ D方案：去掉 abs，恢复 y 符号
    z_n = z / H;
    z_rel = max(0, min(1, z_n - 1));

    feat = [x_n; y_n; z_n; z_rel; ...
            x_n.^2; y_n.^2; z_rel.^2; ...
            x_n.*z_rel];
end
