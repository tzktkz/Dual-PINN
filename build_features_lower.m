function feat = build_features_lower(x, y, z, pipe_xc, W, L, H, D, n)
% ★ 20261108 D方案（Hausen h(y)/T_b(y)）：y_n 由 2*abs(y)/L 改为有符号 2*y/L
%    Hausen 热发展段边界使温度场沿 y 不再对称（入口冷舌、出口侧高温），
%    |y| 特征会在数学上禁止网络表达该不对称，必须去除。
%    注：y_n.^2 项仍为偶函数（无害），y_n.*z_n 变为 y 奇函数项（增强表达力）。
%    特征维度不变（18），网络结构无需改动。

    x_n = 2*x/W - 1;
    y_n = 2*y/L;                       % ★ D方案：去掉 abs，恢复 y 符号
    z_n = z / H;

    if numel(pipe_xc) > 1
        d_all = abs(x(:)' - pipe_xc(:));
        dx_min = reshape(min(d_all, [], 1), size(x));
        dx_pipe = abs(pipe_xc(2) - pipe_xc(1));
    else
        dx_min = abs(x - pipe_xc(1));
        dx_pipe = W;
    end

    r_eff = sqrt(dx_min.^2 + (z - D/2).^2);
    sdf = r_eff - D/2;
    sdf_n = sdf / H;

    x_rel = (x - pipe_xc(1)) / dx_pipe;
    sin_x  = sin(2*pi*x_rel);
    cos_x  = cos(2*pi*x_rel);
    sin_x2 = sin(4*pi*x_rel);
    cos_x2 = cos(4*pi*x_rel);

    lam_z = 0.005;
    sin_z1 = sin(2*pi*z/lam_z);
    cos_z1 = cos(2*pi*z/lam_z);
    sin_z2 = sin(2*pi*z/(2*lam_z));
    cos_z2 = cos(2*pi*z/(2*lam_z));

    feat = [x_n; y_n; z_n; ...
            sin_x; cos_x; sin_x2; cos_x2; ...
            sdf_n; ...
            sin_z1; cos_z1; sin_z2; cos_z2; ...
            x_n.^2; y_n.^2; z_n.^2; ...
            x_n.*z_n; y_n.*z_n; sdf_n.^2];
end
