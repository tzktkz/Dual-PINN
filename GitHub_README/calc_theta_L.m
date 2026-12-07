function theta_L = calc_theta_L(n, D, W, H, k_plate, h_pipe, h_ext, T_cool, T_air)
% CALC_THETA_L  基于一维稳态热阻网络模型推算无量纲温度 theta_L
%
% ★ 20261108 D方案说明：本函数数学形式不变（热阻网络对 h 为标量依赖）。
%   Hausen 发展段模型下，调用方应传入【沿程平均膜系数 h̄_m(L)】
%   （由 hausenBC 第 3 个返回值给出，本算例 ≈ 442.7 W/(m²·K)，
%    而非旧的均匀值 128.75）。此时 R_pipe = 1/(A_pipe·h̄_m) 严格等于
%   分布热阻 1/(nπD·∫₀ᴸ h_loc(y)dy)，θL 由 0.396 → 0.358（含 δ 修正前
%   0.340 → 0.303）。注意 δ=0.055 经验修正是在均匀 h 下标定的，重训后
%   建议重新标定。
%
% 物理模型：
%   从冷却水(T_cool)沿冷却路径向外辐射，路径由三段串联热阻组成：
%       [冷却水] --R_pipe--> [管壁] --R_plate--> [混凝土外表面] --R_ext--> [空气]
%
%   theta_L 定义为"冷却路径上混凝土段 + 管道段热阻占总热阻的比例"，
%   表征从混凝土外表面向冷却水的相对温降能力，量纲为 1。
%
%   当 theta_L → 1：外表面到水的热阻占主导，板温接近 T_air
%   当 theta_L → 0：混凝土+管道几乎无热阻，板温接近 T_cool
%
% 输入参数：
%   n       - 冷却管道数量
%   D       - 管道直径 [m]
%   W       - 混凝土板 x 方向宽度 [m]
%   H       - 单层板厚 [m]（实际管道位于 H/2 处）
%   k_plate - 混凝土导热系数 [W/(m·K)]
%   h_pipe  - 管道内表面有效对流换热系数 [W/(m²·K)]
%             ★ D方案：传入 Hausen 沿程平均值 h̄_m(L)
%   h_ext   - 混凝土外表面与空气的对流换热系数 [W/(m²·K)]
%   T_cool  - 冷却水温度 [°C 或 K]（本函数不使用，保留接口一致性）
%   T_air   - 外部空气温度 [°C 或 K]（本函数不使用，保留接口一致性）
%
% 输出：
%   theta_L - 无量纲温度，Hausen 参数下典型值约 0.30

    % --- 几何参数 ---
    L_pipe  = 0.4;                    % 管道轴向长度（固定，与几何设定一致）
    L_cond  = H / 2;                  % 特征导热距离：从外表面到管中心
    A_plate = W * L_pipe;             % 板水平截面积
    A_pipe  = n * pi * D * L_pipe;    % 管道总换热表面积

    % --- 三段串联热阻 ---
    R_ext   = 1 / (h_ext  * A_plate);           % 外部空气对流热阻
    R_plate = L_cond / (k_plate * A_plate);     % 混凝土导热热阻
    R_pipe  = 1 / (h_pipe * A_pipe);            % 管道内对流热阻（h=沿程均值）

    R_total = R_ext + R_plate + R_pipe;

    % --- theta_L：混凝土段 + 管道段热阻占比 ---
    if R_total <= 0 || ~isfinite(R_total)
        theta_L = 0.40;               % 数值保护：回退到经验值
        return;
    end
    theta_L = (R_plate + R_pipe) / R_total;

    % --- 数值约束 ---
    if ~isfinite(theta_L)
        theta_L = 0.40;
    end
    theta_L = max(0, min(1, theta_L));

    % --- 调试输出（可注释掉） ---
    fprintf(['  [calc_theta_L] R_ext=%.4f, R_plate=%.4f, R_pipe=%.4f, ' ...
             'R_total=%.4f → θ_L=%.4f\n'], ...
             R_ext, R_plate, R_pipe, R_total, theta_L);
end
