function PINN_v40_Main_nosup_v2
% 20261004-v20: 保持 v12 几何 + FaceLoad 不变（FEM 正确）
% 只修改：配点分类 is_back/is_front 指向真实边界 y=∓L/2
% 外边界伪监督：直接从 FEM 结果取原始网格节点温度
%
% ★★★ 20261108 D方案（全面切换 Hausen 发展段边界）★★★
%   (1) Step 1  ：均匀 Nu=3.66/h=128.75 → hausenBC 连续 h_loc(y)/T_b(y)；
%                 标量 h_pipe 全部改用沿程平均 h̄_m(L)（θL 与 1D 上板模型用）。
%   (2) Step 3/4：修复 v12 遗留的管壁识别 bug——旧代码 dy=Y-L/2 是球面判据，
%                 只能抓到 y=+L/2 端附近的管壁环；改为 x-z 平面径向判据
%                 （当前几何：板 y∈[-L/2,L/2]，管轴沿 y 贯穿，管中心 y=0, z=H/2）。
%   (3) Step 3.5：补充管壁配点 y 范围 [0.05L,0.95L]→[-0.45L,+0.45L]
%                 （旧范围两层点 y=0.272/0.344 已超出板外，属同一遗留 bug）。
%   (4) Step 5  ：FEM 管壁 FaceLoad 改 Hausen 函数句柄（h 与 T_b 均随 y 变化）。
%   (5) Step 5.7：L19 管壁锚点只取 y=0 热电偶带内的点（论文 2.1.3 的传感器
%                 平面），标签取自 Hausen FEM 的三维插值；不再把单一剖面
%                 标签施加到全 y（该做法依赖"y 向不变"假设，Hausen 下失效）。
%   约定：冷却水入口在 y=-L/2 端，出口在 y=+L/2 端（与 Abaqus Job-Hausen
%         bin 顺序一致：bin1 对应 y∈[-0.2,-0.16]，h 最大）。
%   依赖：hausenBC.m（同一目录）；loss_nosup_v2.m 需按随附修改说明同步改
%         （Robin 损失用逐点 h(y)/T_b(y)、删 y 对称项、L19 用锚点子集）。

clear; clc; close all; tic;
rng(42);

%% ===== Step 1: 物理参数 =====
W = 0.2;  L = 0.4;  H = 0.02;
n = 5;    D = 0.017;  edgeGap = 1.1*D/2;
k_plate = 0.5;   k_block = 80;
Q_heat  = 500/(W*L*H);
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;
k_water = 0.598;
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;

% ★ Hausen 发展段边界（替代原 Nu=3.66 分支）
P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
              'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
              'QWater', 415.9);   % QWater 锚定 Abaqus 能量对账值（500 W 的 83.2%）
Re = 4*m_dot/(pi*D*mu);  Pr = mu*cp_water/k_water;
L_thermal_entry = 0.05*Re*Pr*D;
[~, ~, h_pipe_bar, Nu_m_L] = hausenBC(L, P_hw);     % 沿程平均（θL / 1D 模型用）
[h_in,  Tb_in ] = hausenBC(0.02, P_hw);             % 第 1 bin 中心（近入口）
[h_out, Tb_out] = hausenBC(L-0.02, P_hw);           % 末 bin 中心（近出口）

fprintf('★ Hausen 边界: Re=%.1f, Pr=%.2f, 热进口段=%.1f m (>> L=%.2f m)\n', ...
    Re, Pr, L_thermal_entry, L);
fprintf('  h_loc: 入口侧 %.1f → 出口侧 %.1f W/(m²·K), 沿程均值 h̄_m(L)=%.1f (旧均匀值 128.75)\n', ...
    h_in, h_out, h_pipe_bar);
fprintf('  T_b  : 入口 %.3f K → 出口 %.3f K (Nu_m(L)=%.2f)\n', Tb_in, Tb_out, Nu_m_L);
fprintf('热源: Q_heat=%.4e W/m^3\n\n', Q_heat);

%% ===== Step 2: 几何（v12 原样：管道沿 y 贯穿，中心 y=0, z=H/2） =====
g = multicuboid(W, L, [H H], ZOffset=[0 H]);
g = fegeometry(translate(g, [W/2, 0, 0]));
gCyl = fegeometry(multicylinder(D/2, L));
gCyl = rotate(gCyl, 90, [0 0 0], [1 0 0]);
gPipes = fegeometry;
pipe_xc = linspace(edgeGap, W-edgeGap, n);
for kk = pipe_xc
    gPipes = union(gPipes, translate(gCyl, [kk, L/2, H/2]));   % 管轴沿 y，贯穿 [-L/2, L/2]
end
g = subtract(g, gPipes);
model = femodel(AnalysisType="thermalSteady", Geometry=g);
model = generateMesh(model, Hface={1:n, D/5}, GeometricOrder="linear");
mesh = model.Mesh;
X = mesh.Nodes(1,:);  Y = mesh.Nodes(2,:);  Z = mesh.Nodes(3,:);
N = length(X);

fprintf('=== 几何范围诊断 ===\n');
fprintf('X: [%.4f, %.4f] (应 [0, %.4f])\n', min(X), max(X), W);
fprintf('Y: [%.4f, %.4f] (应 [%.4f, %.4f])\n', min(Y), max(Y), -L/2, L/2);
fprintf('Z: [%.4f, %.4f] (应 [0, %.4f])\n\n', min(Z), max(Z), 2*H);

%% ===== Step 3: 配点分类（★ D方案修复：x-z 平面径向判据） =====
tol = 1e-3;
is_pipe = false(1,N);
for kk = 1:n
    dx = X - pipe_xc(kk);  dz = Z - H/2;      % ★ 管轴沿 y：判据与 y 无关
    r = sqrt(dx.^2 + dz.^2);
    is_pipe = is_pipe | (abs(r - D/2) < tol);
end
is_bottom = abs(Z - 0)      < tol;
is_top    = abs(Z - 2*H)    < tol;
is_left   = abs(X - 0)      < tol;
is_right  = abs(X - W)      < tol;
is_back   = abs(Y + L/2)    < tol;    % y = -L/2（冷却水入口端）
is_front  = abs(Y - L/2)    < tol;    % y = +L/2（冷却水出口端）
is_ext = (is_bottom | is_top | is_left | is_right | is_back | is_front) & ~is_pipe;
is_interface = abs(Z - H) < tol & ~is_pipe;
is_int_lower = ~is_pipe & ~is_ext & ~is_interface & (Z < H - tol);
is_int_upper = ~is_pipe & ~is_ext & ~is_interface & (Z > H + tol);

Z_unique = sort(unique(Z));
Z_near_H = Z_unique(abs(Z_unique - H) < 0.01);
epsilon_intf = 1e-4;
if length(Z_near_H) >= 3
    Z_below = max(Z_near_H(Z_near_H < H));
    Z_above = min(Z_near_H(Z_near_H > H));
    epsilon_intf = min(H - Z_below, Z_above - H);
end
is_intf_minus = abs(Z - (H - epsilon_intf)) < tol & ~is_pipe;
is_intf_plus  = abs(Z - (H + epsilon_intf)) < tol & ~is_pipe;

idx_int_L      = find(is_int_lower);
idx_int_U      = find(is_int_upper);
idx_pipe_L     = find(is_pipe);
idx_ext        = find(is_ext);
idx_intf_all   = find(is_interface);
idx_intf_minus = find(is_intf_minus);
idx_intf_plus  = find(is_intf_plus);
is_ext_L = is_ext & (Z < H);
is_ext_U = is_ext & (Z >= H);
idx_ext_L = find(is_ext_L);
idx_ext_U = find(is_ext_U);

n_extra_U = 2000;
X_extra_U = W * rand(1, n_extra_U);
Y_extra_U = (-L/2) + L * rand(1, n_extra_U);
Z_extra_U = H + 0.95*H * rand(1, n_extra_U) + 0.025*H;

fprintf('原始配点分类: 下板内=%d, 上板内=%d(+%d补), 管壁=%d, 下板边界=%d, 上板边界=%d, 界面=%d\n', ...
    numel(idx_int_L), numel(idx_int_U), n_extra_U, numel(idx_pipe_L), ...
    numel(idx_ext_L), numel(idx_ext_U), numel(idx_intf_all));

fprintf('  下板外边界各面点数:\n');
fprintf('    x=0: %d, x=W: %d, y=-L/2(入口): %d, y=+L/2(出口): %d, z=0: %d\n', ...
    sum(is_ext_L & is_left), sum(is_ext_L & is_right), ...
    sum(is_ext_L & is_back), sum(is_ext_L & is_front), ...
    sum(is_ext_L & is_bottom));

%% ===== Step 3.5: 配点加密（★ D方案修复：管壁点 y 覆盖全长） =====
N_orig = N;

n_theta_pipe = 60;  n_y_pipe = 5;
r_pipe_half  = D/2;
y_pipe_lo    = -0.45 * L;  y_pipe_hi = 0.45 * L;   % ★ 管贯穿 y∈[-L/2,L/2]，留 5% 端部
theta_grid = linspace(0, 2*pi, n_theta_pipe + 1);  theta_grid(end) = [];

X_pipe_new  = zeros(1, n * n_theta_pipe * n_y_pipe);
Y_pipe_new  = zeros(1, n * n_theta_pipe * n_y_pipe);
Z_pipe_new  = zeros(1, n * n_theta_pipe * n_y_pipe);
nx_pipe_new = zeros(1, n * n_theta_pipe * n_y_pipe);
ny_pipe_new = zeros(1, n * n_theta_pipe * n_y_pipe);
nz_pipe_new = zeros(1, n * n_theta_pipe * n_y_pipe);

cnt = 0;
for kk = 1:n
    xc = pipe_xc(kk);
    for kz = 1:n_y_pipe
        yv = y_pipe_lo + (y_pipe_hi - y_pipe_lo) * (kz - 0.5) / n_y_pipe;
        xv = xc + r_pipe_half * cos(theta_grid);
        zv = H/2 + r_pipe_half * sin(theta_grid);
        idx_range = cnt + (1:n_theta_pipe);
        X_pipe_new(idx_range)  = xv;  Y_pipe_new(idx_range)  = yv;  Z_pipe_new(idx_range)  = zv;
        nx_pipe_new(idx_range) = cos(theta_grid);
        ny_pipe_new(idx_range) = 0;
        nz_pipe_new(idx_range) = sin(theta_grid);
        cnt = cnt + n_theta_pipe;
    end
end
n_pipe_new = cnt;

n_z_layer_ext = 8;  n_per_edge = 48;
z_layer_ext   = linspace(0.05*H, 0.95*H, n_z_layer_ext);
X_ext_new  = zeros(1, 4 * n_per_edge * n_z_layer_ext);
Y_ext_new  = zeros(1, 4 * n_per_edge * n_z_layer_ext);
Z_ext_new  = zeros(1, 4 * n_per_edge * n_z_layer_ext);
nx_ext_new = zeros(1, 4 * n_per_edge * n_z_layer_ext);
ny_ext_new = zeros(1, 4 * n_per_edge * n_z_layer_ext);
nz_ext_new = zeros(1, 4 * n_per_edge * n_z_layer_ext);
cnt_e = 0;
for kz = 1:n_z_layer_ext
    zv = z_layer_ext(kz);
    for ii = 1:n_per_edge
        yv = -L/2 + (ii - 0.5) / n_per_edge * L;
        xv = (ii - 0.5) / n_per_edge * W;
        pts = [ ...
            0    yv   zv  -1  0  0;    % x=0
            W    yv   zv   1  0  0;    % x=W
            xv  -L/2 zv   0 -1  0;    % y=-L/2（入口端）
            xv   L/2 zv   0  1  0 ];  % y=+L/2（出口端）
        r = cnt_e + (1:4);
        X_ext_new(r)  = pts(:,1)';  Y_ext_new(r)  = pts(:,2)';  Z_ext_new(r)  = pts(:,3)';
        nx_ext_new(r) = pts(:,4)';  ny_ext_new(r) = pts(:,5)';  nz_ext_new(r) = pts(:,6)';
        cnt_e = cnt_e + 4;
    end
end
n_ext_new = cnt_e;

n_per_pipe_int = 200;
r_int_min = 1.15 * r_pipe_half;  r_int_max = 3.0 * r_pipe_half;
X_int_new = zeros(1, n * n_per_pipe_int);
Y_int_new = zeros(1, n * n_per_pipe_int);
Z_int_new = zeros(1, n * n_per_pipe_int);
cnt_i = 0;
for kk = 1:n
    xc = pipe_xc(kk);
    th = 2*pi*rand(1, n_per_pipe_int);
    rr = r_int_min + (r_int_max - r_int_min) * rand(1, n_per_pipe_int);
    xv = xc + rr .* cos(th);  zv = H/2 + rr .* sin(th);
    yv = -L/2 + L * rand(1, n_per_pipe_int);
    xv = max(0, min(W, xv));  zv = max(1e-4, min(H - 1e-4, zv));
    yv = max(-L/2, min(L/2, yv));
    r_now = sqrt((xv - xc).^2 + (zv - H/2).^2);
    keep  = r_now > 1.05 * r_pipe_half;
    nk = sum(keep);  r = cnt_i + (1:nk);
    X_int_new(r) = xv(keep);  Y_int_new(r) = yv(keep);  Z_int_new(r) = zv(keep);
    cnt_i = cnt_i + nk;
end
X_int_new = X_int_new(1:cnt_i);  Y_int_new = Y_int_new(1:cnt_i);  Z_int_new = Z_int_new(1:cnt_i);
n_int_new = cnt_i;

X = [X, X_pipe_new, X_ext_new, X_int_new];
Y = [Y, Y_pipe_new, Y_ext_new, Y_int_new];
Z = [Z, Z_pipe_new, Z_ext_new, Z_int_new];
N = numel(X);

idx_pipe_L = [idx_pipe_L, (N_orig + 1) : (N_orig + n_pipe_new)];
idx_ext_L  = [idx_ext_L, (N_orig + n_pipe_new + 1) : (N_orig + n_pipe_new + n_ext_new)];
idx_int_L  = [idx_int_L, (N_orig + n_pipe_new + n_ext_new + 1) : N];

fprintf('\n[加密] 管壁:     %d → %d  (+%d，y 覆盖全长)\n', ...
    numel(idx_pipe_L) - n_pipe_new, numel(idx_pipe_L), n_pipe_new);
fprintf('[加密] 下板边界: %d  (+%d)\n', numel(idx_ext_L), n_ext_new);
fprintf('[加密] 下板内部: %d → %d  (+%d)\n', numel(idx_int_L) - n_int_new, numel(idx_int_L), n_int_new);
fprintf('[加密] 总点数:   %d → %d\n\n', N_orig, N);

nx_extra = [nx_pipe_new, nx_ext_new, zeros(1, n_int_new)];
ny_extra = [ny_pipe_new, ny_ext_new, zeros(1, n_int_new)];
nz_extra = [nz_pipe_new, nz_ext_new, zeros(1, n_int_new)];
clear X_pipe_new Y_pipe_new Z_pipe_new X_ext_new Y_ext_new Z_ext_new ...
      X_int_new  Y_int_new  Z_int_new  nx_pipe_new ny_pipe_new nz_pipe_new ...
      nx_ext_new ny_ext_new nz_ext_new

%% ===== Step 4: 法向量（★ D方案修复：管壁法向在 x-z 平面内） =====
nx = zeros(1,N); ny = zeros(1,N); nz = zeros(1,N);
nx(is_left) = -1; nx(is_right) = 1;
ny(is_back) = -1; ny(is_front) = 1;
nz(is_bottom) = -1; nz(is_top) = 1;
for kk = 1:n
    dx = X - pipe_xc(kk);  dz = Z - H/2;      % ★ 与 Step 3 一致的径向判据
    r = sqrt(dx.^2 + dz.^2);
    mm = abs(r - D/2) < tol;
    r_safe = max(r, 1e-8);
    nx(mm) = dx(mm)./r_safe(mm);  ny(mm) = 0;  nz(mm) = dz(mm)./r_safe(mm);
end
nx(isnan(nx)) = 0;  ny(isnan(ny)) = 0;  nz(isnan(nz)) = 0;
nx(N_orig+1:N) = nx_extra;  ny(N_orig+1:N) = ny_extra;  nz(N_orig+1:N) = nz_extra;

%% ===== Step 5: FEM 参考解（★ D方案：Hausen h(y)/T_b(y) 管壁边界） =====
fprintf('预计算完整 FEM 温度场（Hausen 边界，评估 + 伪监督数据源）...\n');
m2_pre = femodel(AnalysisType="thermalSteady", Geometry=g);
m2_pre.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
m2_pre.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
m2_pre.CellLoad(2) = cellLoad(Heat=Q_heat);
m2_pre.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
    faceLoad(ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
% ★ 管壁：h 与 T_b 均为 y 的函数（入口 y=-L/2 → 距入口 y+L/2）
hFace  = @(location,~) h_local(location.y + L/2, P_hw);
TbFace = @(location,~) tb_local(location.y + L/2, P_hw);
% ★ R2025a 确认：faceLoad 的 AmbientTemperature 只接受标量（double），
%   不接受函数句柄；ConvectionCoefficient 与 Heat 均可为函数句柄。
%   故用数学恒等拆分  h(y)·(T - T_b(y)) = h(y)·T - h(y)·T_b(y)：
%   ConvectionCoefficient = h(y)，AmbientTemperature = 0，Heat = h(y)·T_b(y)。
m2_pre.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
    AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));
m2_pre = generateMesh(m2_pre, Hface={1:n, D/5}, GeometricOrder="linear");
T_fem = solve(m2_pre).Temperature;  T_fem = reshape(T_fem, 1, []);
fprintf('  FEM(Hausen): 均值=%.2f K, 极差=%.2f K\n', mean(T_fem), max(T_fem)-min(T_fem));
fprintf('  （对照：Abaqus Job-Hausen T_max=347.5 K, T_min=278.7 K）\n\n');

% 全场三维插值器（Hausen FEM → 任意点取值；Step 5.6 弱锚点与 Step 5.7 L19 共用）
X_orig = X(1:N_orig);  Y_orig = Y(1:N_orig);  Z_orig = Z(1:N_orig);
F3 = scatteredInterpolant(X_orig', Y_orig', Z_orig', T_fem', 'linear', 'nearest');

%% ===== Step 5.5: 简化上板模型（★ h̄_m 替代均匀 h） =====
A_pipe_total = n * pi * D * L;
alpha = A_pipe_total / (W*L);
R_cond = (H/2) / k_plate;  R_conv = 1 / (h_pipe_bar * alpha);   % ★ 沿程平均
R_series = R_cond + R_conv;  R_bottom_air = 1 / h_ext;
R_parallel = 1 / (1/R_series + 1/R_bottom_air);
h_eff_upper = round(1 / R_parallel / 5) * 5;
num = Q_heat*H + h_eff_upper*T_cool + h_ext*Q_heat*H^2/(2*k_block) + ...
      h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
den = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
b_coef = num / den;  a_coef = h_eff_upper * (b_coef - T_cool) / k_block;
T_top_analytic = -Q_heat*H^2/(2*k_block) + a_coef*H + b_coef;
fprintf('1D 上板(Hausen h̄_m): h_eff,upper=%.1f W/(m²·K), T_interface=%.2f K, T_top=%.2f K\n', ...
    h_eff_upper, b_coef, T_top_analytic);
fprintf('  （均匀 h 时代对照：h_eff,upper≈60, T_interface≈362.5 K）\n\n');

%% ===== Step 5.6: 弱监督锚点 =====
n_weak = 500;
z_min_weak = H + 0.2*H;  z_max_weak = 2*H;
X_weak_U = W * rand(1, n_weak);
Y_weak_U = -L/2 + L * rand(1, n_weak);
Z_weak_U = z_min_weak + (z_max_weak - z_min_weak) * rand(1, n_weak);
s_weak = Z_weak_U - H;
T_weak_1D = -Q_heat*s_weak.^2/(2*k_block) + a_coef*s_weak + b_coef;   % 1D 解析对照值
% ★ 2026-11-09 修复：1D 模型用 h̄_m 算术平均，无法反映 Hausen 入口段高 h 的
%   优先排热，T_intf 被高估约 17 K；而 coef_scale_U 修正权限仅 ±5 K，上板曾
%   被错误锚点整体冻结（上板/界面误差恒 ~17 K）。弱锚点改取 Hausen FEM 在
%   同点的插值（与 L19/L20 同一数据源，四点决策③）；下游 T_interface_est
%   = mean(T_weak_U) 随之自动变为 FEM 一致值。
T_weak_U = F3(X_weak_U, Y_weak_U, Z_weak_U);

%% =====================================================================
%  M1 消融覆盖块（主脚本侧）—— 粘贴进 PINN_v40_Main_nosup_v2.m
%  位置：第 305 行 "T_weak_U = F3(X_weak_U, Y_weak_U, Z_weak_U);" 之后
%       （上板弱锚点 FEM 插值完成之后、第 382 行 T_intf_est_main 之前）。
%  作用：按 M1_CONFIG.mat 切换界面温度源；dry_run 时打印配置并停在训练前。
%  ★ 必须替换 T_weak_U 本体，不能只改 T_intf_est_main：
%    train_PINN_v40_nosup_v2.m 第 53 行 T_interface_est = mean(T_weak_U)
%    在函数内部用传入的 T_weak_U 重算，主脚本里的 T_intf_est_main 根本
%    传不进训练。替换 T_weak_U = T_weak_1D 后：
%      - train 第 53 行自动取 1D 值 → T_L_ref 链（权重 3e4）随之切换；
%      - 主脚本第 382 行 T_intf_est_main 也自动变为 mean(T_weak_1D)，
%        下游 theta_contact/夹持口径与训练一致，无需另设 b_coef。
%  权重清零不在这里——super/target 定义在 train 函数内部，
%  见 M1_config_override_train.m。
%  无 M1_CONFIG.mat 时本块完全不动，主脚本行为与原来一致。
%% =====================================================================
if exist('M1_CONFIG.mat', 'file')
    CFG = load('M1_CONFIG.mat'); CFG = CFG.CFG;
    if strcmp(CFG.intf_source, 'analytic_1D')
        T_weak_U = T_weak_1D;   % 无锚点口径：1D 抛物线解析解（含 ~17 K Jensen 高估）。
                                % T_weak_1D 在第 299 行已算好，直接替换即可。
    end
    fprintf('\n★★★ M1 消融配置 %s：界面源 = %s，mean(T_weak_U) = %.2f K ★★★\n', ...
        CFG.tag, CFG.intf_source, mean(T_weak_U));
    if CFG.dry_run
        fprintf('  权重清零将在 train 内部的 M1 小块打印确认（super/target 字段）。\n');
        error('M1 DRY RUN 完成：核对以上配置，无误后置 CONFIRMED=true 再跑 phase 1。');
    end
end
%% =========================== 覆盖块结束 ================================

fprintf('弱监督锚点: %d 个, 温度范围 %.2f–%.2f K（1D 对照均值 %.2f K，偏高 %.1f K）\n\n', ...
    n_weak, min(T_weak_U), max(T_weak_U), mean(T_weak_1D), mean(T_weak_1D)-mean(T_weak_U));

%% ===== Step 5.7: 伪监督数据（★ L19 沿程多站位管壁锚点） =====
fprintf('提取伪监督数据（Hausen FEM）...\n');

% F3 与 X_orig/Y_orig/Z_orig 已在 Step 5 末尾构建（弱锚点共用）；
% 站位面未必有网格节点，3D 插值最稳

% (1) L19 管壁锚点：沿程多站位带（插值加密版）
%   ★ 20261109：误差云图显示管壁误差偏高（mean 4.56 K），最大误差 24.5 K
%     位于管壁×入口端面角点——y=0 单带锚点对沿程温度发展完全没有约束。
%     改为 8 个沿程站位带（向入口侧加密），锚点温度仍由 F3 在 Hausen FEM
%     场上插值（与 L20 同一数据源，四点决策③）。L_pipe_data 为均值归一化，
%     锚点数量增加不改变损失量级，lam.pipe_data 权重无需调整。
anchor_band = 0.005;   % 每站位半带宽 [m]（±5 mm）
yd_stations = [0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.38, 0.40];  % 距入口站位 [m]（入口侧加密）
y_stations  = yd_stations - L/2;   % 入口在 y=-L/2
idx_pipe_anchor = [];
for k = 1:numel(y_stations)
    idx_k = idx_pipe_L(abs(Y(idx_pipe_L) - y_stations(k)) <= anchor_band);
    idx_pipe_anchor = [idx_pipe_anchor; idx_k(:)];
end
idx_pipe_anchor = unique(idx_pipe_anchor);   % 相邻站位带重叠时去重
T_pipe_pseudo = F3(X(idx_pipe_anchor), Y(idx_pipe_anchor), Z(idx_pipe_anchor));
fprintf('  L19 管壁锚点: %d 个沿程站位(±%.0f mm)共 %d 个点（向入口侧加密，F3 插值）\n', ...
    numel(y_stations), anchor_band*1000, numel(idx_pipe_anchor));
for k = 1:numel(y_stations)
    mk = abs(Y(idx_pipe_anchor) - y_stations(k)) <= anchor_band;
    if nnz(mk) > 0
        fprintf('    站位 yd=%.2f m: %4d 点, T∈[%.2f, %.2f] K\n', ...
            yd_stations(k), nnz(mk), min(T_pipe_pseudo(mk)), max(T_pipe_pseudo(mk)));
    else
        fprintf('    站位 yd=%.2f m: ★ 无配点落入带宽，请检查\n', yd_stations(k));
    end
end

% (2) L20 外边界：直接用 FEM 结果，不需要插值
idx_ext_L_orig = idx_ext_L(idx_ext_L <= N_orig);
n_ext_orig = numel(idx_ext_L_orig);
fprintf('  L20 外边界热电偶: %d 个原始网格节点（加密点 %d 个无监督）\n', ...
    n_ext_orig, numel(idx_ext_L) - n_ext_orig);

T_ext_pseudo = T_fem(idx_ext_L_orig);   % 直接取 Hausen FEM 温度

% 按 5 个面统计
X_eLo = X(idx_ext_L_orig);  Y_eLo = Y(idx_ext_L_orig);  Z_eLo = Z(idx_ext_L_orig);
mask_x0 = abs(X_eLo - 0) < tol;
mask_xW = abs(X_eLo - W) < tol;
mask_ym = abs(Y_eLo + L/2) < tol;
mask_yp = abs(Y_eLo - L/2) < tol;
mask_z0 = abs(Z_eLo - 0) < tol & ~(mask_x0 | mask_xW | mask_ym | mask_yp);

fprintf('  外边界 5 个面热电偶统计:\n');
if sum(mask_x0) > 0
    fprintf('    x=0:     n=%4d, T∈[%.2f, %.2f] K, mean=%.2f K\n', ...
        sum(mask_x0), min(T_ext_pseudo(mask_x0)), max(T_ext_pseudo(mask_x0)), mean(T_ext_pseudo(mask_x0)));
end
if sum(mask_xW) > 0
    fprintf('    x=W:     n=%4d, T∈[%.2f, %.2f] K, mean=%.2f K\n', ...
        sum(mask_xW), min(T_ext_pseudo(mask_xW)), max(T_ext_pseudo(mask_xW)), mean(T_ext_pseudo(mask_xW)));
end
if sum(mask_ym) > 0
    fprintf('    y=-L/2(入口): n=%4d, T∈[%.2f, %.2f] K, mean=%.2f K\n', ...
        sum(mask_ym), min(T_ext_pseudo(mask_ym)), max(T_ext_pseudo(mask_ym)), mean(T_ext_pseudo(mask_ym)));
end
if sum(mask_yp) > 0
    fprintf('    y=+L/2(出口): n=%4d, T∈[%.2f, %.2f] K, mean=%.2f K\n', ...
        sum(mask_yp), min(T_ext_pseudo(mask_yp)), max(T_ext_pseudo(mask_yp)), mean(T_ext_pseudo(mask_yp)));
end
if sum(mask_z0) > 0
    fprintf('    z=0:     n=%4d, T∈[%.2f, %.2f] K, mean=%.2f K\n', ...
        sum(mask_z0), min(T_ext_pseudo(mask_z0)), max(T_ext_pseudo(mask_z0)), mean(T_ext_pseudo(mask_z0)));
end

% 物理限制
T_intf_est_main    = mean(T_weak_U);
theta_contact_main = 0.80;
T_intf_L_eff_main  = T_cool + theta_contact_main * (T_intf_est_main - T_cool);
T_pipe_pseudo = max(min(T_pipe_pseudo, T_intf_L_eff_main + 5), T_cool - 5);
T_ext_pseudo  = max(min(T_ext_pseudo,  T_intf_L_eff_main + 5), T_cool - 5);

fprintf('  管壁伪监督: 范围 %.2f–%.2f K, 均值 %.2f K\n', ...
    min(T_pipe_pseudo), max(T_pipe_pseudo), mean(T_pipe_pseudo));
fprintf('  外边界伪监督: 范围 %.2f–%.2f K, 均值 %.2f K\n\n', ...
    min(T_ext_pseudo), max(T_ext_pseudo), mean(T_ext_pseudo));

%% ===== Step 6: 训练 =====
T_center = (T_cool + T_air + 80)/2;
T_half   = (T_air + 80 - T_cool)/2;
fprintf('归一化参数: T_center=%.2f K, T_half=%.2f K\n\n', T_center, T_half);

[net_L, net_U, metrics] = train_PINN_v40_nosup_v2(...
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
    idx_pipe_anchor, P_hw);                  % ★ D方案新增两个参数

save('Workspace_v40_nosup_v2_TrainResults.mat');

% ★ 20261109：此 toc 对应 line 23 的 tic，口径 = 配点 + FEM 预计算 + 训练 + 存盘
%   （纯训练耗时见训练函数末尾的"★ 纯训练耗时"打印，论文成本表用那个数）
t_total = toc;
fprintf('★ 全流程总耗时: %.1f s（含配点生成 + FEM(Hausen) 预计算 + 训练 + 存盘）\n', t_total);

% %% ===== 评估 =====
% T_interface_est_eval = mean(T_weak_U);
% z_n_L_eval   = Z(idx_int_L) / H;
% z_min_L_eval = min(z_n_L_eval);
% z_max_L_eval = max(z_n_L_eval);
% fprintf('\n★ 评估常量: T_intf_est=%.2f K, z_min_L=%.4f, z_max_L=%.4f\n', ...
%     T_interface_est_eval, z_min_L_eval, z_max_L_eval);
%
% fprintf('\n=== 生成 PINN 预测 ===\n');
% T_pinn = zeros(1, N);
% is_lower_side = Z < H;  idx_lower = find(is_lower_side);
% feat_lower = build_features_lower(X(idx_lower), Y(idx_lower), Z(idx_lower), pipe_xc, W, L, H, D, n);
% T_lower = predict_T_L(net_L, dlarray(feat_lower, 'CB'), ...
%     T_cool, T_interface_est_eval, T_half, z_min_L_eval, z_max_L_eval);
% T_pinn(idx_lower) = extractdata(T_lower);
%
% is_upper_side = Z >= H;  idx_upper = find(is_upper_side);
% feat_upper = build_features_upper(X(idx_upper), Y(idx_upper), Z(idx_upper), W, L, H);
% T_upper = predict_T_U(net_U, dlarray(feat_upper, 'CB'), T_interface_est_eval, T_half);
% T_pinn(idx_upper) = extractdata(T_upper);
%
% fprintf('  ★ 下板预测: min=%.2f, max=%.2f, mean=%.2f K\n', ...
%     min(T_pinn(idx_lower)), max(T_pinn(idx_lower)), mean(T_pinn(idx_lower)));
% fprintf('  ★ 上板预测: min=%.2f, max=%.2f, mean=%.2f K\n\n', ...
%     min(T_pinn(idx_upper)), max(T_pinn(idx_upper)), mean(T_pinn(idx_upper)));
%
% err = abs(T_pinn(:) - T_fem(:));
% fprintf('=== 与 FEM 的误差 ===\n');
% fprintf('  整体: 平均=%.4f K, 中位数=%.4f K, 最大=%.4f K\n', ...
%     mean(err), median(err), max(err));
% fprintf('  下板内点:   %.4f K\n', mean(err(idx_int_L)));
% fprintf('  下板管壁:   %.4f K\n', mean(err(idx_pipe_L)));
% fprintf('  下板外边界: %.4f K\n', mean(err(idx_ext_L)));
% fprintf('  界面:       %.4f K\n', mean(err(idx_intf_all)));
% fprintf('  上板外边界: %.4f K\n', mean(err(idx_ext_U)));
% fprintf('  上板内点:   %.4f K\n\n', mean(err(idx_int_U)));
%
% visualize_v34(X, Y, Z, T_fem, T_pinn, err, mesh, W, L, H, ...
%     metrics.loss_history, pipe_xc, ...
%     idx_int_L, idx_int_U, idx_pipe_L, idx_ext_L, idx_ext_U, idx_intf_all, ...
%     net_L, net_U, D, n, T_center, T_half, ...
%     T_cool, T_interface_est_eval, z_min_L_eval, z_max_L_eval, ...
%     metrics.loss_normalized_history, metrics.loss_phys_history);

%20261006
evaluate_snapshot_v5;

save('Workspace_v40_nosup_v2.mat');
fprintf('程序运行完成！\n');
end

%% ===== FaceLoad 回调说明 =====
% h_local / tb_local 已改为同文件夹下的独立文件 h_local.m / tb_local.m
% （包装 hausenBC）。独立文件在整文件运行、分节/F9 运行、代码合并进
% 其他脚本等所有情形下都能被解析；请勿把它们删回文件末尾局部函数。
