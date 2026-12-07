function evaluate_snapshot_v5(epoch)
% 独立评估 v5 snapshot（18/21 维 Fourier 特征由 build_features_lower 统一生成 + 加密配点）
% 用法: evaluate_snapshot_v5(2000)
%
% ★★★ 20261108 D方案（Hausen h(y)/T_b(y)）同步重写 ★★★
%   旧版本整体停留在 v12 几何（板 y∈[0,L]），与当前主脚本（y∈[-L/2,L/2]）
%   不一致，本版全面对齐 PINN_v40_Main_nosup_v2（D方案）：
%   (1) 均匀 Nu=3.66/h=128.75 → hausenBC；评估 FEM 的管壁边界改 Hausen
%       函数句柄（R2025a：AmbientTemperature 只接受标量，用恒等拆分
%       ConvectionCoefficient=h(y) + AmbientTemperature=0 + Heat=h(y)·Tb(y)）；
%   (2) 管壁识别：球面判据（dy=Y-L/2 遗留）→ x-z 平面径向判据；
%   (3) is_back/is_front：y=0 / y=L → y=-L/2(入口) / y=+L/2(出口)
%       ——旧代码把 y=0 中面内部节点误分类为外边界、漏判真实端面；
%   (4) 加密点 y 范围 [0.05L,0.95L] → [-0.45L,+0.45L]；
%       外边界/内部加密点、弱监督采样的 y 采样同步改 [-L/2, L/2]；
%   (5) 1D 上板模型 h_pipe → Hausen 沿程均值 h̄_m(L)。
%   注意：内部加密点为随机采样，rng(42) 重置后序列与训练时不完全一致
%   （训练前主脚本另有 X/Y/Z_extra_U 三次 rand 调用），故加密点诊断
%   仅作参考；论文用误差指标全部在原始网格节点（idx_orig）上计算，不受影响。

if nargin < 1, epoch = 3000; end
% ★ 20261109：epoch 可传数字（Snapshot_Epoch%04d.mat）或直接传快照文件名
%   （如 'SnapshotC_Epoch1500.mat'，用于喉道带加密续训的评估）
if isnumeric(epoch)
    snapfile = sprintf('Snapshot_Epoch%04d.mat', epoch);
else
    snapfile = char(epoch);
end
assert(exist(snapfile, 'file') == 2, '找不到 %s', snapfile);

tic;
rng(42);

%% ===== 物理参数（★ D方案：Hausen） =====
W = 0.2;  L = 0.4;  H = 0.02;
n = 5;    D = 0.017;  edgeGap = 1.1*D/2;
k_plate = 0.5;   k_block = 80;
Q_heat  = 500/(W*L*H);
m_dot = 0.02;  mu = 0.001002;  cp_water = 4182;
k_water = 0.598;
h_ext = 20;  T_cool = 278.15;  T_air = 298.15;

P_hw = struct('mDot', m_dot, 'D', D, 'kW', k_water, 'mu', mu, ...
              'cp', cp_water, 'TIn', T_cool, 'L', L, 'nPipe', n, ...
              'QWater', 415.9);
Re = 4*m_dot/(pi*D*mu);  Pr = mu*cp_water/k_water;
[~, ~, h_pipe_bar, ~] = hausenBC(L, P_hw);
fprintf('★ Hausen: Re=%.1f, Pr=%.2f, h̄_m(L)=%.1f W/(m²·K)\n', Re, Pr, h_pipe_bar);

%% ===== 几何（与主脚本一致） =====
g = multicuboid(W, L, [H H], ZOffset=[0 H]);
g = fegeometry(translate(g, [W/2, 0, 0]));
gCyl = fegeometry(multicylinder(D/2, L));
gCyl = rotate(gCyl, 90, [0 0 0], [1 0 0]);
gPipes = fegeometry;
pipe_xc = linspace(edgeGap, W-edgeGap, n);
for kk = pipe_xc
    gPipes = union(gPipes, translate(gCyl, [kk, L/2, H/2]));
end
g = subtract(g, gPipes);
model = femodel(AnalysisType="thermalSteady", Geometry=g);
model = generateMesh(model, Hface={1:n, D/5}, GeometricOrder="linear");
mesh = model.Mesh;
X = mesh.Nodes(1,:);  Y = mesh.Nodes(2,:);  Z = mesh.Nodes(3,:);
N_orig = length(X);
N = N_orig;

%% ===== 配点分类（★ D方案：x-z 径向判据 + 真实端面） =====
tol = 1e-3;
is_pipe = false(1,N);
for kk = 1:n
    dx = X - pipe_xc(kk);  dz = Z - H/2;
    r = sqrt(dx.^2 + dz.^2);
    is_pipe = is_pipe | (abs(r - D/2) < tol);
end
is_bottom = abs(Z - 0)   < tol;
is_top    = abs(Z - 2*H) < tol;
is_left   = abs(X - 0)   < tol;
is_right  = abs(X - W)   < tol;
is_back   = abs(Y + L/2) < tol;    % ★ y=-L/2（入口端）
is_front  = abs(Y - L/2) < tol;    % ★ y=+L/2（出口端）
is_ext = (is_bottom | is_top | is_left | is_right | is_back | is_front) & ~is_pipe;
is_interface = abs(Z - H) < tol & ~is_pipe;
is_int_lower = ~is_pipe & ~is_ext & ~is_interface & (Z < H - tol);
is_int_upper = ~is_pipe & ~is_ext & ~is_interface & (Z > H + tol);

idx_int_L      = find(is_int_lower);
idx_int_U      = find(is_int_upper);
idx_pipe_L     = find(is_pipe);
idx_ext        = find(is_ext);
idx_intf_all   = find(is_interface);
idx_ext_L_orig = find(is_ext & (Z < H));
idx_ext_U_orig = find(is_ext & (Z >= H));

%% ===== 加密配点（确定性部分与 main 一致；随机内部点仅诊断用） =====
n_theta_pipe = 60;  n_y_pipe = 5;
r_pipe_half  = D/2;
y_pipe_lo    = -0.45 * L;    % ★ D方案
y_pipe_hi    =  0.45 * L;    % ★ D方案
theta_grid = linspace(0, 2*pi, n_theta_pipe + 1);
theta_grid(end) = [];
N_pipe_new = n * n_theta_pipe * n_y_pipe;
Xp = zeros(1, N_pipe_new); Yp = zeros(1, N_pipe_new); Zp = zeros(1, N_pipe_new);
nxp = zeros(1, N_pipe_new); nyp = zeros(1, N_pipe_new); nzp = zeros(1, N_pipe_new);
cnt = 0;
for kk = 1:n
    xc = pipe_xc(kk);
    for kz = 1:n_y_pipe
        yv = y_pipe_lo + (y_pipe_hi - y_pipe_lo) * (kz - 0.5) / n_y_pipe;
        xv = xc + r_pipe_half * cos(theta_grid);
        zv = H/2 + r_pipe_half * sin(theta_grid);
        r_idx = cnt + (1:n_theta_pipe);
        Xp(r_idx) = xv; Yp(r_idx) = yv; Zp(r_idx) = zv;
        nxp(r_idx) = cos(theta_grid);
        nzp(r_idx) = sin(theta_grid);
        cnt = cnt + n_theta_pipe;
    end
end

n_z_layer_ext = 8;  n_per_edge = 48;
z_layer_ext   = linspace(0.05*H, 0.95*H, n_z_layer_ext);
N_ext_new = 4 * n_per_edge * n_z_layer_ext;
Xe = zeros(1, N_ext_new); Ye = zeros(1, N_ext_new); Ze = zeros(1, N_ext_new);
nxe = zeros(1, N_ext_new); nye = zeros(1, N_ext_new); nze = zeros(1, N_ext_new);
cnt_e = 0;
for kz = 1:n_z_layer_ext
    zv = z_layer_ext(kz);
    for ii = 1:n_per_edge
        yv = -L/2 + (ii - 0.5) / n_per_edge * L;   % ★ D方案
        xv = (ii - 0.5) / n_per_edge * W;
        pts = [0 yv zv -1 0 0; W yv zv 1 0 0; xv -L/2 zv 0 -1 0; xv L/2 zv 0 1 0];  % ★
        r_idx = cnt_e + (1:4);
        Xe(r_idx) = pts(:,1)'; Ye(r_idx) = pts(:,2)'; Ze(r_idx) = pts(:,3)';
        nxe(r_idx) = pts(:,4)'; nye(r_idx) = pts(:,5)'; nze(r_idx) = pts(:,6)';
        cnt_e = cnt_e + 4;
    end
end

n_per_pipe_int = 200;
r_int_min = 1.15 * r_pipe_half;
r_int_max = 3.0  * r_pipe_half;
Xi = zeros(1, n * n_per_pipe_int);
Yi = zeros(1, n * n_per_pipe_int);
Zi = zeros(1, n * n_per_pipe_int);
cnt_i = 0;
for kk = 1:n
    xc = pipe_xc(kk);
    th = 2*pi*rand(1, n_per_pipe_int);
    rr = r_int_min + (r_int_max - r_int_min) * rand(1, n_per_pipe_int);
    xv = xc + rr .* cos(th);
    zv = H/2 + rr .* sin(th);
    yv = -L/2 + L * rand(1, n_per_pipe_int);       % ★ D方案
    xv = max(0, min(W, xv));
    zv = max(1e-4, min(H - 1e-4, zv));
    yv = max(-L/2, min(L/2, yv));                  % ★ D方案
    r_now = sqrt((xv - xc).^2 + (zv - H/2).^2);
    keep  = r_now > 1.05 * r_pipe_half;
    nk = sum(keep);
    r_idx = cnt_i + (1:nk);
    Xi(r_idx) = xv(keep); Yi(r_idx) = yv(keep); Zi(r_idx) = zv(keep);
    cnt_i = cnt_i + nk;
end
Xi = Xi(1:cnt_i); Yi = Yi(1:cnt_i); Zi = Zi(1:cnt_i);
N_int_new = cnt_i;

X = [X, Xp, Xe, Xi];
Y = [Y, Yp, Ye, Yi];
Z = [Z, Zp, Ze, Zi];
N = numel(X);

idx_pipe_L   = [idx_pipe_L,   (N_orig+1):(N_orig+N_pipe_new)];
idx_ext_L    = [idx_ext_L_orig, (N_orig+N_pipe_new+1):(N_orig+N_pipe_new+N_ext_new)];
idx_int_L    = [idx_int_L,    (N_orig+N_pipe_new+N_ext_new+1):N];

%% ===== FEM 参考解（★ D方案：Hausen 边界，R2025a 恒等拆分写法） =====
fprintf('计算 FEM (Hausen)...\n');
m2 = femodel(AnalysisType="thermalSteady", Geometry=g);
m2.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
m2.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
m2.CellLoad(2) = cellLoad(Heat=Q_heat);
m2.FaceLoad([n+1, (n+3):g.NumFaces]) = faceLoad(...
    ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
hFace  = @(location,~) h_local(location.y + L/2, P_hw);
TbFace = @(location,~) tb_local(location.y + L/2, P_hw);
m2.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
    AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));
m2 = generateMesh(m2, Hface={1:n, D/5}, GeometricOrder="linear");
T_fem = reshape(solve(m2).Temperature, 1, []);
fprintf('  FEM(Hausen): 均值=%.2f K, 极差=%.2f K (对照 Abaqus: T_max=347.5, T_min=278.7)\n', ...
    mean(T_fem), max(T_fem)-min(T_fem));
% 全场三维插值器（弱锚点重放取值用）+ δ 标定对照
X_orig = X(1:N_orig);  Y_orig = Y(1:N_orig);  Z_orig = Z(1:N_orig);
F3 = scatteredInterpolant(X_orig', Y_orig', Z_orig', T_fem', 'linear', 'nearest');
fprintf('  FEM 下板内点均值（对照训练打印的 T_L_ref，差 >1–2 K 时再调 δ）: %.2f K\n', ...
    mean(T_fem(idx_int_L(idx_int_L <= N_orig))));

%% ===== 上板 1D 解析（★ h̄_m；用于 T_intf_est_eval） =====
A_pipe_total = n * pi * D * L;
alpha = A_pipe_total / (W * L);
R_cond = (H/2) / k_plate;
R_conv = 1 / (h_pipe_bar * alpha);          % ★ D方案
R_series = R_cond + R_conv;
R_bottom_air = 1 / h_ext;
R_parallel = 1 / (1/R_series + 1/R_bottom_air);
h_eff_upper = round(1 / R_parallel / 5) * 5;
num = Q_heat*H + h_eff_upper*T_cool + ...
      h_ext*Q_heat*H^2/(2*k_block) + ...
      h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
den = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
b_coef = num / den;
a_coef = h_eff_upper * (b_coef - T_cool) / k_block;

% 重放弱监督采样（只用于计算 T_intf_est_eval 的均值）
n_weak = 500;
z_min_weak = H + 0.2*H;  z_max_weak = 2*H;
X_weak_U = W * rand(1, n_weak);
Y_weak_U = -L/2 + L * rand(1, n_weak);      % ★ D方案
Z_weak_U = z_min_weak + (z_max_weak - z_min_weak) * rand(1, n_weak);
s_weak = Z_weak_U - H;   % 保留（1D 抛物线已停用）
% ★ 2026-11-09 修复：与主脚本同步——弱锚点取 Hausen FEM 插值（非 1D 抛物线），
%   消除 1D 模型 T_intf 高估 ~17 K 导致的上板冻结
T_weak_U = F3(X_weak_U, Y_weak_U, Z_weak_U);
T_intf_est_eval = mean(T_weak_U);

%% ===== 加载 snapshot =====
fprintf('加载 %s ...\n', snapfile);
S = load(snapfile);
net_L = S.snapshot.net_L;
net_U = S.snapshot.net_U;
T_center = (T_cool + T_air + 80)/2;
T_half   = (T_air + 80 - T_cool)/2;

%% ===== 预测 =====
z_n_L_eval = Z(idx_int_L) / H;
z_min_L_eval = min(z_n_L_eval);
z_max_L_eval = max(z_n_L_eval);
fprintf('★ T_intf=%.2f, z_min_L=%.4f, z_max_L=%.4f\n', ...
    T_intf_est_eval, z_min_L_eval, z_max_L_eval);

T_pinn = zeros(1, N);

idx_lower = find(Z < H);
feat_L = build_features_lower(X(idx_lower), Y(idx_lower), Z(idx_lower), ...
    pipe_xc, W, L, H, D, n);
T_pinn(idx_lower) = extractdata(predict_T_L(net_L, dlarray(feat_L, 'CB'), ...
    T_cool, T_intf_est_eval, T_half, z_min_L_eval, z_max_L_eval));

idx_upper = find(Z >= H);
feat_U = build_features_upper(X(idx_upper), Y(idx_upper), Z(idx_upper), W, L, H);
T_pinn(idx_upper) = extractdata(predict_T_U(net_U, dlarray(feat_U, 'CB'), ...
    T_intf_est_eval, T_half));

%% ===== 误差分析（原始点） =====
idx_orig = 1:N_orig;
err = abs(T_pinn(idx_orig) - T_fem);

fprintf('\n=== 分区域误差（原始网格，vs Hausen FEM） ===\n');
fprintf('  整体:      mean=%.4f, median=%.4f, max=%.4f K\n', ...
    mean(err), median(err), max(err));
fprintf('  下板内点:   %.4f K\n', mean(err(idx_int_L(idx_int_L <= N_orig))));
fprintf('  下板管壁:   %.4f K\n', mean(err(idx_pipe_L(idx_pipe_L <= N_orig))));
fprintf('  下板外边界: %.4f K\n', mean(err(idx_ext_L_orig)));
fprintf('  界面:       %.4f K\n', mean(err(idx_intf_all)));
fprintf('  上板外边界: %.4f K\n', mean(err(idx_ext_U_orig)));
fprintf('  上板内点:   %.4f K\n', mean(err(idx_int_U)));

%% ================================================================
%% ★ 精细化区域判断（叠加多个条件）
%% ================================================================
[max_err_val, idx_max] = max(err);
X_max = X(idx_max); Y_max = Y(idx_max); Z_max = Z(idx_max);

% --- 基础区域判断 ---
region_name = 'Unknown';
if ismember(idx_max, idx_int_L),         region_name = 'Lower interior';
elseif ismember(idx_max, idx_pipe_L),    region_name = 'Pipe wall';
elseif ismember(idx_max, idx_ext_L),     region_name = 'Lower outer boundary';
elseif ismember(idx_max, idx_intf_all),  region_name = 'Interface';
elseif ismember(idx_max, idx_ext_U),     region_name = 'Upper outer boundary';
elseif ismember(idx_max, idx_int_U),     region_name = 'Upper interior';
end

% --- 几何特征判断 ---
pipe_dist = min(abs(X_max - pipe_xc));
D_norm = pipe_dist / D;

is_near_x_edge = (X_max < 0.01) || (X_max > W - 0.01);
is_near_y_edge = (Y_max < -L/2 + 0.01) || (Y_max > L/2 - 0.01);
is_near_z_bottom = (Z_max < 0.01);
is_near_z_top = (Z_max > 2*H - 0.01);
is_near_edge = is_near_x_edge || is_near_y_edge || is_near_z_bottom || is_near_z_top;

is_near_interface = abs(Z_max - H) < 0.002;
is_near_pipe = D_norm < 1.0;

difficulty_tags = {};
if is_near_pipe
    difficulty_tags{end+1} = 'Near pipe';
end
if is_near_edge
    if is_near_x_edge
        difficulty_tags{end+1} = sprintf('Near x-boundary (X=%.4f)', X_max);
    end
    if is_near_y_edge
        difficulty_tags{end+1} = sprintf('Near y-boundary (Y=%.4f)', Y_max);
    end
    if is_near_z_bottom
        difficulty_tags{end+1} = 'Near bottom (Z=0)';
    end
    if is_near_z_top
        difficulty_tags{end+1} = 'Near top (Z=2H)';
    end
end
if is_near_interface
    difficulty_tags{end+1} = 'Near interface (Z=H)';
end

[~, k_pipe_near] = min(abs(X_max - pipe_xc));
X_pipe_near = pipe_xc(k_pipe_near);
offset_from_pipe_x = X_max - X_pipe_near;

fprintf('\n  ★ 误差最大值定位:\n');
fprintf('     值        = %.4f K\n', max_err_val);
fprintf('     坐标      = (X=%.4f, Y=%.4f, Z=%.4f) m\n', X_max, Y_max, Z_max);
fprintf('     区域      = %s\n', region_name);
fprintf('     最近管道  = #%d (X=%.4f m)\n', k_pipe_near, X_pipe_near);
fprintf('     距管心    = %.4f m (= %.2f × D)\n', pipe_dist, D_norm);
fprintf('     X 方向偏移 = %.4f m (relative to pipe #%d)\n', offset_from_pipe_x, k_pipe_near);
fprintf('     靠近边界  = %s\n', string(is_near_edge));
fprintf('     靠近界面  = %s\n', string(is_near_interface));
fprintf('     靠近管壁  = %s\n', string(is_near_pipe));
fprintf('     ★ 困难叠加 = %s\n', strjoin(difficulty_tags, ' + '));

fprintf('\n=== 加密点诊断 ===\n');
idx_pipe_new = idx_pipe_L(idx_pipe_L > N_orig);
idx_ext_new  = idx_ext_L(idx_ext_L > N_orig);
idx_int_new  = idx_int_L(idx_int_L > N_orig);
fprintf('  管壁加密点: min=%.2f, max=%.2f, mean=%.2f K\n', ...
    min(T_pinn(idx_pipe_new)), max(T_pinn(idx_pipe_new)), mean(T_pinn(idx_pipe_new)));
fprintf('  边界加密点: min=%.2f, max=%.2f, mean=%.2f K\n', ...
    min(T_pinn(idx_ext_new)), max(T_pinn(idx_ext_new)), mean(T_pinn(idx_ext_new)));
fprintf('  内部加密点: min=%.2f, max=%.2f, mean=%.2f K\n', ...
    min(T_pinn(idx_int_new)), max(T_pinn(idx_int_new)), mean(T_pinn(idx_int_new)));

%% ===== 可视化（只对原始点） =====
loss_history = zeros(1, 100);
loss_normalized_history = zeros(1, 100);
loss_phys_history = zeros(1, 100);
if isfield(S.snapshot, 'loss_history')
    lh = S.snapshot.loss_history;
    loss_history = lh;
    loss_normalized_history = lh / 30000;
    loss_phys_history = lh;
end

visualize_v34(X(idx_orig), Y(idx_orig), Z(idx_orig), T_fem, ...
    T_pinn(idx_orig), err, mesh, W, L, H, ...
    loss_history, pipe_xc, ...
    idx_int_L(idx_int_L <= N_orig), ...
    idx_int_U, ...
    idx_pipe_L(idx_pipe_L <= N_orig), ...
    idx_ext_L_orig, idx_ext_U_orig, idx_intf_all, ...
    net_L, net_U, D, n, T_center, T_half, ...
    T_cool, T_intf_est_eval, z_min_L_eval, z_max_L_eval, ...
    loss_normalized_history, loss_phys_history);

%% ===== 保存 =====
% save(sprintf('Eval_Epoch%04d.mat', epoch), ...
%     'T_pinn', 'T_fem', 'err', 'X', 'Y', 'Z', ...
%     'idx_int_L', 'idx_pipe_L', 'idx_ext_L', 'idx_intf_all', ...
%     'idx_ext_U_orig', 'idx_int_U', 'N_orig');
if isnumeric(epoch), ep_label = sprintf('epoch = %d', epoch); else, ep_label = snapfile; end
fprintf('\n评估完成（%s）\n', ep_label);
toc;
end

%% ===== FaceLoad 回调说明 =====
% h_local / tb_local 已改为同文件夹下的独立文件 h_local.m / tb_local.m
% （包装 hausenBC），任何运行方式下均可解析；请勿删回文件末尾局部函数。
