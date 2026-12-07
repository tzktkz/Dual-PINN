function run_M2_inverse
% =========================================================================
% run_M2_inverse.m —— M2 反问题演示：从稀疏“热电偶”测量反演未知热源强度
% ★ v2（20261205）：新增 δ_cal 标定（Step 5.5b）——首跑无标定时 1D 锚点
%   水平偏高 ~16 K，q 反向漂移；v2.1：RESULTS 汇总改为 ic==1 直接赋值，
%   修复"Subscripted assignment between dissimilar structures"（v1 跑完
%   q120 后在 RESULTS(1)=R 处崩溃、q080 未执行）。
%   水平偏差 +16 K 使 q 在冷侧-only 测量下反向漂移（q→0.69@q_true=1.2，
%   TL/TU 同步下掉）；标定后锚点水平在 q=1 与训练口径一致，q 梯度方向正确。
% ★ v3（20261205）：两阶段"先辨识、后精修"。v2 联合优化仍欠收敛（q 冲到
%   1.055 后随网络 warmup 结束被抢拟合、滑回 0.978——L_meas 击穿噪声地板
%   σ²=0.25 后 q 梯度消失，且物理项把 q 拉回标称）。改为：
%   Stage A-0 网格扫描（冻网、仅 L_meas）→ Stage A 冻网只更新 q（300 ep）
%   → Stage B 锁定 q、满权重精修网络（1200 ep）。新增配置 N_STAGE_A /
%   Q_SCAN_GRID；M2_ROW 增加 qA（Stage A 锁定值）与扫描最小值。
% ★ v4（20261205）：两点调试标定（two-point commissioning calibration）。
%   v3 实测不对称：q̂120=1.2467（+3.9%）但 q̂080=1.02（真值 0.8，+27.5%）。
%   联立两条扫描曲线解出根因=快照在管冠测点的系统性冷偏差（≈3–4 K，
%   与 M8d 诊断的无锚韧带最大误差区同址）+ 模型/真实增益失配 r≈1.76。
%   两者均为建模期可知量：在 q=0.9/1.0 两个【已知】调试载荷下各解一次
%   FEM（测试载荷 0.8/1.2 均在标定区间之外），对 32 个测点做仿射校正
%   T̂=a·p+b（底面点 Δp=0 自动退化为纯偏置），随 F_cal 传入 train/loss。
% -------------------------------------------------------------------------
% 场景（答复信 M2 第二演示，reviewer: "a valuable second demonstration"）：
%   冷却板在【未知】载荷 q_true·500 W 下运行。模型手中只有：
%     · 已训练快照 Snapshot_Epoch3000.mat（在标称 500 W、稠密锚点下训得）；
%     · 32 个稀疏热电偶读数（管冠 20 点 + 底面 12 点，σ=0.5 K 噪声，
%       全部位于下板冷侧——上板热侧没有任何传感器）；
%     · 物理模型（PDE/边界/1D 解析），其中热源强度 q_mult 作为可学习标量。
%   任务：微调网络同时辨识 q_mult → Q̂，并重建全场温度。
%   对照基线：纯数据驱动网络在此 regime 下目标恒零不可训练（Table R6），
%   且 32 个标签已低于 Table R6b 的 1% 档（38 标签）崩溃阈值。
%
% 与生产链的口径关系：
%   · 几何/配点/分类/加密/法向 = PINN_v40_Main_nosup_v2 Steps 1–4 逐行复制
%     （rng(42) 调用顺序一致，配点与训练集完全相同）；
%   · 真值 FEM：生产 Step 5 的 Hausen 写法，CellLoad 与 QWater 同步乘 q_true
%     （与 run_M3_Qheat 同口径）——只用于生成“实验”测量与最终评分，
%     反演过程本身不接触任何 Q_true 信息；
%   · 训练 = train_M2_inverse.m（生产 train 最小修改副本：快照初始化 +
%     q_mult 可学习 + 满权重微调 + weak/pipe_data/outer_data 置零）；
%   · 损失 = loss_M2_inverse.m（生产 loss 最小修改副本：T_intf_est/T_L_ref
%     由 1D 解析随 q 即时计算、上板 PDE 源项×q_mult、T_b 仿射修正、+L_meas）；
%   · 评分 = evaluate_snapshot_v5 的区域误差口径（原始网格节点）。
%
% 用法：把本文件与 train_M2_inverse.m、loss_M2_inverse.m 一起放进生产文件夹
%   （需同目录已有 hausenBC.m / h_local.m / tb_local.m / calc_theta_L.m /
%   build_features_lower.m / build_features_upper.m / predict_T_L.m /
%   predict_T_U.m / Snapshot_Epoch3000.mat），运行 run_M2_inverse。
%   ★ 运行前请确认 Snapshot_Epoch3000.mat 是基线 A_full 快照
%     （与 baseline_A_full_backup 核对），不要用 M1 消融组快照。
% 耗时：每工况约 10 s FEM + 1500 epoch 微调（云 CPU ≈ 35–40 min，
%   GPU 笔记本 ≈ 12–15 min）；默认两个工况（q_true=1.2 / 0.8）。
% 产物：命令行 M2_ROW 行（填答复信用）+ M2_inverse_q120.mat / _q080.mat
%   + Snapshot_M2INV_q120_Epoch*.mat（微调快照，不影响生产文件）。
% =========================================================================

clear; clc; close all; tic;
rng(42);

%% ===== Step 0: 实验配置 =====
Q_TRUE_LIST = [1.2, 0.8];     % 未知真实载荷倍率（可裁成 [1.2] 省一半时间）
N_EPOCHS    = 1500;           % 总代数（v3：Stage A 辨识 + Stage B 精修）
N_STAGE_A   = 300;            % ★ v3：Stage A 冻网辨识 q 的代数（Stage B = 1200）
Q_SCAN_GRID = 0.60:0.02:1.40; % ★ v3：Stage A-0 网格扫描（冻网、仅 L_meas、纯前向）
Q_COMM      = [0.9, 1.0];     % ★ v4：两点调试标定的已知载荷（测试载荷须在区间外）
SIGMA_CAL   = 0.1;            % ★ v4：调试读数噪声（时均后）标准差 [K]
LR_Q        = 1e-3;           % q_mult 的 adam 学习率
SIGMA_MEAS  = 0.5;            % 热电偶噪声标准差 [K]
POST_EVAL_ONLY = true;%false;       % ★ v4.1：true=事后评估模式（不训练，~3 min）——
%   从 M2_inverse_qXXX.mat 取 q̂、从 Snapshot_M2INV_qXXX_Epoch1500.mat 取微调
%   网络，输出三态对比：before(标称锚) / frozen(冻结网+重锚定 q̂，数字孪生主
%   口径) / tuned(微调网+重锚定 q̂)。M2_ROW 增加 MAE_frozen/intf_frozen/
%   Tmax_frozen 三列，另存 M2_inverse_qXXX_posteval.mat（不覆盖原文件）。
%   用途：v4 实测微调把 L_meas 压到噪声地板(0.033=σ/denom)后无测点区域
%   轻微失真（q120 全场 MAE 5.98→7.00），答复信主口径用冻结重锚定态。
SNAP_FILE   = 'Snapshot_Epoch3000.mat';

fprintf('================ M2 反问题演示 ================\n');
fprintf('未知量: 热源倍率 q（Q = q×500 W）；初值 q=1.0（标称）\n');
fprintf('信息源: 32 个冷侧热电偶（管冠20+底面12, σ=%.1f K）+ 物理约束\n', SIGMA_MEAS);
fprintf('工况: %s\n\n', mat2str(Q_TRUE_LIST));

%% ===== Step 1: 物理参数（与生产逐行一致） =====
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
fprintf('★ Hausen: Re=%.1f, Pr=%.2f, h̄_m(L)=%.1f W/(m²·K)\n\n', Re, Pr, h_pipe_bar);

%% ===== Step 2: 几何（与生产逐行一致） =====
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
N = length(X);

%% ===== Step 3: 配点分类（与生产逐行一致） =====
tol = 1e-3;
is_pipe = false(1,N);
for kk = 1:n
    dx = X - pipe_xc(kk);  dz = Z - H/2;
    r = sqrt(dx.^2 + dz.^2);
    is_pipe = is_pipe | (abs(r - D/2) < tol);
end
is_bottom = abs(Z - 0)      < tol;
is_top    = abs(Z - 2*H)    < tol;
is_left   = abs(X - 0)      < tol;
is_right  = abs(X - W)      < tol;
is_back   = abs(Y + L/2)    < tol;
is_front  = abs(Y - L/2)    < tol;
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
idx_ext_L_orig = idx_ext_L;          % ★ 评分用（加密前的原始网格节点）
idx_ext_U_orig = idx_ext_U;

n_extra_U = 2000;
X_extra_U = W * rand(1, n_extra_U);
Y_extra_U = (-L/2) + L * rand(1, n_extra_U);
Z_extra_U = H + 0.95*H * rand(1, n_extra_U) + 0.025*H;

%% ===== Step 3.5: 配点加密（与生产逐行一致） =====
N_orig = N;

n_theta_pipe = 60;  n_y_pipe = 5;
r_pipe_half  = D/2;
y_pipe_lo    = -0.45 * L;  y_pipe_hi = 0.45 * L;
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
            0    yv   zv  -1  0  0;
            W    yv   zv   1  0  0;
            xv  -L/2 zv   0 -1  0;
            xv   L/2 zv   0  1  0 ];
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

nx_extra = [nx_pipe_new, nx_ext_new, zeros(1, n_int_new)];
ny_extra = [ny_pipe_new, ny_ext_new, zeros(1, n_int_new)];
nz_extra = [nz_pipe_new, nz_ext_new, zeros(1, n_int_new)];
clear X_pipe_new Y_pipe_new Z_pipe_new X_ext_new Y_ext_new Z_ext_new ...
      X_int_new  Y_int_new  Z_int_new  nx_pipe_new ny_pipe_new nz_pipe_new ...
      nx_ext_new ny_ext_new nz_ext_new

%% ===== Step 4: 法向量（与生产逐行一致） =====
nx = zeros(1,N); ny = zeros(1,N); nz = zeros(1,N);
nx(is_left) = -1; nx(is_right) = 1;
ny(is_back) = -1; ny(is_front) = 1;
nz(is_bottom) = -1; nz(is_top) = 1;
for kk = 1:n
    dx = X - pipe_xc(kk);  dz = Z - H/2;
    r = sqrt(dx.^2 + dz.^2);
    mm = abs(r - D/2) < tol;
    r_safe = max(r, 1e-8);
    nx(mm) = dx(mm)./r_safe(mm);  ny(mm) = 0;  nz(mm) = dz(mm)./r_safe(mm);
end
nx(isnan(nx)) = 0;  ny(isnan(ny)) = 0;  nz(isnan(nz)) = 0;
nx(N_orig+1:N) = nx_extra;  ny(N_orig+1:N) = ny_extra;  nz(N_orig+1:N) = nz_extra;

%% ===== Step 5.5: 1D 上板模型（标称 Q，与生产逐行一致；h_eff 取整口径） =====
A_pipe_total = n * pi * D * L;
alpha = A_pipe_total / (W*L);
R_cond = (H/2) / k_plate;  R_conv = 1 / (h_pipe_bar * alpha);
R_series = R_cond + R_conv;  R_bottom_air = 1 / h_ext;
R_parallel = 1 / (1/R_series + 1/R_bottom_air);
h_eff_upper = round(1 / R_parallel / 5) * 5;
num = Q_heat*H + h_eff_upper*T_cool + h_ext*Q_heat*H^2/(2*k_block) + ...
      h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air;
den = h_eff_upper + h_ext*h_eff_upper*H/k_block + h_ext;
b_coef = num / den;  a_coef = h_eff_upper * (b_coef - T_cool) / k_block;
fprintf('1D 上板(标称): h_eff,upper=%.1f, T_interface(q=1)=%.2f K\n\n', h_eff_upper, b_coef);

% 1D 界面温度随 q 的解析句柄（评估期用；b_coef 对 Q 仿射）
b1D = @(qm) ((qm*Q_heat)*H + h_eff_upper*T_cool + h_ext*(qm*Q_heat)*H^2/(2*k_block) + ...
             h_ext*h_eff_upper*T_cool*H/k_block + h_ext*T_air) / den;

%% ===== Step 5.5b: 1D 锚点的标称偏差标定 δ_cal（★ v2 修复的关键） =====
% 首跑教训：无标定时 1D 锚点水平偏高 ~16 K（= Table 8 已量化的结构偏差），
% 相当于 +130 W 等效载荷，冷侧-only 测量下 q 反向漂移（q→0.69@q_true=1.2）。
% δ_cal 用训练时同一 FEM(500 W) 标定：生产链 T_interface_est = mean(T_weak_U)
% （500 个上板弱锚点的 FEM 插值均值）。这是建模期已知量（手稿 §3.7 的 δ 校正
% 同一机制），反演场景不使用 Q_true 的任何信息。
T_INTF_CAL = 340.19;   % 回退值：基线训练的 T_interface_est
try
    Wcal = load('Workspace_v40_nosup_v2.mat', 'T_weak_U');
    T_INTF_CAL = mean(Wcal.T_weak_U);
    fprintf('δ_cal 标定源: Workspace_v40_nosup_v2.mat → mean(T_weak_U) = %.4f K\n', T_INTF_CAL);
catch
    fprintf('δ_cal 标定源: Workspace 不可用，用回退值 %.2f K\n', T_INTF_CAL);
end
DELTA_CAL = b_coef - T_INTF_CAL;
fprintf('★ 1D 锚点标定: b_coef(q=1)=%.2f K − δ_cal=%.2f K → 锚定水平 %.2f K（随 q 平移）\n\n', ...
    b_coef, DELTA_CAL, T_INTF_CAL);
b1Dc = @(qm) b1D(qm) - DELTA_CAL;   % 标定后的界面锚定句柄（训练/评估统一口径）

%% ===== Step 5.6: 弱锚点采样（rand 序列与生产一致；标签取 1D 解析——本演示全程无 FEM 标签） =====
n_weak = 500;
z_min_weak = H + 0.2*H;  z_max_weak = 2*H;
X_weak_U = W * rand(1, n_weak);
Y_weak_U = -L/2 + L * rand(1, n_weak);
Z_weak_U = z_min_weak + (z_max_weak - z_min_weak) * rand(1, n_weak);
s_weak = Z_weak_U - H;
T_weak_U = -Q_heat*s_weak.^2/(2*k_block) + a_coef*s_weak + b_coef;  % 1D 抛物线（权重=0，仅占位）

%% ===== Step 5.7-lite: L19 锚点索引（与生产一致；伪标签置零——权重=0 不使用） =====
anchor_band = 0.005;
yd_stations = [0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.38, 0.40];
y_stations  = yd_stations - L/2;
idx_pipe_anchor = [];
for k = 1:numel(y_stations)
    idx_k = idx_pipe_L(abs(Y(idx_pipe_L) - y_stations(k)) <= anchor_band);
    idx_pipe_anchor = [idx_pipe_anchor; idx_k(:)];
end
idx_pipe_anchor = unique(idx_pipe_anchor);
T_pipe_pseudo = zeros(1, numel(idx_pipe_anchor));   % ★ M2：无 FEM 标签
idx_ext_L_orig_in = idx_ext_L(idx_ext_L <= N_orig);
n_ext_orig = numel(idx_ext_L_orig_in);
T_ext_pseudo = zeros(1, n_ext_orig);                % ★ M2：无 FEM 标签

%% ===== θ_L（生产同式；calc_theta_L 为生产文件夹已有函数） =====
theta_L = calc_theta_L(n, D, W, H, k_plate, h_pipe_bar, h_ext, T_cool, T_air) + 0.055;

T_center = (T_cool + T_air + 80)/2;
T_half   = (T_air + 80 - T_cool)/2;

%% ===== 加载基线快照 =====
assert(exist(SNAP_FILE, 'file') == 2, '找不到 %s —— 请先确认基线快照在当前文件夹', SNAP_FILE);
S = load(SNAP_FILE);
net_L0 = S.snapshot.net_L;  net_U0 = S.snapshot.net_U;
fprintf('已加载 %s（Epoch %d）——请确认这是基线 A_full 快照\n\n', SNAP_FILE, S.snapshot.epoch);

%% ===== 测量布局（两工况共用同一批热电偶位置） =====
yd_meas = [0.06, 0.14, 0.24, 0.34];        % 管冠沿程站位（距入口 m，避开端部）
X_mp = [];  Y_mp = [];  Z_mp = [];
for kk = 1:n
    for ys = yd_meas
        X_mp(end+1) = pipe_xc(kk);  %#ok<AGROW>
        Y_mp(end+1) = ys - L/2;     %#ok<AGROW>
        Z_mp(end+1) = H/2 + D/2;    %#ok<AGROW> % 管冠（Robin 边界上）
    end
end
X_mb = [];  Y_mb = [];  Z_mb = [];
for xb = W*[0.15, 0.38, 0.62, 0.85]
    for yb = L*[-0.15, 0, 0.15]
        X_mb(end+1) = xb;  Y_mb(end+1) = yb;  Z_mb(end+1) = 0;  %#ok<AGROW> % 底面 z=0
    end
end
MEAS = struct();
MEAS.X = [X_mp, X_mb];  MEAS.Y = [Y_mp, Y_mb];  MEAS.Z = [Z_mp, Z_mb];
MEAS.n_pipe_meas = numel(X_mp);  MEAS.n_bot_meas = numel(X_mb);
MEAS.sigma = SIGMA_MEAS;
fprintf('测量布局: 管冠 %d 点（%d 管×%d 站位）+ 底面 %d 点，共 %d 个\n\n', ...
    MEAS.n_pipe_meas, n, numel(yd_meas), MEAS.n_bot_meas, numel(MEAS.X));

%% ===== ★ v4：两点调试标定（commissioning，仅用已知载荷 q=0.9/1.0） =====
% 相当于数字孪生投运前的调试读数：两个已知载荷各解一次 FEM（生产 Step 5
% 写法），在 32 个测点取样 + σ_cal 时均噪声。不含任何 Q_true 信息。
if POST_EVAL_ONLY
    F_comm = zeros(2, numel(MEAS.X));   % 占位（事后评估不使用标定）
else
fprintf('两点调试标定（已知载荷 q=%s）...\n', mat2str(Q_COMM));
F_comm = zeros(numel(Q_COMM), numel(MEAS.X));
for icc = 1:numel(Q_COMM)
    qc = Q_COMM(icc);
    P_hw_c = P_hw;  P_hw_c.QWater = 415.9 * qc;
    mc = femodel(AnalysisType="thermalSteady", Geometry=g);
    mc.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
    mc.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
    mc.CellLoad(2) = cellLoad(Heat=qc*Q_heat);
    mc.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
        faceLoad(ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
    hFaceC  = @(location,~) h_local(location.y + L/2, P_hw_c);
    TbFaceC = @(location,~) tb_local(location.y + L/2, P_hw_c);
    mc.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFaceC, ...
        AmbientTemperature=0, Heat=@(location,~) hFaceC(location).*TbFaceC(location));
    mc = generateMesh(mc, Hface={1:n, D/5}, GeometricOrder="linear");
    T_fem_c = reshape(solve(mc).Temperature, 1, []);
    F3_c = scatteredInterpolant(X(1:N_orig)', Y(1:N_orig)', Z(1:N_orig)', ...
                                T_fem_c', 'linear', 'nearest');
    rng(1235 + icc);
    F_comm(icc,:) = F3_c(MEAS.X, MEAS.Y, MEAS.Z) + SIGMA_CAL * randn(size(MEAS.X));
    fprintf('  调试读数 FEM(q=%.2f, %.0f W): 测点范围 %.2f–%.2f K\n', ...
        qc, qc*500, min(F_comm(icc,:)), max(F_comm(icc,:)));
end
fprintf('\n');
end   % if POST_EVAL_ONLY

%% ===== 逐工况：真值 FEM → 采样测量 → 反演微调 → 评分 =====
RESULTS = [];   % 占位；首个工况结束时直接赋成 R（v2.1）
for ic = 1:numel(Q_TRUE_LIST)
    q_true = Q_TRUE_LIST(ic);
    case_tag = sprintf('q%03d', round(q_true*100));
    fprintf('================ 工况 %s（Q_true = %.0f W） ================\n', ...
        case_tag, q_true*500);

    % --- 真值 FEM（生产 Step 5 写法；Q 与 QWater 同步缩放，同 run_M3_Qheat 口径） ---
    P_hw_true = P_hw;  P_hw_true.QWater = 415.9 * q_true;
    m2 = femodel(AnalysisType="thermalSteady", Geometry=g);
    m2.MaterialProperties(1) = materialProperties(ThermalConductivity=k_plate);
    m2.MaterialProperties(2) = materialProperties(ThermalConductivity=k_block);
    m2.CellLoad(2) = cellLoad(Heat=q_true*Q_heat);
    m2.FaceLoad([n+1, (n+3):g.NumFaces]) = ...
        faceLoad(ConvectionCoefficient=h_ext, AmbientTemperature=T_air);
    hFace  = @(location,~) h_local(location.y + L/2, P_hw_true);
    TbFace = @(location,~) tb_local(location.y + L/2, P_hw_true);
    m2.FaceLoad(1:n) = faceLoad(ConvectionCoefficient=hFace, ...
        AmbientTemperature=0, Heat=@(location,~) hFace(location).*TbFace(location));
    m2 = generateMesh(m2, Hface={1:n, D/5}, GeometricOrder="linear");
    assert(isequal(size(m2.Mesh.Nodes), size(mesh.Nodes)) && ...
           max(abs(m2.Mesh.Nodes(:) - mesh.Nodes(:))) < 1e-12, ...
           '真值 FEM 网格与配点网格节点不一致');
    T_fem_true = reshape(solve(m2).Temperature, 1, []);
    fprintf('  FEM(Q_true=%.0f W): 均值=%.2f K, T_max=%.4f K\n', ...
        q_true*500, mean(T_fem_true), max(T_fem_true));

    % --- 采样测量（★ 反演唯一数据源；固定种子保证可复现） ---
    F3_true = scatteredInterpolant(X(1:N_orig)', Y(1:N_orig)', Z(1:N_orig)', ...
                                   T_fem_true', 'linear', 'nearest');
    rng(1234);
    MEAS.T = F3_true(MEAS.X, MEAS.Y, MEAS.Z) + SIGMA_MEAS * randn(size(MEAS.X));
    fprintf('  测量温度范围: %.2f–%.2f K（含 σ=%.1f K 噪声）\n\n', ...
        min(MEAS.T), max(MEAS.T), SIGMA_MEAS);

    % --- before：快照 + 标定锚点 q=1（不接触 Q_true 的任何信息） ---
    ev0 = eval_field(net_L0, net_U0, X, Y, Z, N_orig, idx_int_L, idx_int_U, ...
        idx_pipe_L, idx_ext_L_orig, idx_ext_U_orig, idx_intf_all, T_fem_true, ...
        b1Dc(1.0), pipe_xc, W, L, H, D, n, T_cool, T_half);
    fprintf('  [before] q=1.000（标称假设）: 整体 MAE=%.4f K, 界面=%.4f K, T_max PINN=%.4f K\n\n', ...
        ev0.overall, ev0.intf, ev0.Tmax_pred);

    % --- 反演微调（★ v4.1：POST_EVAL_ONLY 时改为从存档读取 q̂ 与微调网络） ---
    if POST_EVAL_ONLY
        S_inv  = load(sprintf('M2_inverse_%s.mat', case_tag));
        S_snap = load(sprintf('Snapshot_M2INV_%s_Epoch%04d.mat', case_tag, N_EPOCHS));
        q_hat  = S_inv.q_hat;
        mtr    = S_inv.metrics;
        q_hist = S_inv.q_history;
        net_Li = S_snap.snapshot.net_L;
        net_Ui = S_snap.snapshot.net_U;
        fprintf('  [post-eval] 已载入 q̂=%.4f 与微调网络（Epoch%d）\n', q_hat, N_EPOCHS);
    else
    [net_Li, net_Ui, q_hist, mtr] = train_M2_inverse(...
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
        idx_pipe_anchor, P_hw, ...
        net_L0, net_U0, MEAS, h_eff_upper, theta_L, ...
        N_EPOCHS, LR_Q, case_tag, DELTA_CAL, N_STAGE_A, Q_SCAN_GRID, ...
        F_comm(1,:), F_comm(2,:));

    q_hat = mtr.q_final;
    end

    % --- after：微调网络 + 标定锚点取在 q̂ ---
    ev1 = eval_field(net_Li, net_Ui, X, Y, Z, N_orig, idx_int_L, idx_int_U, ...
        idx_pipe_L, idx_ext_L_orig, idx_ext_U_orig, idx_intf_all, T_fem_true, ...
        b1Dc(q_hat), pipe_xc, W, L, H, D, n, T_cool, T_half);

    % --- after-frozen（★ v4.1 数字孪生主口径）：冻结快照网络 + 重锚定在 q̂ ---
    ev1f = eval_field(net_L0, net_U0, X, Y, Z, N_orig, idx_int_L, idx_int_U, ...
        idx_pipe_L, idx_ext_L_orig, idx_ext_U_orig, idx_intf_all, T_fem_true, ...
        b1Dc(q_hat), pipe_xc, W, L, H, D, n, T_cool, T_half);
    fprintf('  [after-frozen] 冻结网+重锚定 q̂: 整体 MAE=%.4f K, 界面=%.4f K, T_max PINN=%.4f K\n', ...
        ev1f.overall, ev1f.intf, ev1f.Tmax_pred);

    % --- 汇总行（填答复信用） ---
    fprintf('\nM2_ROW|%s|q_true=%.3f|q_hat=%.4f|qA=%.4f|Q_hat=%.1fW|err_q=%.2f%%|', ...
        case_tag, q_true, q_hat, mtr.q_stageA, q_hat*500, 100*(q_hat-q_true)/q_true);
    fprintf('MAE_before=%.4f|MAE_after=%.4f|intf_before=%.4f|intf_after=%.4f|', ...
        ev0.overall, ev1.overall, ev0.intf, ev1.intf);
    fprintf('Tmax_FEM=%.4f|Tmax_before=%.4f|Tmax_after=%.4f|', ...
        ev1.Tmax_fem, ev0.Tmax_pred, ev1.Tmax_pred);
    fprintf('MAE_frozen=%.4f|intf_frozen=%.4f|Tmax_frozen=%.4f|', ...
        ev1f.overall, ev1f.intf, ev1f.Tmax_pred);   % ★ v4.1 三态对比主口径
    fprintf('intL_after=%.4f|pipe_after=%.4f|extL_after=%.4f|extU_after=%.4f|intU_after=%.4f|', ...
        ev1.int_L, ev1.pipe, ev1.ext_L, ev1.ext_U, ev1.int_U);
    fprintf('epochs=%d|time=%.0fs\n\n', N_EPOCHS, mtr.train_time_sec);

    % --- 保存 ---
    if POST_EVAL_ONLY
        R = S_inv;                          % 保留原反演记录全部字段
        R.ev_after_frozen = ev1f;           % ★ v4.1 追加三态之冻结重锚定
        save(sprintf('M2_inverse_%s_posteval.mat', case_tag), '-struct', 'R');
        fprintf('  → 已保存 M2_inverse_%s_posteval.mat\n\n', case_tag);
    else
    R = struct('q_true', q_true, 'q_hat', q_hat, 'q_history', q_hist, ...
               'q_stageA', mtr.q_stageA, 'q_scan_grid', mtr.q_scan_grid, ...
               'q_scan_Lmeas', mtr.q_scan_Lmeas, ...
               'a_cal', mtr.a_cal, 'b_cal', mtr.b_cal, 'F_comm', F_comm, ...
               'meas_history', mtr.meas_history, 'loss_history', mtr.loss_history, ...
               'MEAS', MEAS, 'ev_before', ev0, 'ev_after', ev1, ...
               'ev_after_frozen', ev1f, ...
               'metrics', mtr, 'h_eff_upper', h_eff_upper, 'theta_L', theta_L, ...
               'DELTA_CAL', DELTA_CAL);
    % RESULTS 用 ic==1 直接赋值（避免 struct([]) 增长时字段集不匹配报错，见 v2.1 修复）
    if ic == 1
        RESULTS = R;
    else
        RESULTS(ic) = R;  %#ok<AGROW>
    end
    save(sprintf('M2_inverse_%s.mat', case_tag), '-struct', 'R');
    fprintf('  → 已保存 M2_inverse_%s.mat\n\n', case_tag);
    end   % if POST_EVAL_ONLY
end

fprintf('★ 全流程总耗时: %.1f s\n', toc);
fprintf('程序运行完成！把上面的 M2_ROW 行贴回来即可。\n');
end

%% ===== 评分（evaluate_snapshot_v5 口径：原始网格节点、区域 MAE） =====
function ev = eval_field(net_L, net_U, X, Y, Z, N_orig, idx_int_L, idx_int_U, ...
    idx_pipe_L, idx_ext_L_orig, idx_ext_U_orig, idx_intf_all, T_fem_true, ...
    T_intf_est, pipe_xc, W, L, H, D, n, T_cool, T_half)

z_n_L_eval = Z(idx_int_L) / H;
z_min_L_eval = min(z_n_L_eval);  z_max_L_eval = max(z_n_L_eval);

T_pinn = zeros(1, numel(X));
idx_lower = find(Z < H);
feat_L = build_features_lower(X(idx_lower), Y(idx_lower), Z(idx_lower), ...
    pipe_xc, W, L, H, D, n);
T_pinn(idx_lower) = extractdata(predict_T_L(net_L, dlarray(feat_L, 'CB'), ...
    T_cool, T_intf_est, T_half, z_min_L_eval, z_max_L_eval));

idx_upper = find(Z >= H);
feat_U = build_features_upper(X(idx_upper), Y(idx_upper), Z(idx_upper), W, L, H);
T_pinn(idx_upper) = extractdata(predict_T_U(net_U, dlarray(feat_U, 'CB'), ...
    T_intf_est, T_half));

io = 1:N_orig;
err = abs(T_pinn(io) - T_fem_true);
ev.overall = mean(err);  ev.median = median(err);  ev.max = max(err);
ev.int_L  = mean(err(idx_int_L(idx_int_L <= N_orig)));
ev.pipe   = mean(err(idx_pipe_L(idx_pipe_L <= N_orig)));
ev.ext_L  = mean(err(idx_ext_L_orig));
ev.intf   = mean(err(idx_intf_all));
ev.ext_U  = mean(err(idx_ext_U_orig));
ev.int_U  = mean(err(idx_int_U));
ev.Tmax_pred = max(T_pinn(io));  ev.Tmax_fem = max(T_fem_true);
ev.T_pinn = T_pinn;
end
