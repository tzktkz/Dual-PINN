function [net_L, net_U, metrics] = train_PINN_v40_nosup_v2(...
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
    idx_pipe_anchor, P_hw)
% 20261004-v22: 方案 B（打破管壁/外边界平衡 + 界面权重优化）
%               + 5 个关键物理量历史记录（Sym/Intf/TL/PipeD/OutD）
%
% ★★★ 20261108 D方案（Hausen h(y)/T_b(y)）★★★
%   本文件改动：
%   (1) h_pipe 标量入参改为 h_pipe_bar（Hausen 沿程均值，仅用于 θL 基线）；
%   (2) 新增 idx_pipe_anchor / P_hw 入参：管壁 Robin 损失改用逐点
%       h_pipe_v = h_loc(Y+L/2)、T_b_v = T_b(Y+L/2)（hausenBC 计算）；
%   (3) L19 标签对应沿程多站位锚点子集（XYZ_pipe_anchor，20261109 起为 8 站位）；
%   (4) 删除 y 镜像（mY）特征组——Hausen 下物理场沿 y 不对称，
%       旧代码中 mY 与原特征完全相同（|y| 所致），本就是空操作；
%       x 镜像（mX）保留：管道关于 x=W/2 对称，x 对称仍成立；
%
%   ⚠ loss_nosup_v2.m 必须同步修改（接口与本文件已对齐）：
%     a) 签名：标量 h_pipe → h_pipe_v, T_b_v（1×N_pipe dlarray），
%        新增 XYZ_pipe_anchor；删除全部 *_mY 入参；
%     b) 管壁 Robin 损失：-k·dT/dn = h_pipe_v.*(T - T_b_v)（逐点）；
%     c) L19 数据损失：在 XYZ_pipe_anchor（沿程多站位带）上评估（不再全管壁点）；
%     d) L_sym：删除 y 对称分量，保留 x 镜像分量；
%     e) 硬约束基线 T_base_L/T_L_ref 公式不变（本文件已用 h̄_m 计算 θL）。

% ============ 清洗索引 ============
idx_int_L      = idx_int_L(idx_int_L >= 1 & idx_int_L == floor(idx_int_L));
idx_int_U      = idx_int_U(idx_int_U >= 1 & idx_int_U == floor(idx_int_U));
idx_pipe_L     = idx_pipe_L(idx_pipe_L >= 1 & idx_pipe_L == floor(idx_pipe_L));
idx_ext_L      = idx_ext_L(idx_ext_L >= 1 & idx_ext_L == floor(idx_ext_L));
idx_ext_U      = idx_ext_U(idx_ext_U >= 1 & idx_ext_U == floor(idx_ext_U));
idx_intf_all   = idx_intf_all(idx_intf_all >= 1 & idx_intf_all == floor(idx_intf_all));
idx_intf_minus = idx_intf_minus(idx_intf_minus >= 1 & idx_intf_minus == floor(idx_intf_minus));
idx_intf_plus  = idx_intf_plus(idx_intf_plus >= 1 & idx_intf_plus == floor(idx_intf_plus));
idx_pipe_anchor = idx_pipe_anchor(idx_pipe_anchor >= 1 & idx_pipe_anchor == floor(idx_pipe_anchor));

fprintf('清洗后索引: 下板内=%d, 上板内=%d, 管壁=%d(锚点%d), 下板边界=%d, 上板边界=%d, 界面=%d\n', ...
    numel(idx_int_L), numel(idx_int_U), numel(idx_pipe_L), numel(idx_pipe_anchor), ...
    numel(idx_ext_L), numel(idx_ext_U), numel(idx_intf_all));
fprintf('★ 外边界热电偶: %d 个原始节点（加密点 %d 个无监督）\n', ...
    n_ext_orig, numel(idx_ext_L) - n_ext_orig);

T_interface_est = mean(T_weak_U);

theta_L = calc_theta_L(n, D, W, H, k_plate, h_pipe_bar, h_ext, T_cool, T_air) + 0.055;
% ★ D方案：θL 用 Hausen 沿程均值 h̄_m 计算（0.340→0.303 附近）；
%   δ=0.055 是均匀 h 下的标定值，重训收敛后建议重新标定。
T_L_ref = T_cool + theta_L * (T_interface_est - T_cool);
fprintf('★ 下板参考温度: T_intf=%.2f K, T_cool=%.2f K, θ_L=%.2f → T_L_ref=%.2f K\n', ...
    T_interface_est, T_cool, theta_L, T_L_ref);

hiddenSize = 256;
num_layers = 2;
feat_fn_L = @(x,y,z) build_features_lower(x, y, z, pipe_xc, W, L, H, D, n);
feat_fn_U = @(x,y,z) build_features_upper(x, y, z, W, L, H);

input_dim_L = 18;
input_dim_U = 8;
fc1Init = @(sz) 0.5 * randn(sz) / sqrt(sz(2));
net_L = build_net_deep(input_dim_L, hiddenSize, num_layers, fc1Init, 'swish');
net_U = build_net_deep(input_dim_U, hiddenSize, num_layers, fc1Init, 'tanh');

% ============ 配点数据 ============
X_L  = X(idx_int_L);  Y_L  = Y(idx_int_L);  Z_L  = Z(idx_int_L);
X_eL = X(idx_ext_L);  Y_eL = Y(idx_ext_L);  Z_eL = Z(idx_ext_L);
X_p  = X(idx_pipe_L); Y_p  = Y(idx_pipe_L); Z_p  = Z(idx_pipe_L);
X_if = X(idx_intf_all); Y_if = Y(idx_intf_all); Z_if = Z(idx_intf_all);

XYZ_int_L = dlarray(feat_fn_L(X_L, Y_L, Z_L), 'CB');
k_int_L = dlarray(k_plate * ones(1, numel(idx_int_L)), 'CB');
Q_int_L = dlarray(zeros(1, numel(idx_int_L)), 'CB');

X_U_all = [X(idx_int_U), X_extra_U];
Y_U_all = [Y(idx_int_U), Y_extra_U];
Z_U_all = [Z(idx_int_U), Z_extra_U];
XYZ_int_U = dlarray(feat_fn_U(X_U_all, Y_U_all, Z_U_all), 'CB');
k_int_U = dlarray(k_block * ones(1, numel(X_U_all)), 'CB');
Q_int_U = dlarray(Q_heat * ones(1, numel(X_U_all)), 'CB');

XYZ_pipe_L = dlarray(feat_fn_L(X_p, Y_p, Z_p), 'CB');
n_pipe_L = dlarray([nx(idx_pipe_L); ny(idx_pipe_L); nz(idx_pipe_L)], 'CB');
k_pipe_L_v = dlarray(k_plate * ones(1, numel(idx_pipe_L)), 'CB');

% ★ D方案：管壁 Robin 边界的逐点 h(y)、T_b(y)（入口在 y=-L/2 → 距入口 Y+L/2）
[h_pipe_v, T_b_v] = hausenBC(Y_p + L/2, P_hw);
h_pipe_v_dl = dlarray(reshape(h_pipe_v, 1, []), 'CB');
T_b_v_dl    = dlarray(reshape(T_b_v,    1, []), 'CB');
fprintf('★ 管壁 Robin: h(y)∈[%.0f, %.0f] W/(m²·K), T_b(y)∈[%.2f, %.2f] K\n', ...
    min(h_pipe_v), max(h_pipe_v), min(T_b_v), max(T_b_v));

% ★ D方案：L19 锚点（y=0 热电偶带）特征
XYZ_pipe_anchor = dlarray(feat_fn_L(X(idx_pipe_anchor), Y(idx_pipe_anchor), ...
                                    Z(idx_pipe_anchor)), 'CB');

XYZ_ext_L = dlarray(feat_fn_L(X_eL, Y_eL, Z_eL), 'CB');
n_ext_L = dlarray([nx(idx_ext_L); ny(idx_ext_L); nz(idx_ext_L)], 'CB');
k_ext_L_v = dlarray(k_plate * ones(1, numel(idx_ext_L)), 'CB');

XYZ_ext_U = dlarray(feat_fn_U(X(idx_ext_U), Y(idx_ext_U), Z(idx_ext_U)), 'CB');
n_ext_U = dlarray([nx(idx_ext_U); ny(idx_ext_U); nz(idx_ext_U)], 'CB');
k_ext_U_v = dlarray(k_block * ones(1, numel(idx_ext_U)), 'CB');

XYZ_intf_all_L = dlarray(feat_fn_L(X_if, Y_if, Z_if), 'CB');
XYZ_intf_all_U = dlarray(feat_fn_U(X_if, Y_if, Z_if), 'CB');
XYZ_intf_minus = dlarray(feat_fn_L(X(idx_intf_minus), Y(idx_intf_minus), Z(idx_intf_minus)), 'CB');
XYZ_intf_plus  = dlarray(feat_fn_U(X(idx_intf_plus), Y(idx_intf_plus), Z(idx_intf_plus)), 'CB');
XYZ_upper_internal = dlarray(feat_fn_U(X(idx_int_U), Y(idx_int_U), Z(idx_int_U)), 'CB');
XYZ_weak_U = dlarray(feat_fn_U(X_weak_U, Y_weak_U, Z_weak_U), 'CB');
T_weak_U_dl = dlarray(reshape(T_weak_U, 1, []), 'CB');

tau_pipe = [zeros(1, numel(idx_pipe_L)); ones(1, numel(idx_pipe_L)); zeros(1, numel(idx_pipe_L))];
tau_pipe = dlarray(tau_pipe, 'CB');
tau_ext_L = compute_tangent(n_ext_L);
tau_ext_U = compute_tangent(n_ext_U);

T_pipe_pseudo_dl = dlarray(reshape(T_pipe_pseudo, 1, []), 'CB');   % ★ 与 idx_pipe_anchor 对齐
T_ext_pseudo_dl  = dlarray(reshape(T_ext_pseudo,  1, []), 'CB');

% ============ 镜像点特征（★ D方案：只保留 x 镜像，删 y 镜像） ============
% x → W-x 镜像：5 根管关于 x=W/2 对称、所有外边界 x 对称，Hausen 下依然成立。
XYZ_int_L_mX = dlarray(feat_fn_L(W - X_L, Y_L, Z_L), 'CB');
XYZ_ext_L_mX = dlarray(feat_fn_L(W - X_eL, Y_eL, Z_eL), 'CB');
XYZ_pipe_L_mX = dlarray(feat_fn_L(W - X_p, Y_p, Z_p), 'CB');
XYZ_intf_L_mX = dlarray(feat_fn_L(W - X_if, Y_if, Z_if), 'CB');
XYZ_int_U_mX = dlarray(feat_fn_U(W - X_U_all, Y_U_all, Z_U_all), 'CB');
XYZ_ext_U_mX = dlarray(feat_fn_U(W - X(idx_ext_U), Y(idx_ext_U), Z(idx_ext_U)), 'CB');
% （已删除全部 *_mY：Hausen 边界下 T(y)≠T(-y)，y 对称损失是错误的物理先验；
%   且旧代码中 mY 与原特征完全相同——|y| 特征使 y 镜像恒等，本就无作用。）

if canUseGPU
    fprintf('使用 GPU 加速...\n');
    vars = {'XYZ_int_L','k_int_L','Q_int_L','XYZ_int_U','k_int_U','Q_int_U', ...
            'XYZ_pipe_L','n_pipe_L','k_pipe_L_v','tau_pipe', ...
            'h_pipe_v_dl','T_b_v_dl','XYZ_pipe_anchor', ...
            'XYZ_ext_L','n_ext_L','k_ext_L_v','tau_ext_L', ...
            'XYZ_ext_U','n_ext_U','k_ext_U_v','tau_ext_U', ...
            'XYZ_intf_all_L','XYZ_intf_all_U','XYZ_intf_minus','XYZ_intf_plus', ...
            'XYZ_upper_internal','XYZ_weak_U','T_weak_U_dl', ...
            'XYZ_int_L_mX','XYZ_ext_L_mX', ...
            'XYZ_pipe_L_mX','XYZ_intf_L_mX', ...
            'XYZ_int_U_mX','XYZ_ext_U_mX', ...
            'T_pipe_pseudo_dl','T_ext_pseudo_dl'};
    for i = 1:length(vars)
        eval(sprintf('%s = gpuArray(%s);', vars{i}, vars{i}));
    end
end

% ============ 权重配置（v22 方案 B，D方案沿用；收敛后可按新物理重新整定） ============
target = struct();
target.pde_L        = 3.0;
target.pipe_L       = 1000.0;
target.outer_L      = 2000.0;
target.monotonic    = 2.0;
target.temp_lb      = 200.0;
target.intf         = 100.0;
target.network_cons = 100.0;
target.pde_U        = 0.01;
target.outer_U      = 50.0;
target.upper_unif   = 40.0;
target.weak_U       = 3000.0;
target.grad_pen     = 1e-3;
target.sym          = 200.0;     % 现在仅 x 对称分量
target.guide_U      = 20.0;
target.tL_ref       = 30000.0;
target.res_L        = 3.0;
target.outer_temp_L = 3000.0;
target.int_temp_L   = 1000.0;
target.pipe_data    = 2000.0;
target.outer_data   = 5000.0;

super = struct();
super.pde_L         = 0.8;
super.pipe_L        = 400.0;
super.outer_L       = 600.0;
super.monotonic     = 0.5;
super.temp_lb       = 20.0;
super.intf          = 50.0;
super.network_cons  = 50.0;
super.pde_U         = 0.01;
super.outer_U       = 50.0;
super.upper_unif    = 5.0;
super.weak_U        = 3000.0;
super.grad_pen      = 1e-4;
super.sym           = 50.0;
super.guide_U       = 5.0;
super.tL_ref        = 10000.0;
super.res_L         = 0.8;
super.outer_temp_L  = 900.0;
super.int_temp_L    = 300.0;
super.pipe_data     = 600.0;
super.outer_data    = 1500.0;

%% =====================================================================
%  M1 消融覆盖块（train 侧）—— 粘贴进 train_PINN_v40_nosup_v2.m
%  位置：第 201 行 "super.outer_data = 1500.0;" 之后、第 203 行
%       "numEpochs = 3000;" 之前（super/target 结构体定义完成之后、
%        训练循环开始之前，整段原样插入即可）。
%  ★ 字段名已对照源码逐一核实：super/target 均含 pipe_data / outer_data /
%    weak_U，无需再改。
%  ★ 必须同时清 super 与 target：训练循环内每个 epoch 执行
%    lam = lerp_struct(super, target, t)（约第 243 行），lam 由这两个
%    结构体重算——只清 lam 会在下一个 epoch 被 ramp 覆盖回去。
%  作用：按 M1_CONFIG.mat 将对应锚点损失权重清零。
%  无 M1_CONFIG.mat 时本块完全不动，train 行为与原来一致。
%% =====================================================================
if exist('M1_CONFIG.mat', 'file')
    CFG = load('M1_CONFIG.mat'); CFG = CFG.CFG;
    if ~CFG.dry_run
        assert(CFG.CONFIRMED, 'M1: CONFIRMED 仍为 false，拒绝训练。');
    end
    assert(isfield(super,'pipe_data') && isfield(super,'outer_data') && isfield(super,'weak_U') && ...
           isfield(target,'pipe_data') && isfield(target,'outer_data') && isfield(target,'weak_U'), ...
        'M1: super/target 字段名与覆盖块不一致——请对照源码修改三个字段名。');
    if ~CFG.w_pipe
        super.pipe_data  = 0;  target.pipe_data  = 0;   % 管壁锚点（原 L19）
    end
    if ~CFG.w_ext
        super.outer_data = 0;  target.outer_data = 0;   % 下板外边界锚点（原 L20）
    end
    if ~CFG.w_weakU
        super.weak_U     = 0;  target.weak_U     = 0;   % 上板弱锚点
    end
    fprintf(['  M1 权重: pipe_data super=%g/target=%g | outer_data super=%g/target=%g' ...
        ' | weak_U super=%g/target=%g（0=已清零）\n'], ...
        super.pipe_data, target.pipe_data, ...
        super.outer_data, target.outer_data, ...
        super.weak_U, target.weak_U);
end
%% =========================== 覆盖块结束 ================================


numEpochs = 3000;
lr_max = 1.5e-4;  lr_min = 1e-5;
lr_warmup_epochs = 500;  ep_ramp_end = 1500;

avgG_L = []; avgG2_L = []; avgG_U = []; avgG2_U = [];
CurrentBestLoss = 1e6;
loss_history            = zeros(1, numEpochs);
loss_normalized_history = zeros(1, numEpochs);
loss_phys_history       = zeros(1, numEpochs);

% ★ 5 个关键物理量历史记录（L_sym 现仅 x 对称分量）
sym_history   = zeros(1, numEpochs);   % L_sym（x-symmetry only）
intf_history  = zeros(1, numEpochs);   % L_intf
tl_history    = zeros(1, numEpochs);   % T_mean_L
piped_history = zeros(1, numEpochs);   % L_pipe_data（y=0 锚点）
outd_history  = zeros(1, numEpochs);   % L_outer_data

fprintf('\n===== 调试检查 =====\n');
fprintf('[维度] XYZ_int_L: %s, XYZ_int_U: %s\n', ...
    mat2str(size(XYZ_int_L)), mat2str(size(XYZ_int_U)));
fprintf('[伪监督] T_pipe(锚点)=%d, T_ext=%d, n_ext_orig=%d\n', ...
    numel(T_pipe_pseudo_dl), numel(T_ext_pseudo_dl), n_ext_orig);
fprintf('=====================\n\n');

% ★ 20261109：纯训练计时。此前秒表在主脚本（tic 于 line 23、toc 于训练+存盘之后），
%   测的是"配点+FEM预计算+训练+保存"全程，不是训练时间；且分节运行时 tic 根本没执行。
%   现改为在训练函数内部计时，GPU 先同步再读表。
if canUseGPU, wait(gpuDevice); end   % GPU 异步：先排空队列再启动秒表
t_train = tic;

for epoch = 1:numEpochs
    if mod(epoch-1, 500) == 0, rng(42 + epoch); end
    if epoch < lr_warmup_epochs
        lr = lr_max * epoch / lr_warmup_epochs;
    else
        progress = (epoch - lr_warmup_epochs) / (numEpochs - lr_warmup_epochs);
        lr = lr_min + (lr_max - lr_min) * 0.5 * (1 + cos(pi * progress));
    end
    if epoch <= ep_ramp_end
        t = epoch / ep_ramp_end;
        lam = lerp_struct(super, target, t);
    else
        lam = target;
    end

    % ★ 注意：loss_nosup_v2 的签名需与本调用对齐（见文件头修改清单）
    [loss, grad_L, grad_U, diag] = dlfeval(@loss_nosup_v2, ...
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
        T_pipe_pseudo_dl, T_ext_pseudo_dl, n_ext_orig);

    loss_val = double(extractdata(loss));
    loss_history(epoch) = loss_val;
    if lam.tL_ref > 0
        loss_normalized_history(epoch) = loss_val / lam.tL_ref;
    else
        loss_normalized_history(epoch) = loss_val;
    end

    loss_phys_val = lam.pde_L * diag.L_pde_L + lam.pde_U * diag.L_pde_U + ...
                    lam.pipe_L * diag.L_pipe_L + lam.outer_L * diag.L_outer_L + ...
                    lam.outer_U * diag.L_outer_U + lam.intf * diag.L_intf + ...
                    lam.upper_unif * diag.L_upvar + lam.network_cons * diag.L_tc + ...
                    lam.grad_pen * diag.L_grad_pen + lam.monotonic * diag.L_mono + ...
                    lam.temp_lb * diag.L_tlb + lam.sym * diag.L_sym + ...
                    lam.guide_U * diag.L_guide_U + lam.weak_U * diag.L_weak + ...
                    lam.res_L * diag.L_res_L + lam.outer_temp_L * diag.L_outer_temp_L + ...
                    lam.int_temp_L * diag.L_int_temp_L + ...
                    lam.pipe_data * diag.L_pipe_data + ...
                    lam.outer_data * diag.L_outer_data;
    loss_phys_history(epoch) = loss_phys_val;

    % ★ 记录 5 个关键物理量
    sym_history(epoch)   = diag.L_sym;
    intf_history(epoch)  = diag.L_intf;
    tl_history(epoch)    = diag.T_mean_L;
    piped_history(epoch) = diag.L_pipe_data;
    outd_history(epoch)  = diag.L_outer_data;

    if loss_val < CurrentBestLoss, CurrentBestLoss = loss_val; end

    grad_L_ok = grad_is_finite(grad_L);
    grad_U_ok = grad_is_finite(grad_U);
    loss_ok = isfinite(loss_val);

    if grad_L_ok && grad_U_ok && loss_ok
        [net_L, avgG_L, avgG2_L] = adamupdate(net_L, grad_L, avgG_L, avgG2_L, epoch, lr);
        [net_U, avgG_U, avgG2_U] = adamupdate(net_U, grad_U, avgG_U, avgG2_U, epoch, lr);
    else
        fprintf('⚠️ Ep%d 跳过更新: loss=%.3e\n', epoch, loss_val);
        avgG_L = []; avgG2_L = []; avgG_U = []; avgG2_U = [];
    end

    if epoch == 1
        fprintf('\n===== Ep1 详细损失 =====\n');
        fn = fieldnames(diag);
        for k = 1:numel(fn)
            vv = double(diag.(fn{k}));
            flag = '';
            if any(isnan(vv)), flag = '  ← NaN!'; end
            if any(isinf(vv)), flag = [flag '  ← Inf!']; end
            fprintf('  %-14s = %.4e%s\n', fn{k}, vv, flag);
        end
        fprintf('=========================\n\n');
    end

    if mod(epoch, 100) == 0
        fprintf(['Ep %5d | LR=%.2e | Loss=%.4e | PDE_L=%.3e | Pipe=%.3e | ' ...
                 'PipeD=%.3e | OutD=%.3e | Intf=%.3e | OutTemp=%.3e | ' ...
                 'Sym=%.3e | Weak=%.3e | ResL=%.3e | TL=%.2f | TU=%.2f\n'], ...
            epoch, lr, loss_val, diag.L_pde_L, diag.L_pipe_L, ...
            diag.L_pipe_data, diag.L_outer_data, ...
            diag.L_intf, diag.L_outer_temp_L, diag.L_sym, diag.L_weak, ...
            diag.L_res_L, diag.T_mean_L, diag.T_mean_U);
    end

    if mod(epoch, 500) == 0
        snapshot = struct();
        snapshot.epoch = epoch;
        snapshot.net_L = net_L;
        snapshot.net_U = net_U;
        snapshot.loss_history = loss_history(1:epoch);
        snapshot.diag = diag;
        snapshot.lam = lam;
        snapshot.T_L_ref = T_L_ref;
        snapshot.lr = lr;
        snapname = sprintf('Snapshot_Epoch%04d.mat', epoch);
        save(snapname, 'snapshot');
        fprintf('  → 已保存 %s\n', snapname);
    end
end

if canUseGPU, wait(gpuDevice); end   % 等 GPU 队列全部完成再读秒表
t_train = toc(t_train);
fprintf('\n★ 纯训练耗时: %.1f s = %.1f min（%d epoch，%.3f s/epoch）\n\n', ...
    t_train, t_train/60, numEpochs, t_train/numEpochs);

% ============ metrics ============
metrics = struct();
metrics.loss_history            = loss_history;
metrics.loss_normalized_history = loss_normalized_history;
metrics.loss_phys_history       = loss_phys_history;
metrics.best_loss               = CurrentBestLoss;
metrics.T_L_ref                 = T_L_ref;
metrics.sym_history   = sym_history;
metrics.intf_history  = intf_history;
metrics.tl_history    = tl_history;
metrics.piped_history = piped_history;
metrics.outd_history  = outd_history;
metrics.train_time_sec        = t_train;          % ★ 纯训练耗时（GPU 已同步）
metrics.train_time_per_epoch  = t_train/numEpochs;

end

% ===== 内部函数 =====
function ok = grad_is_finite(g)
    ok = true;  visit(g);
    function visit(x)
        if ~ok, return; end
        if isempty(x), return; end
        if istable(x)
            for r = 1:height(x)
                for c = 1:width(x)
                    visit(x{r, c});
                end
            end
        elseif isa(x, 'dlarray')
            v = extractdata(x);
            if ~all(isfinite(v(:))), ok = false; end
        elseif iscell(x)
            for k = 1:numel(x), visit(x{k}); end
        elseif isstruct(x)
            fns = fieldnames(x);
            for k = 1:numel(fns), visit(x.(fns{k})); end
        elseif isnumeric(x) || islogical(x)
            if ~all(isfinite(x(:))), ok = false; end
        end
    end
end

function tau = compute_tangent(n)
    n_val = extractdata(n);
    tau = zeros(size(n_val));
    for i = 1:size(n_val,2)
        ni = n_val(:,i);
        if abs(ni(3)) < 0.9
            t = cross(ni, [0;0;1]);
        else
            t = cross(ni, [1;0;0]);
        end
        t = t / norm(t);
        tau(:,i) = t;
    end
    tau = dlarray(tau, 'CB');
end

function out = lerp_struct(a, b, t)
out = struct();
f = fieldnames(a);
for i = 1:length(f)
    if isfield(b, f{i})
        out.(f{i}) = a.(f{i}) + t * (b.(f{i}) - a.(f{i}));
    else
        out.(f{i}) = a.(f{i});
    end
end
f_b = fieldnames(b);
for i = 1:length(f_b)
    if ~isfield(out, f_b{i})
        out.(f_b{i}) = b.(f_b{i});
    end
end
end

function net = build_net_deep(input_dim, hiddenSize, num_layers, fc1Init, act_name)
layers = [featureInputLayer(input_dim, 'Name', 'in')];
for i = 1:num_layers
    if i == 1
        layers = [layers; fullyConnectedLayer(hiddenSize, 'Name', sprintf('fc%d',i), ...
            'WeightsInitializer', fc1Init)];
    else
        layers = [layers; fullyConnectedLayer(hiddenSize, 'Name', sprintf('fc%d',i), ...
            'WeightsInitializer', 'glorot')];
    end
    if strcmp(act_name, 'tanh')
        layers = [layers; tanhLayer('Name', sprintf('a%d',i))];
    else
        layers = [layers; swishLayer('Name', sprintf('a%d',i))];
    end
end
layers = [layers; fullyConnectedLayer(1, 'Name', 'out', 'WeightsInitializer', 'glorot')];
net = dlnetwork(layers);
end
