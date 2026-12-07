function audit_physics_residuals()
% audit_physics_residuals — R1-M8 / R2-2 物理残差审计
% 对两个已收敛模型（双网络基线 / M8a 纯数据驱动），在*与训练完全相同*的
% 配点集上复算 loss_nosup_v2 的全部诊断量，回答：
%   "物理项买的是什么？"——数据驱动解不欠方程约束，其残差即答案；
%   同时产出 R2-2 要求的"软约束残差在收敛点的量级"（Table R7 数据源）。
%
% 原理：两个工作区 mat 含全部配点索引与参数；按 train 的装配代码原样重建
%   配点（装配无随机性，与训练逐点一致），对每个模型的 net_L/net_U 调用
%   一次原始 loss_nosup_v2，读取 diag。损失函数一字节未改。
%
% 用法：本文件放入工作目录（含 hausenBC.m / build_features_*.m /
%   loss_nosup_v2.m / calc_theta_L.m），直接运行：
%     >> audit_physics_residuals
%   工作区自动定位：双网络优先 baseline_A_full_backup\Workspace_v40_nosup_v2.mat
%   （其次 .\Workspace_v40_nosup_v2.mat）；数据驱动 = Workspace_M8a_datadriven.mat。
%
% 输出：屏幕对照表 + AUDIT_* 标记行 + Audit_M8a_physics_residuals.mat

ROOT = pwd; addpath(ROOT);

assert(exist('loss_nosup_v2.m','file')==2, '缺少 loss_nosup_v2.m');
assert(exist('hausenBC.m','file')==2, '缺少 hausenBC.m');
assert(exist('build_features_lower.m','file')==2, '缺少 build_features_lower.m');
assert(exist('build_features_upper.m','file')==2, '缺少 build_features_upper.m');
assert(exist('calc_theta_L.m','file')==2, '缺少 calc_theta_L.m');

% ---------- 定位两个工作区 ----------
ws_dual = '';
cands = {fullfile(ROOT,'baseline_A_full_backup','Workspace_v40_nosup_v2.mat'), ...
         fullfile(ROOT,'Workspace_v40_nosup_v2.mat')};
for i = 1:numel(cands)
    if exist(cands{i},'file')==2, ws_dual = cands{i}; break; end
end
assert(~isempty(ws_dual), '找不到双网络基线工作区 Workspace_v40_nosup_v2.mat');
ws_dd = fullfile(ROOT, 'Workspace_M8a_datadriven.mat');
assert(exist(ws_dd,'file')==2, '找不到 %s（先跑 run_M8a_datadriven(1)）', ws_dd);

model_name = {'Dual-PINN (baseline)', 'Data-driven (M8a)'};
model_ws   = {ws_dual, ws_dd};
DIAG = cell(1,2);

for m = 1:2
    fprintf('\n========== %s ==========\n', model_name{m});
    S = load(model_ws{m});

    % --- 网络：优先工作区变量，退回快照文件 ---
    if isfield(S,'net_L') && isfield(S,'net_U')
        net_L = S.net_L; net_U = S.net_U;
        fprintf('  网络: 工作区变量 net_L/net_U\n');
    else
        [folder,~,~] = fileparts(model_ws{m});
        snap = fullfile(folder, 'Snapshot_Epoch3000.mat');
        if exist(snap,'file')~=2
            snap = fullfile(ROOT, 'Snapshot_M8a_datadriven_Epoch3000.mat');
        end
        assert(exist(snap,'file')==2, '工作区无 net_L/net_U 且找不到快照');
        SS = load(snap); net_L = SS.snapshot.net_L; net_U = SS.snapshot.net_U;
        fprintf('  网络: 快照 %s\n', snap);
    end

    A = assemble_args(S);          % 与 train 相同的配点装配
    lam = target_weights();        % 权重值不影响 diag，仅为调用完整性

    if canUseGPU
        % 仅迁移 dlarray 配点（与 train 的 GPU 清单口径一致）；
        % 标量参数与 n_ext_orig 保持 CPU——后者用于索引下界，不可上 GPU。
        fns = fieldnames(A);
        for i = 1:numel(fns)
            if isa(A.(fns{i}),'dlarray')
                A.(fns{i}) = gpuArray(A.(fns{i}));
            end
        end
    else
        net_L = dlupdate(@gather, net_L);
        net_U = dlupdate(@gather, net_U);
    end
    if m == 1
        SC = struct('k_plate',S.k_plate,'k_block',S.k_block,'H',S.H, ...
                    'denom',S.T_air - S.T_cool);
    end

    [~,~,~,diag] = dlfeval(@loss_nosup_v2, ...
        net_L, net_U, ...
        A.XYZ_int_L, A.k_int_L, A.Q_int_L, ...
        A.XYZ_int_U, A.k_int_U, A.Q_int_U, ...
        A.XYZ_pipe_L, A.n_pipe_L, A.k_pipe_L_v, A.tau_pipe, ...
        A.h_pipe_v_dl, A.T_b_v_dl, A.XYZ_pipe_anchor, ...
        A.XYZ_ext_L, A.n_ext_L, A.k_ext_L_v, A.tau_ext_L, ...
        A.XYZ_ext_U, A.n_ext_U, A.k_ext_U_v, A.tau_ext_U, ...
        A.XYZ_intf_all_L, A.XYZ_intf_all_U, A.XYZ_intf_minus, A.XYZ_intf_plus, ...
        A.XYZ_upper_internal, ...
        A.XYZ_weak_U, A.T_weak_U_dl, ...
        A.h_ext, A.T_cool, A.T_air, ...
        A.k_plate, A.k_block, A.Q_heat, A.W, A.L, A.H, ...
        A.T_center, A.T_half, lam, A.T_L_ref, A.D, ...
        A.XYZ_int_L_mX, ...
        A.XYZ_ext_L_mX, ...
        A.XYZ_pipe_L_mX, ...
        A.XYZ_intf_L_mX, ...
        A.XYZ_int_U_mX, ...
        A.XYZ_ext_U_mX, ...
        A.T_pipe_pseudo_dl, A.T_ext_pseudo_dl, A.n_ext_orig);
    DIAG{m} = diag;
    fprintf('  配点重建完成，残差复算完成。T_mean_L=%.2f, T_mean_U=%.2f K\n', ...
        diag.T_mean_L, diag.T_mean_U);
end

% ---------- 对照表 ----------
d_du = DIAG{1};  d_dd = DIAG{2};
denom = SC.denom;                   % ΔT = T_air - T_cool（从工作区读取）

rows = { ...
  'L_pde_L',      '下板 PDE 残差（×Q_heat）'; ...
  'L_pde_U',      '上板 PDE 残差（×Q_heat）'; ...
  'L_pipe_L',     '管壁 Robin 残差（×h·ΔT）'; ...
  'L_outer_L',    '下板外边界对流残差（×h·ΔT）'; ...
  'L_outer_U',    '上板外边界对流残差（×h·ΔT）'; ...
  'L_tc',         '界面温度跳变（×ΔT=20 K）'; ...
  'L_flux',       '界面通量跳变（×k_eff·ΔT/H）'; ...
  'L_upvar',      '上板非均匀度（×ΔT）'; ...
  'L_mono',       '单调性违反（×ΔT/H）'; ...
  'L_tlb',        '温度下界违反（×ΔT）'; ...
  'L_sym',        'x 对称残差（×ΔT）'; ...
  'L_pipe_data',  'L19 管壁锚点拟合（×ΔT）'; ...
  'L_outer_data', 'L20 外表面锚点拟合（×ΔT）'; ...
  'L_weak',       '上板弱锚点拟合（×100 K）'};

fprintf('\n\n========== 物理残差审计（收敛点，无量纲归一化值） ==========\n');
fprintf('%-14s %-34s %14s %14s %10s\n', '字段', '含义（归一化基准）', 'Dual-PINN', 'Data-driven', '比值');
for r = 1:size(rows,1)
    f = rows{r,1};
    v1 = d_du.(f);  v2 = d_dd.(f);
    fprintf('%-14s %-34s %14.4e %14.4e %9.1f×\n', f, rows{r,2}, v1, v2, v2/max(v1,eps));
    fprintf('AUDIT_ROW %s dual=%.6e dd=%.6e ratio=%.4f\n', f, v1, v2, v2/max(v1,eps));
end

% 关键量的量纲换算（K / W/m²），常数取自工作区
k_eff = 2*SC.k_plate*SC.k_block/(SC.k_plate+SC.k_block);
H = SC.H;
fprintf('\n--- 量纲换算（关键项） ---\n');
fprintf('界面温度跳变:      dual %.3f K   dd %.3f K\n', d_du.L_tc*denom, d_dd.L_tc*denom);
fprintf('界面通量跳变:      dual %.1f W/m²  dd %.1f W/m²\n', ...
    d_du.L_flux*k_eff*denom/H, d_dd.L_flux*k_eff*denom/H);
fprintf('AUDIT_K L_tc_K dual=%.4f dd=%.4f\n', d_du.L_tc*denom, d_dd.L_tc*denom);
fprintf('AUDIT_K L_flux_Wm2 dual=%.2f dd=%.2f\n', ...
    d_du.L_flux*k_eff*denom/H, d_dd.L_flux*k_eff*denom/H);

save('Audit_M8a_physics_residuals.mat', 'd_du', 'd_dd');
fprintf('\n已保存 Audit_M8a_physics_residuals.mat\n');
fprintf('把本段屏幕输出贴给我，我回填答复信 Table R6（M8）与 Table R7（R2-2）。\n');
end

% ==========================================================================
function A = assemble_args(S)
% 与 train_PINN_v40_nosup_v2 / train_datadriven_v1 完全相同的装配代码。
req = {'X','Y','Z','pipe_xc','W','L','H','D','n', ...
       'idx_int_L','idx_int_U','idx_pipe_L','idx_ext_L','idx_ext_U', ...
       'idx_intf_all','idx_intf_minus','idx_intf_plus', ...
       'X_extra_U','Y_extra_U','Z_extra_U', ...
       'X_weak_U','Y_weak_U','Z_weak_U','T_weak_U', ...
       'nx','ny','nz','k_plate','k_block','Q_heat', ...
       'h_ext','T_cool','T_air','T_center','T_half', ...
       'T_pipe_pseudo','T_ext_pseudo','n_ext_orig','idx_pipe_anchor','P_hw'};
missing = {};
for i = 1:numel(req)
    if ~isfield(S, req{i}), missing{end+1} = req{i}; end
end
assert(isempty(missing), '工作区缺少变量: %s', strjoin(missing, ', '));

X=S.X; Y=S.Y; Z=S.Z; W=S.W; L=S.L; H=S.H; D=S.D; n=S.n;
pipe_xc=S.pipe_xc; k_plate=S.k_plate; k_block=S.k_block; Q_heat=S.Q_heat;
idx_int_L=S.idx_int_L; idx_int_U=S.idx_int_U; idx_pipe_L=S.idx_pipe_L;
idx_ext_L=S.idx_ext_L; idx_ext_U=S.idx_ext_U; idx_intf_all=S.idx_intf_all;
idx_intf_minus=S.idx_intf_minus; idx_intf_plus=S.idx_intf_plus;
idx_pipe_anchor=S.idx_pipe_anchor;
nx=S.nx; ny=S.ny; nz=S.nz;
T_cool=S.T_cool; T_air=S.T_air; h_ext=S.h_ext;

% h_pipe_bar：优先工作区变量，否则由 hausenBC 沿程均值重建
if isfield(S,'h_pipe_bar')
    h_pipe_bar = S.h_pipe_bar;
else
    [h_tmp,~] = hausenBC(linspace(0, L, 2000), S.P_hw);
    h_pipe_bar = mean(h_tmp);
    fprintf('  h_pipe_bar 由 hausenBC 重建: %.1f W/(m²·K)\n', h_pipe_bar);
end

feat_fn_L = @(x,y,z) build_features_lower(x, y, z, pipe_xc, W, L, H, D, n);
feat_fn_U = @(x,y,z) build_features_upper(x, y, z, W, L, H);

T_interface_est = mean(S.T_weak_U);
theta_L = calc_theta_L(n, D, W, H, k_plate, h_pipe_bar, h_ext, T_cool, T_air) + 0.055;
A.T_L_ref = T_cool + theta_L * (T_interface_est - T_cool);

X_L  = X(idx_int_L);  Y_L  = Y(idx_int_L);  Z_L  = Z(idx_int_L);
X_eL = X(idx_ext_L);  Y_eL = Y(idx_ext_L);  Z_eL = Z(idx_ext_L);
X_p  = X(idx_pipe_L); Y_p  = Y(idx_pipe_L); Z_p  = Z(idx_pipe_L);
X_if = X(idx_intf_all); Y_if = Y(idx_intf_all); Z_if = Z(idx_intf_all);

A.XYZ_int_L = dlarray(feat_fn_L(X_L, Y_L, Z_L), 'CB');
A.k_int_L = dlarray(k_plate * ones(1, numel(idx_int_L)), 'CB');
A.Q_int_L = dlarray(zeros(1, numel(idx_int_L)), 'CB');

X_U_all = [X(idx_int_U), S.X_extra_U];
Y_U_all = [Y(idx_int_U), S.Y_extra_U];
Z_U_all = [Z(idx_int_U), S.Z_extra_U];
A.XYZ_int_U = dlarray(feat_fn_U(X_U_all, Y_U_all, Z_U_all), 'CB');
A.k_int_U = dlarray(k_block * ones(1, numel(X_U_all)), 'CB');
A.Q_int_U = dlarray(Q_heat * ones(1, numel(X_U_all)), 'CB');

A.XYZ_pipe_L = dlarray(feat_fn_L(X_p, Y_p, Z_p), 'CB');
A.n_pipe_L = dlarray([nx(idx_pipe_L); ny(idx_pipe_L); nz(idx_pipe_L)], 'CB');
A.k_pipe_L_v = dlarray(k_plate * ones(1, numel(idx_pipe_L)), 'CB');

[h_pipe_v, T_b_v] = hausenBC(Y_p + L/2, S.P_hw);
A.h_pipe_v_dl = dlarray(reshape(h_pipe_v, 1, []), 'CB');
A.T_b_v_dl    = dlarray(reshape(T_b_v,    1, []), 'CB');

A.XYZ_pipe_anchor = dlarray(feat_fn_L(X(idx_pipe_anchor), Y(idx_pipe_anchor), ...
                                      Z(idx_pipe_anchor)), 'CB');

A.XYZ_ext_L = dlarray(feat_fn_L(X_eL, Y_eL, Z_eL), 'CB');
A.n_ext_L = dlarray([nx(idx_ext_L); ny(idx_ext_L); nz(idx_ext_L)], 'CB');
A.k_ext_L_v = dlarray(k_plate * ones(1, numel(idx_ext_L)), 'CB');

A.XYZ_ext_U = dlarray(feat_fn_U(X(idx_ext_U), Y(idx_ext_U), Z(idx_ext_U)), 'CB');
A.n_ext_U = dlarray([nx(idx_ext_U); ny(idx_ext_U); nz(idx_ext_U)], 'CB');
A.k_ext_U_v = dlarray(k_block * ones(1, numel(idx_ext_U)), 'CB');

A.XYZ_intf_all_L = dlarray(feat_fn_L(X_if, Y_if, Z_if), 'CB');
A.XYZ_intf_all_U = dlarray(feat_fn_U(X_if, Y_if, Z_if), 'CB');
A.XYZ_intf_minus = dlarray(feat_fn_L(X(idx_intf_minus), Y(idx_intf_minus), Z(idx_intf_minus)), 'CB');
A.XYZ_intf_plus  = dlarray(feat_fn_U(X(idx_intf_plus), Y(idx_intf_plus), Z(idx_intf_plus)), 'CB');
A.XYZ_upper_internal = dlarray(feat_fn_U(X(idx_int_U), Y(idx_int_U), Z(idx_int_U)), 'CB');
A.XYZ_weak_U = dlarray(feat_fn_U(S.X_weak_U, S.Y_weak_U, S.Z_weak_U), 'CB');
A.T_weak_U_dl = dlarray(reshape(S.T_weak_U, 1, []), 'CB');

tau_pipe = [zeros(1, numel(idx_pipe_L)); ones(1, numel(idx_pipe_L)); zeros(1, numel(idx_pipe_L))];
A.tau_pipe = dlarray(tau_pipe, 'CB');
A.tau_ext_L = compute_tangent(A.n_ext_L);
A.tau_ext_U = compute_tangent(A.n_ext_U);

A.T_pipe_pseudo_dl = dlarray(reshape(S.T_pipe_pseudo, 1, []), 'CB');
A.T_ext_pseudo_dl  = dlarray(reshape(S.T_ext_pseudo,  1, []), 'CB');

A.XYZ_int_L_mX  = dlarray(feat_fn_L(W - X_L, Y_L, Z_L), 'CB');
A.XYZ_ext_L_mX  = dlarray(feat_fn_L(W - X_eL, Y_eL, Z_eL), 'CB');
A.XYZ_pipe_L_mX = dlarray(feat_fn_L(W - X_p, Y_p, Z_p), 'CB');
A.XYZ_intf_L_mX = dlarray(feat_fn_L(W - X_if, Y_if, Z_if), 'CB');
A.XYZ_int_U_mX  = dlarray(feat_fn_U(W - X_U_all, Y_U_all, Z_U_all), 'CB');
A.XYZ_ext_U_mX  = dlarray(feat_fn_U(W - X(idx_ext_U), Y(idx_ext_U), Z(idx_ext_U)), 'CB');

A.h_ext=h_ext; A.T_cool=T_cool; A.T_air=T_air;
A.k_plate=k_plate; A.k_block=k_block; A.Q_heat=Q_heat;
A.W=W; A.L=L; A.H=H; A.D=D;
A.T_center=S.T_center; A.T_half=S.T_half;
A.n_ext_orig=S.n_ext_orig;
end

% ==========================================================================
function lam = target_weights()
% 与 train 的 target 结构相同（权重值不改变 diag，仅为调用完整性）
lam = struct();
lam.pde_L=3.0; lam.pipe_L=1000.0; lam.outer_L=2000.0; lam.monotonic=2.0;
lam.temp_lb=200.0; lam.intf=100.0; lam.network_cons=100.0; lam.pde_U=0.01;
lam.outer_U=50.0; lam.upper_unif=40.0; lam.weak_U=3000.0; lam.grad_pen=1e-3;
lam.sym=200.0; lam.guide_U=20.0; lam.tL_ref=30000.0; lam.res_L=3.0;
lam.outer_temp_L=3000.0; lam.int_temp_L=1000.0; lam.pipe_data=2000.0;
lam.outer_data=5000.0;
end

% ==========================================================================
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

% ==========================================================================