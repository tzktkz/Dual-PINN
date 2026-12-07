function diag_interface_jump()
% diag_interface_jump — R2-2/Table R7 前置诊断：界面温度跳变 L_tc 的空间分布
% 目的：确认双网络收敛点 L_tc=27.5 K RMS 的空间结构——是否集中于近管冷区
%   （下板网络跟随 FEM 变冷、上板网络被弱锚点钉在 ~340 K 的架构盲区），
%   为 Table R7 中该行的措辞提供分布证据。
% 输出（双网络 / 数据驱动 两个模型对照）：
%   ① |T_L − T_U| 在界面节点的总体统计（RMS/mean/p50/p90/max）
%   ② 按 sdf（到管壁距离）分组的 RMS 与节点数
%   ③ T_L − T_FEM 与 T_U − T_FEM 各自误差（定位"盲区"在哪一侧）
%   ④ 界面跳变分布图 Diag_intf_jump.png（x–y 散点，两模型对照）
%   ⑤ Diag_intf_jump.mat 存档 + DIAG_ 标记行
%
% 用法：放入工作目录（与 Workspace_v40_nosup_v2.mat 或
%   baseline_A_full_backup\、Workspace_M8a_datadriven.mat 同目录），运行：
%     >> diag_interface_jump

ROOT = pwd; addpath(ROOT);

ws_dual = '';
cands = {fullfile(ROOT,'baseline_A_full_backup','Workspace_v40_nosup_v2.mat'), ...
         fullfile(ROOT,'Workspace_v40_nosup_v2.mat')};
for i = 1:numel(cands)
    if exist(cands{i},'file')==2, ws_dual = cands{i}; break; end
end
assert(~isempty(ws_dual), '找不到双网络基线工作区');
ws_list = {ws_dual, fullfile(ROOT,'Workspace_M8a_datadriven.mat')};
model_name = {'Dual-PINN', 'Data-driven'};

R = cell(1,2);
for m = 1:2
    S = load(ws_list{m});
    assert(isfield(S,'net_L') && isfield(S,'net_U'), '工作区缺 net_L/net_U');
    assert(isfield(S,'F3'), '工作区缺 F3（FEM 插值器）——请确认工作区为主脚本完整保存');
    net_L = S.net_L; net_U = S.net_U;

    X=S.X; Y=S.Y; Z=S.Z; W=S.W; L=S.L; H=S.H; D=S.D; n=S.n;
    pipe_xc=S.pipe_xc; T_cool=S.T_cool;
    T_center=S.T_center; T_half=S.T_half;
    idx_if = S.idx_intf_all;

    feat_fn_L = @(x,y,z) build_features_lower(x, y, z, pipe_xc, W, L, H, D, n);
    feat_fn_U = @(x,y,z) build_features_upper(x, y, z, W, L, H);

    T_intf_est  = mean(S.T_weak_U);
    theta_contact = 0.80;  coef_L = 0.40;  coef_U = 0.10;
    T_intf_L_eff = T_cool + theta_contact * (T_intf_est - T_cool);
    clamp_fn = @(x) 2.0 * tanh(x / 2.0);

    X_if = X(idx_if);  Y_if = Y(idx_if);  Z_if = Z(idx_if);

    fL = dlarray(feat_fn_L(X_if, Y_if, Z_if), 'CB');
    fU = dlarray(feat_fn_U(X_if, Y_if, Z_if), 'CB');
    if canUseGPU
        fL = gpuArray(fL); fU = gpuArray(fU);
    else
        net_L = dlupdate(@gather, net_L);
        net_U = dlupdate(@gather, net_U);
    end

    % 与 loss / predict_T_* 完全相同的硬约束前向
    T_L = double(extractdata(T_intf_L_eff + T_half*coef_L * clamp_fn(forward(net_L, fL))));
    T_U = double(extractdata(T_intf_est   + T_half*coef_U * clamp_fn(forward(net_U, fU))));
    T_F = double(S.F3(X_if, Y_if, Z_if));
    T_F = T_F(:).';  T_L = T_L(:).';  T_U = T_U(:).';

    % sdf：到最近管壁的距离（m）——与 build_features_lower 同定义
    if numel(pipe_xc) > 1
        dx_min = min(abs(X_if(:) - pipe_xc(:).'), [], 2).';
    else
        dx_min = abs(X_if - pipe_xc(1));
    end
    r_eff = sqrt(dx_min.^2 + (Z_if - D/2).^2);
    sdf = r_eff - D/2;

    R{m} = struct('X_if',X_if,'Y_if',Y_if,'Z_if',Z_if,'sdf',sdf, ...
                  'T_L',T_L,'T_U',T_U,'T_F',T_F,'jump',T_L - T_U, ...
                  'eL',T_L - T_F,'eU',T_U - T_F,'name',model_name{m});
end

% ================= 统计输出 =================
% 注意：界面节点在 z≈H 平面，管冠在 z=D，界面上 sdf 最小值≈(z_if−D)≈3 mm，
% 分组阈值须按界面平面的实际量程设置。
groups = {[0, 0.005], [0.005, 0.015], [0.015, Inf]};
gname  = {'sdf<5mm(近管)', '5-15mm', '>15mm(远管)'};
for m = 1:2
    r = R{m};
    fprintf('\n========== %s：界面温度跳变分布（%d 节点） ==========\n', r.name, numel(r.jump));
    aj = abs(r.jump);
    fprintf('  |T_L−T_U|: RMS=%.2f K, mean=%.2f, p50=%.2f, p90=%.2f, max=%.2f K\n', ...
        sqrt(mean(aj.^2)), mean(aj), pct_local(aj,50), pct_local(aj,90), max(aj));
    fprintf('  T_L−T_FEM: mean=%+.2f, RMS=%.2f K   （下板侧应≈界面区 MAE 2.87 K）\n', ...
        mean(r.eL), sqrt(mean(r.eL.^2)));
    fprintf('  T_U−T_FEM: mean=%+.2f, RMS=%.2f K   （上板底面——疑似盲区）\n', ...
        mean(r.eU), sqrt(mean(r.eU.^2)));
    fprintf('  T_FEM 界面: min=%.1f, mean=%.1f, max=%.1f K\n', ...
        min(r.T_F), mean(r.T_F), max(r.T_F));
    fprintf('  T_L 界面:   min=%.1f, mean=%.1f, max=%.1f K\n', min(r.T_L), mean(r.T_L), max(r.T_L));
    fprintf('  T_U 界面:   min=%.1f, mean=%.1f, max=%.1f K\n', min(r.T_U), mean(r.T_U), max(r.T_U));
    fprintf('  --- 按 sdf 分组 ---\n');
    for g = 1:3
        sel = r.sdf >= groups{g}(1) & r.sdf < groups{g}(2);
        if nnz(sel) == 0, continue; end
        fprintf('  %-14s n=%4d | 跳变RMS=%6.2f K | T_L−FEM RMS=%5.2f | T_U−FEM RMS=%5.2f K\n', ...
            gname{g}, nnz(sel), sqrt(mean(r.jump(sel).^2)), ...
            sqrt(mean(r.eL(sel).^2)), sqrt(mean(r.eU(sel).^2)));
        fprintf('DIAG_GROUP %s g%d n=%d jumpRMS=%.3f eL_RMS=%.3f eU_RMS=%.3f\n', ...
            r.name, g, nnz(sel), sqrt(mean(r.jump(sel).^2)), ...
            sqrt(mean(r.eL(sel).^2)), sqrt(mean(r.eU(sel).^2)));
    end
    fprintf('DIAG_OVERALL %s jumpRMS=%.4f jumpP90=%.3f eL_RMS=%.4f eU_RMS=%.4f TFEM_mean=%.2f\n', ...
        r.name, sqrt(mean(aj.^2)), pct_local(aj,90), ...
        sqrt(mean(r.eL.^2)), sqrt(mean(r.eU.^2)), mean(r.T_F));
end

% ================= 分布图 =================
fig = figure('Position',[80 80 1150 460], 'Visible','off');
for m = 1:2
    r = R{m};
    subplot(1,2,m);
    scatter(r.X_if, r.Y_if, 14, r.jump, 'filled');
    axis equal tight; cb = colorbar; ylabel(cb, 'T_L − T_U (K)');
    clim([-45 5]);
    xlabel('x (m)'); ylabel('y (m)');
    title(sprintf('%s: interface jump (RMS %.1f K)', r.name, sqrt(mean(r.jump.^2))));
    grid on;
end
exportgraphics(fig, 'Diag_intf_jump.png', 'Resolution', 300);
fprintf('\n已保存 Diag_intf_jump.png\n');

save('Diag_intf_jump.mat', 'R');
fprintf('已保存 Diag_intf_jump.mat\n把屏幕统计输出贴给我，我据分布证据定 Table R7 该行措辞。\n');
end

% ==========================================================================
function p = pct_local(v, q)
% 简易百分位数（避免依赖 Statistics Toolbox 的 prctile）
v = sort(v(:));
if isempty(v), p = NaN; return; end
k = max(1, min(numel(v), round(q/100 * numel(v))));
p = v(k);
end
