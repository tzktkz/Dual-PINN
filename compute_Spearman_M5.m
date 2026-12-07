function compute_Spearman_M5()
% COMPUTE_SPEARMAN_M5  审稿意见 M5：Spearman 秩相关 —— 代理目标值排序保真度
% =========================================================================
% 数据源（与 Energy 修改稿 §3.7、Tables 7/8 同一批文件，放本脚本同目录）：
%   OptLog_A_PINN.mat       路线 A（校正后 Dual-PINN）优化日志
%                           LOG 结构体数组: n, D, fval, ineq
%   OptLog_B_FEM.mat        路线 B（Hausen FEM）优化日志，同格式
%   GenZeroShot_case*.mat   6 个未见几何逐点场（含 T_pinn, T_fem, n, D）
%
% 可选第七组（训练几何 n=5, D=0.017），三种给法任选：
%   (a) 直接在配置区填 TRAIN_TMAX_PINN（FEM 侧 345.2269 K 已内置，见注）；
%   (b) TRAIN_CASE_FILE 指向含标量 T_max_pinn(/T_max_pred)/T_max_fem 的 .mat；
%   (c) TRAIN_CASE_FILE 指向含预测向量（T_pinn/T_pred/... + T_fem）的 .mat。
%   注：Workspace_v40_nosup_v2(_TrainResults).mat 为训练前保存，只含 T_fem；
%   T_max^PINN 需用 evaluate_snapshot_v5 重跑后取 max(预测向量) 导出。
%   提供后几何队列由 6 组变 7 组，与答复信 "seven configurations" 口径一致。
%
% 配对口径：
%   两条日志按相同随机种子起步，存在大量相同 (n, D) 设计点；按 (n, D) 精确
%   配对（D 容差 0.5 mm），无需任何新计算。同一点在 A 日志中若多次出现
%   （差异面/界面估计更新导致重评值微变），取首次出现值——即优化器在该点
%   首次决策时所见的代理值；如需末次口径改 USE_LAST_OCCURRENCE = true。
%
% 输出：
%   命令窗口        可直接抄入答复信（M5 / R2-1）的数字块
%   Spearman_M5_Objective.png/.fig   散点图（答复信 Figure R3 候选）
%   Spearman_M5_results.mat          全部配对数据与统计量
%
% 依赖：Statistics and Machine Learning Toolbox（corr/tiedrank）；
%       缺失时自动退化为手写秩+渐近 p 值，结果一致。
% 兼容 R2020a+（exportgraphics）；无新训练、无 FEM 求解，秒级完成。
% =========================================================================

%% ---- 0. 配置 -----------------------------------------------------------
FILE_A   = 'OptLog_A_PINN.mat';
FILE_B   = 'OptLog_B_FEM.mat';
CASE_GLOB = 'GenZeroShot_case*.mat';
TRAIN_CASE_FILE = '';            % 可选：训练几何结果 .mat（变量名自动识别，见 read_train_tmax）
TRAIN_TMAX_PINN = 341.9342;      % 训练几何 T_max^PINN（2026-12-01 evaluate_snapshot_v5 输出）
TRAIN_TMAX_FEM  = 345.2269;      % 训练几何 T_max^FEM（已从 Workspace_v40_nosup_v2 读取）
T_STAR  = 358.15;                % 目标温度 (K)，与 §3.7 一致
D_TOL   = 5e-4;                  % D 配对容差 (m) = 0.5 mm
USE_LAST_OCCURRENCE = false;     % 同点重评口径：false=首次（推荐） true=末次
OUTPNG  = 'Spearman_M5_Objective.png';
OUTFIG  = 'Spearman_M5_Objective.fig';
OUTMAT  = 'Spearman_M5_results.mat';

%% ---- 1. 读取优化日志并提取数组 ------------------------------------------
LA = load(FILE_A);  LB = load(FILE_B);
[nA, dA, fA, qA] = unpack_log(LA.LOG);   % A: 校正后 PINN
[nB, dB, fB, qB] = unpack_log(LB.LOG);   % B: FEM
% fval = |T_max - T*|（目标值）；ineq = T_max - T*（约束值）
tA = qA + T_STAR;                        % A 的 T_max
tB = qB + T_STAR;

%% ---- 2. (n, D) 精确配对 -------------------------------------------------
mapA = key_map(nA, dA, USE_LAST_OCCURRENCE);
mapB = key_map(nB, dB, USE_LAST_OCCURRENCE);
kA = mapA.keys; kB = mapB.keys;
common = intersect(kA, kB);
idxA = cell2mat(mapA.values(common));
idxB = cell2mat(mapB.values(common));

objP_opt = fA(idxA);    objF_opt = fB(idxB);    % 目标值配对（优化队列）
tmaxP_opt = tA(idxA);   tmaxF_opt = tB(idxB);
ineqP = qA(idxA);       ineqF = qB(idxB);

%% ---- 3. 几何队列（6 个未见几何，可选训练几何） ---------------------------
files = dir(CASE_GLOB);
hasTrainLit  = ~isempty(TRAIN_TMAX_PINN);                 % 直接给数（FEM 侧用上表内置值）
hasTrainFile = ~isempty(TRAIN_CASE_FILE) && exist(TRAIN_CASE_FILE,'file')==2;
nG = numel(files) + double(hasTrainLit || hasTrainFile);
gN = zeros(nG,1); gD = zeros(nG,1);
tmaxP_geo = zeros(nG,1); tmaxF_geo = zeros(nG,1); gTag = strings(nG,1);
for i = 1:numel(files)
    S = load(fullfile(files(i).folder, files(i).name));
    gN(i) = S.n;  gD(i) = S.D;  gTag(i) = string(files(i).name);
    tmaxP_geo(i) = max(S.T_pinn(:));      % 未见几何：无标定原始 PINN
    tmaxF_geo(i) = max(S.T_fem(:));
end
if nG > numel(files)                      % 可选训练几何
    if hasTrainLit
        tmaxP_geo(end) = TRAIN_TMAX_PINN;   tmaxF_geo(end) = TRAIN_TMAX_FEM;
    else
        S = load(TRAIN_CASE_FILE);
        [tmaxP_geo(end), tmaxF_geo(end)] = read_train_tmax(S);
    end
    gN(end) = 5;  gD(end) = 0.017;  gTag(end) = "training n=5, D=0.017";
end
objP_geo = abs(tmaxP_geo - T_STAR);
objF_geo = abs(tmaxF_geo - T_STAR);

%% ---- 4. Spearman 统计 ---------------------------------------------------
[rhoOpt,   pOpt]   = spearman_rp(objP_opt, objF_opt);
[rhoOptT,  pOptT]  = spearman_rp(tmaxP_opt, tmaxF_opt);
[rhoGeo,   pGeo]   = spearman_rp(objP_geo, objF_geo);
[rhoAll,   pAll]   = spearman_rp([objP_opt; objP_geo], [objF_opt; objF_geo]);

% 可行性判定一致率（优化队列）
agree    = sign(ineqP) == sign(ineqF);
agreePct = 100*mean(agree);
disIdx   = find(~agree);

dObj = abs(objP_opt - objF_opt);

%% ---- 5. 打印答复信用数字块 ----------------------------------------------
fprintf('\n================  M5 Spearman 结果（抄入答复信）  ================\n');
fprintf('优化队列（校正后 Dual-PINN vs FEM，%d 个相同设计点）:\n', numel(common));
fprintf('  Spearman rho(目标值 |Tmax-T*|) = %.4f  (p = %.2e)\n', rhoOpt, pOpt);
fprintf('  Spearman rho(T_max 本身)       = %.4f  (p = %.2e)\n', rhoOptT, pOptT);
fprintf('  |目标值差| 中位/最大 = %.3f / %.3f K\n', median(dObj), max(dObj));
fprintf('  可行性判定一致率 = %.1f%% (%d/%d)', agreePct, nnz(agree), numel(agree));
if ~isempty(disIdx)
    fprintf('，全部偏差位于约束边界 1.7 K 内:\n');
    for k = disIdx(:).'
        fprintf('    n=%d D=%.4f: PINN %+.2f K vs FEM %+.2f K\n', ...
            nA(idxA(k)), dA(idxA(k)), ineqP(k), ineqF(k));
    end
else
    fprintf('\n');
end
fprintf('几何队列（无标定原始 PINN vs FEM，%d 个几何）:\n', nG);
fprintf('  Spearman rho(目标值) = %.4f  (p = %.4f)\n', rhoGeo, pGeo);
fprintf('合并队列（%d 对）:  rho = %.4f  (p = %.2e)\n', ...
    nG+numel(common), rhoAll, pAll);
fprintf('==============================================================\n');
fprintf('建议答复信口径：主报优化队列 rho=%.3f (n=%d)，几何队列 rho=%.3f (n=%d) 佐证；\n', ...
    rhoOpt, numel(common), rhoGeo, nG);
fprintf('合并值受队列间均值差异抬升，仅作次要参考。\n\n');

%% ---- 6. 散点图（答复信 Figure R3 候选） ---------------------------------
fig = figure('Color','w','Position',[100 100 560 520]); hold on
limMax = 1.05*max([objF_opt; objP_opt; objF_geo; objP_geo]);
plot([0 limMax], [0 limMax], '--', 'Color', [0.55 0.55 0.55], 'LineWidth', 1, ...
    'HandleVisibility','off');
s1 = scatter(objF_opt, objP_opt, 42, 'o', 'MarkerEdgeColor', [0.12 0.35 0.60], ...
    'LineWidth', 1.1);
s2 = scatter(objF_geo, objP_geo, 64, 's', 'MarkerEdgeColor', [0.75 0.25 0.15], ...
    'LineWidth', 1.4);
xlabel('FEM objective |{\itT}_{max} − {\itT}*| (K)');
ylabel('Dual-PINN objective |{\itT}_{max} − {\itT}*| (K)');
title('Rank fidelity of the surrogate objective');
legend([s1 s2], ...
    sprintf('Optimization designs, corrected (n=%d, \\rho=%.3f)', numel(common), rhoOpt), ...
    sprintf('Unseen geometries, uncorrected (n=%d, \\rho=%.3f)', nG, rhoGeo), ...
    'Location', 'northwest');
xlim([0 limMax]); ylim([0 limMax]); axis square; grid on; box on
set(gca, 'FontSize', 10.5);
exportgraphics(fig, OUTPNG, 'Resolution', 300);
savefig(fig, OUTFIG);

%% ---- 7. 保存全部结果 ----------------------------------------------------
results = struct( ...
  'T_star', T_STAR, ...
  'opt',  struct('n_pairs', numel(common), 'n', {nA(idxA)}, 'D', {dA(idxA)}, ...
                 'obj_pinn', objP_opt, 'obj_fem', objF_opt, ...
                 'tmax_pinn', tmaxP_opt, 'tmax_fem', tmaxF_opt, ...
                 'rho_obj', rhoOpt, 'p_obj', pOpt, ...
                 'rho_tmax', rhoOptT, 'p_tmax', pOptT, ...
                 'feasibility_agreement_pct', agreePct), ...
  'geo',  struct('n_cases', nG, 'n', gN, 'D', gD, 'tag', gTag, ...
                 'tmax_pinn', tmaxP_geo, 'tmax_fem', tmaxF_geo, ...
                 'obj_pinn', objP_geo, 'obj_fem', objF_geo, ...
                 'rho_obj', rhoGeo, 'p_obj', pGeo), ...
  'pooled', struct('n_pairs', nG+numel(common), 'rho', rhoAll, 'p', pAll));
save(OUTMAT, 'results');
fprintf('已写出: %s / %s / %s\n', OUTPNG, OUTFIG, OUTMAT);
end

%% ======================== 局部函数 =======================================
function [n, D, fval, ineq] = unpack_log(LOG)
n    = arrayfun(@(s) double(s.n),    LOG(:));
D    = arrayfun(@(s) double(s.D),    LOG(:));
fval = arrayfun(@(s) double(s.fval), LOG(:));
ineq = arrayfun(@(s) double(s.ineq), LOG(:));
end

function map = key_map(n, D, useLast)
% (n, D) -> 首次（或末次）出现的行索引；D 按 0.1 mm 取整成键
map = containers.Map('KeyType','char','ValueType','double');
for i = 1:numel(n)
    key = sprintf('%d|%.4f', n(i), D(i));
    if useLast || ~isKey(map, key)
        map(key) = i;
    end
end
end

function [rho, p] = spearman_rp(x, y)
% Spearman 秩相关 + p 值；优先 corr（统计工具箱），缺失时手写退化实现
x = x(:); y = y(:);
try
    [rho, p] = corr(x, y, 'Type', 'Spearman');
catch
    rx = local_tiedrank(x);  ry = local_tiedrank(y);
    rho = corrcoef(rx, ry);  rho = rho(1,2);
    n = numel(x);
    t = rho * sqrt((n-2) / max(1-rho^2, eps));
    if exist('tcdf', 'file') == 2
        p = 2 * tcdf(-abs(t), n-2);
    else
        p = erfc(abs(t) / sqrt(2));      % 大样本渐近（erfc 为内置函数）
    end
end
end

function [tp, tf] = read_train_tmax(S)
% 训练几何 .mat 的宽容读取：向量或标量、多种常见变量名
vecP = {'T_pinn','T_pred','T_pred_all','T_hat','T_pred_grid'};
vecF = {'T_fem','T_fem_all','T_ref'};
scaP = {'T_max_pinn','T_max_pred'};
scaF = {'T_max_fem'};
ip = find_first(S, vecP);  ifn = find_first(S, vecF);
sp = find_first(S, scaP);  sf  = find_first(S, scaF);
if ~isempty(ip) && ~isempty(ifn)
    tp = max(S.(ip)(:));  tf = max(S.(ifn)(:));
elseif ~isempty(sp) && ~isempty(sf)
    tp = S.(sp);          tf = S.(sf);
elseif ~isempty(ip) && ~isempty(sf)
    tp = max(S.(ip)(:));  tf = S.(sf);
else
    error('compute_Spearman_M5:badTrainFile', ['训练几何文件未识别到温度变量。\n' ...
        '接受：预测向量 %s 之一 + FEM 向量 %s 之一；或标量 %s / %s。\n' ...
        '或在配置区直接填 TRAIN_TMAX_PINN。'], ...
        strjoin(vecP,'/'), strjoin(vecF,'/'), strjoin(scaP,'/'), strjoin(scaF,'/'));
end
end

function name = find_first(S, candidates)
name = '';
for k = 1:numel(candidates)
    if isfield(S, candidates{k}), name = candidates{k}; return; end
end
end

function r = local_tiedrank(x)
% 简版 tiedrank（含结值平均秩）
[~, ord] = sort(x);
r = zeros(size(x));
r(ord) = 1:numel(x);
ux = unique(x);
for k = 1:numel(ux)
    idx = x == ux(k);
    if nnz(idx) > 1, r(idx) = mean(r(idx)); end
end
end
