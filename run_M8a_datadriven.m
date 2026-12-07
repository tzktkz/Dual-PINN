function run_M8a_datadriven(phase)
% run_M8a_datadriven — R1-M8(a) 纯数据驱动网络对照实验驱动脚本
% 评审原文："(a) a purely data-driven network …"（M8 比较代理模型备选）
% 答复信承诺：same architecture, supervised only by the FEM anchors of the
%   same geometries, no physics terms
%
% 用法：
%   run_M8a_datadriven(1)   % 训练（仅 3 项 FEM 锚点损失，无二阶导，预计
%                         %   明显快于双网络的 ~51 min）+ 训练几何评估
%   run_M8a_datadriven(2)   % 汇总训练几何结果（为 Table R6 第一行取数）
%   run_M8a_datadriven(3)   % 打补丁生成 zero-shot 脚本副本并跑 6 几何泛化
%                         %   （为 Table R6 第 2–7 行取数，约 2–3 min FEM）
%
% ★ 前置依赖（2 个新文件放本目录，原有脚本零改动）：
%   1) train_datadriven_v1.m  — 数据驱动训练函数（43 参签名与双网络版一致；
%      内部仅换 dlfeval 目标与诊断记录）
%   2) loss_datadriven_v1.m   — 纯数据损失（53 参签名与 loss_nosup_v2 一致；
%      仅 L19 管壁锚点 + L20 外表面锚点 + 上板弱锚点，权重/ramp 不变）
%   评估沿用 evaluate_snapshot_v5.m（架构与快照格式完全一致，无需改动）。
%
% 原理（与 M4 相同模式）：
%   phase 1  复制主脚本，打一处精确补丁：
%              train_PINN_v40_nosup_v2( → train_datadriven_v1(
%            写入 M8a_datadriven/ 运行；diary 到 log_M8a_datadriven.txt；
%            产物改名归档（Snapshot/Workspace×2）。
%   phase 2  从 TrainResults mat 与日志提取结果并打印对照。
%   phase 3  复制 run_generalization_zeroshot.m，打两处精确补丁：
%              ① snapfile 改指 Snapshot_M8a_datadriven_Epoch3000.mat
%              ② 全部 'GenZeroShot_' 输出名加 'M8a' 前缀（不覆盖双网络结果）
%            然后运行 6 几何 zero-shot 评估。

SRC_MAIN = 'PINN_v40_Main_nosup_v2.m';
CALL_OLD = 'train_PINN_v40_nosup_v2(';
CALL_NEW = 'train_datadriven_v1(';
SRC_ZS   = 'run_generalization_zeroshot.m';
TAG      = 'datadriven';
ROOT = pwd;
BASELINE_TR = fullfile(ROOT, 'baseline_A_full_backup', 'Workspace_v40_nosup_v2_TrainResults.mat');

if nargin < 1, phase = 1; end
addpath(ROOT);

switch phase
% ======================================================================
  case 1
    assert(exist('train_datadriven_v1.m','file')==2, ...
        '缺少 train_datadriven_v1.m——先把它放到本目录');
    assert(exist('loss_datadriven_v1.m','file')==2, ...
        '缺少 loss_datadriven_v1.m——先把它放到本目录');
    assert(exist('evaluate_snapshot_v5.m','file')==2, ...
        '缺少 evaluate_snapshot_v5.m（数据驱动快照架构相同，直接复用）');
    snap_done = fullfile(ROOT, sprintf('Snapshot_M8a_%s_Epoch3000.mat', TAG));
    if exist(snap_done,'file')==2
        fprintf('快照已存在，跳过训练: %s\n', snap_done); return;
    end
    workdir = fullfile(ROOT, ['M8a_' TAG]);
    if ~exist(workdir,'dir'), mkdir(workdir); end

    % --- 抢救：上轮训练完成但归档被打断 ---
    if exist(fullfile(workdir,'Snapshot_Epoch3000.mat'),'file')==2
        fprintf('发现未归档产物，直接归档\n');
        archive_M8a(workdir, ROOT, TAG); return;
    end

    % --- 打补丁：一处精确替换（带断言）；评估调用 evaluate_snapshot_v5 不动 ---
    txt = fileread(SRC_MAIN);
    assert(contains(txt, CALL_OLD), '主脚本中找不到调用点 %s', CALL_OLD);
    txt = strrep(txt, CALL_OLD, CALL_NEW);
    fid = fopen(fullfile(workdir, SRC_MAIN),'w'); fwrite(fid, txt); fclose(fid);
    fprintf('补丁: %s -> %s（主脚本副本，原件不动；评估仍用 evaluate_snapshot_v5）\n', ...
        CALL_OLD, CALL_NEW);

    logfile = fullfile(ROOT, sprintf('log_M8a_%s.txt', TAG));
    diary(logfile);
    try
        cd(workdir);
        run(SRC_MAIN(1:end-2));   % 主脚本一条跑完：FEM→配点→训练→存盘→评估
        cd(ROOT);
    catch ME
        cd(ROOT); diary off;
        fprintf(2, 'M8(a) 训练失败: %s\n', ME.message);
        rethrow(ME);
    end
    diary off;
    archive_M8a(workdir, ROOT, TAG);
    fprintf('\n训练完成。下一步：run_M8a_datadriven(2)\n');

% ======================================================================
  case 2
    % --- 汇总训练几何结果（Table R6 第一行） ---
    tr_dd = fullfile(ROOT, sprintf('Workspace_M8a_%s_TrainResults.mat', TAG));
    assert(exist(tr_dd,'file')==2, '缺少 %s（先跑 phase 1）', tr_dd);

    h_dd = probe_loss_history(tr_dd);
    fprintf('数据驱动 loss 历史: %d 点, 末值 %.3e\n', numel(h_dd), h_dd(end));
    if exist(BASELINE_TR,'file')==2
        h_du = probe_loss_history(BASELINE_TR);
        fprintf('双网络基线 loss 历史: %d 点, 末值 %.3e（口径不同，仅参考）\n', ...
            numel(h_du), h_du(end));
    end

    S = load(tr_dd);
    if isfield(S,'metrics')
        m = S.metrics;
        if isfield(m,'piped_history')
            fprintf('\n===== 三项锚点损失（末值 / 初值） =====\n');
            fprintf('  L19 PipeD : %.4e / %.4e\n', m.piped_history(end), m.piped_history(1));
            fprintf('  L20 OutD  : %.4e / %.4e\n', m.outd_history(end), m.outd_history(1));
            fprintf('  Weak_U    : %.4e / %.4e\n', m.weak_history(end), m.weak_history(1));
            fprintf('  T_mean_L  : %.2f K（基线 300.34 K）\n', m.tl_history(end));
            fprintf('  T_mean_U  : %.2f K（基线 341.3 K）\n', m.tu_history(end));
        end
        if isfield(m,'train_time_sec')
            fprintf('  纯训练耗时: %.1f s = %.1f min\n', m.train_time_sec, m.train_time_sec/60);
        end
    end

    % --- 从日志提取 evaluate_snapshot_v5 的整体误差行 ---
    % 双策略：先试中文锚点；失败则退到纯 ASCII 锚点（规避 diary GBK/UTF-8
    % 编码不一致风险）。评估表共 7 行 mean/median/max（整体+6 分区），
    % "整体"是每个评估块的第 1 行，即最后一组 7 行的倒数第 7 个。
    logfile = fullfile(ROOT, sprintf('log_M8a_%s.txt', TAG));
    if exist(logfile,'file')==2
        ltxt = fileread(logfile);
        tk = regexp(ltxt, '整体:\s*mean=([\d.]+),\s*median=([\d.]+),\s*max=([\d.]+)', 'tokens');
        if ~isempty(tk)
            tk = tk{end};   % 取最后一次评估
        else
            tka = regexp(ltxt, 'mean=([\d.]+),\s*median=([\d.]+),\s*max=([\d.]+)', 'tokens');
            if numel(tka) >= 7
                tk = tka{end-6};   % 最后一个评估块的"整体"行
            elseif ~isempty(tka)
                tk = tka{1};
            end
        end
        if ~isempty(tk)
            fprintf('\n===== M8(a) 训练几何误差（数据驱动，摘自日志） =====\n');
            fprintf('  整体: mean=%s K, median=%s K, max=%s K\n', tk{1}, tk{2}, tk{3});
            fprintf('  双网络基线: mean=4.18, median=2.91, max=24.50 K（对照）\n');
        else
            fprintf('\n日志中未找到整体误差行——请人工查看日志末尾评估段\n');
        end
    end

    fprintf(['\n把本段输出贴给我，我回填答复信 Table R6 第一行。\n' ...
             '然后跑 run_M8a_datadriven(3) 取 6 个新几何的泛化行。\n']);

% ======================================================================
  case 3
    % --- zero-shot 泛化：数据驱动快照 × 6 新几何（Table R6 第 2–7 行） ---
    snap_dd = fullfile(ROOT, sprintf('Snapshot_M8a_%s_Epoch3000.mat', TAG));
    assert(exist(snap_dd,'file')==2, '缺少 %s（先跑 phase 1）', snap_dd);
    assert(exist(SRC_ZS,'file')==2, '缺少 %s', SRC_ZS);

    ZS_NEW = 'run_generalization_zeroshot_M8a.m';
    txt = fileread(SRC_ZS);
    old_snap = 'snapfile = ''Snapshot_Epoch3000.mat'';';
    new_snap = sprintf('snapfile = ''Snapshot_M8a_%s_Epoch3000.mat'';', TAG);
    assert(contains(txt, old_snap), 'zero-shot 脚本中找不到快照行：%s', old_snap);
    txt = strrep(txt, old_snap, new_snap);
    assert(contains(txt, 'GenZeroShot_'), 'zero-shot 脚本中找不到 GenZeroShot_ 输出名');
    txt = strrep(txt, 'GenZeroShot_', 'GenZeroShot_M8a_');   % 不覆盖双网络结果
    fid = fopen(fullfile(ROOT, ZS_NEW),'w'); fwrite(fid, txt); fclose(fid);
    fprintf('补丁①: 快照 -> Snapshot_M8a_%s_Epoch3000.mat\n', TAG);
    fprintf('补丁②: 输出名 GenZeroShot_ -> GenZeroShot_M8a_（双网络结果不受影响）\n');
    fprintf('已生成 %s，开始运行（6 个 FEM 求解 + 推理，约 2–3 min）...\n\n', ZS_NEW);

    logfile = fullfile(ROOT, 'log_M8a_zeroshot.txt');
    diary(logfile);
    try
        run(ZS_NEW(1:end-2));
    catch ME
        diary off;
        fprintf(2, 'M8(a) zero-shot 失败: %s\n', ME.message);
        rethrow(ME);
    end
    diary off;
    fprintf(['\nzero-shot 完成。把 log_M8a_zeroshot.txt 的汇总表贴给我，\n' ...
             '我连同 phase 2 的训练几何行一起回填 Table R6。\n']);
end
end

% --------------------------------------------------------------------------
function archive_M8a(workdir, ROOT, TAG)
moves = {'Snapshot_Epoch3000.mat', sprintf('Snapshot_M8a_%s_Epoch3000.mat', TAG); ...
         'Workspace_v40_nosup_v2.mat', sprintf('Workspace_M8a_%s.mat', TAG); ...
         'Workspace_v40_nosup_v2_TrainResults.mat', sprintf('Workspace_M8a_%s_TrainResults.mat', TAG)};
for m = 1:size(moves,1)
    srcf = fullfile(workdir, moves{m,1});
    if exist(srcf,'file')==2
        movefile(srcf, fullfile(ROOT, moves{m,2}));
        fprintf('  归档: %s\n', moves{m,2});
    else
        warning('未找到预期产物 %s——请核对实际存盘名', moves{m,1});
    end
end
end

% --------------------------------------------------------------------------
function h = probe_loss_history(matfile)
% 优先 metrics.loss_history；否则顶层探测；否则向 struct 内下探一层
S = load(matfile);
if isfield(S, 'metrics') && isstruct(S.metrics) && isfield(S.metrics, 'loss_history')
    h = double(S.metrics.loss_history); h = h(:).';
    fprintf('  [%s] 采用 metrics.loss_history\n', matfile);
    return;
end
cands = {};
fn = fieldnames(S);
for i = 1:numel(fn)
    v = S.(fn{i});
    if isnumeric(v) && isvector(v) && numel(v) >= 2500 && numel(v) <= 3500
        cands{end+1} = fn{i}; %#ok<AGROW>
    end
end
for i = 1:numel(cands)
    if contains(cands{i}, 'loss', 'IgnoreCase', true)
        h = double(S.(cands{i})); h = h(:).';
        fprintf('  [%s] 采用字段 %s\n', matfile, cands{i});
        return;
    end
end
if ~isempty(cands)
    h = double(S.(cands{1})); h = h(:).';
    fprintf('  [%s] 采用字段 %s（按长度推断）\n', matfile, cands{1});
    return;
end
for i = 1:numel(fn)
    v = S.(fn{i});
    if isstruct(v) && isscalar(v)
        sf = fieldnames(v);
        for j = 1:numel(sf)
            vv = v.(sf{j});
            if isnumeric(vv) && isvector(vv) && numel(vv) >= 2500 && numel(vv) <= 3500 ...
                    && contains(sf{j}, 'loss', 'IgnoreCase', true)
                h = double(vv); h = h(:).';
                fprintf('  [%s] 采用 %s.%s\n', matfile, fn{i}, sf{j});
                return;
            end
        end
    end
end
error('在 %s 中找不到长度≈3000 的 loss 历史向量，请人工检查字段', matfile);
end
