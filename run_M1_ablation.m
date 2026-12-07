function run_M1_ablation(phase)
% RUN_M1_ABLATION  M1 锚点消融驱动（Energy 修改稿 R1-M1；B 组兼供 R2-1 配置(ii)）
% =========================================================================
% 五组配置（单因子剥离；A 组复用 18-D 基线结果，不重训）：
%   A_full      全锚点（基线）         —— 已有：train MAE 4.18，6 几何 6.15/8.52
%   B_free      无锚点（1D 界面源）    —— R2-1 配置 (ii) 的无锚点精度来源
%   C_pipeonly  仅管壁锚点 L19
%   D_extonly   仅外边界锚点 L20
%   E_intfonly  仅上板弱锚 L_weak_U + FEM 界面源
%
% 用法（按阶段）：
%   run_M1_ablation(0)   % DRY RUN：写 B 组配置，主脚本打印有效配置后停下，不训练
%   run_M1_ablation(1)   % 依次训练 B/C/D/E（各 ~51 min，建议过夜串行）
%   run_M1_ablation(2)   % 逐组 evaluate + 6 几何 zero-shot，采集误差数字
%   run_M1_ablation(3)   % 汇总 Table R1（CSV + Markdown + MAT + 命令窗口）
%
% ★ 开工前必做（一次性，共 4 处粘贴 + 1 行确认）：
%   1) 主脚本 PINN_v40_Main_nosup_v2.m 第 382 行后粘贴 M1_config_override_main.m；
%   2) train_PINN_v40_nosup_v2.m 的 lam 定义后粘贴 M1_config_override_train.m，
%      并按 lam 实际定义核对三个字段名（pipe_data/outer_data/weak_U）；
%   3) evaluate 脚本 snapfile 定义行之后、zeroshot 脚本 T_intf_est 与 snapfile
%      定义行之后，分别粘贴 M1_config_override_eval_zeroshot.m 中对应小块；
%   4) 干跑（phase 0）核对打印后，把下面 CONFIRMED 改为 true。
% =========================================================================

%% ---- ★ 确认点：干跑核对后改 true ----
CONFIRMED = false;

%% ---- 脚本文件名（四个均已按实际上传文件确认，勿改） ----
MAIN_SCRIPT     = 'PINN_v40_Main_nosup_v2.m';      % 主脚本（已确认）
EVAL_SCRIPT     = 'evaluate_snapshot_v5.m';        % 评估脚本（已确认）
ZEROSHOOT_SCRIPT = 'run_zeroshot_timing.m';        % 6 几何泛化脚本（已确认）
EPOCHS          = 3000;                            % 与基线一致，勿改

%% ---- 配置表（勿改） ----
configs = struct( ...
  'tag',     {'A_full','B_free','C_pipeonly','D_extonly','E_intfonly'}, ...
  'w_pipe',  { true,   false,  true,  false, false}, ...
  'w_ext',   { true,   false,  false, true,  false}, ...
  'w_weakU', { true,   false,  false, false, true }, ...
  'intf_source', {'fem_weak','analytic_1D','analytic_1D','analytic_1D','fem_weak'}, ...
  'train',   { false,  true,   true,  true,  true });

assert(phase ~= 1 || CONFIRMED, ...
    'M1: 请先跑 phase 0 干跑核对，再把 CONFIRMED 置 true。');

switch phase
case 0  % ---- DRY RUN ----
    CFG = make_cfg(configs(2), CONFIRMED, EPOCHS, '');
    CFG.dry_run = true;
    save('M1_CONFIG.mat', 'CFG');
    fprintf('已写出 M1_CONFIG.mat（B_free，dry_run=true）。现在整文件运行主脚本（F5）：\n');
    fprintf('覆盖块将打印有效配置并以 error 停止在训练之前。核对无误后：\n');
    fprintf('  1) CONFIRMED=true；2) run_M1_ablation(1)。\n');

case 1  % ---- 训练 B/C/D/E ----
    assert(CONFIRMED, 'M1: 先完成 DRY RUN（phase 0）并置 CONFIRMED=true。');
    % 保护基线 A_full 三件套：B 组训到 3000 会覆盖同名快照/工作区（改名在保存之后）
    if ~exist('baseline_A_full_backup', 'dir') && exist(sprintf('Snapshot_Epoch%04d.mat', EPOCHS), 'file')
        mkdir('baseline_A_full_backup');
        for bf = {sprintf('Snapshot_Epoch%04d.mat', EPOCHS), ...
                  'Workspace_v40_nosup_v2.mat', ...
                  'Workspace_v40_nosup_v2_TrainResults.mat'}
            if exist(bf{1}, 'file'), copyfile(bf{1}, 'baseline_A_full_backup/'); end
        end
        fprintf('已把基线 A_full 三件套备份至 baseline_A_full_backup/\n');
    end
    for k = 1:numel(configs)
        if ~configs(k).train, continue; end
        snap = sprintf('Snapshot_M1_%s_Epoch%04d.mat', configs(k).tag, EPOCHS);
        if exist(snap, 'file')   % 续跑：已完成的组直接跳过，不重训
            fprintf('跳过 %s（%s 已存在）\n', configs(k).tag, snap);
            continue;
        end
        CFG = make_cfg(configs(k), CONFIRMED, EPOCHS, snap);
        save('M1_CONFIG.mat', 'CFG');
        save('_M1_driver_state.mat', 'configs', 'k', 'snap', 'CONFIRMED', 'EPOCHS', 'MAIN_SCRIPT');
        fprintf('\n========== M1 训练 %s (%d/4) ==========\n', configs(k).tag, nnz([configs.train]) - nnz([configs(k+1:end).train]));
        run(MAIN_SCRIPT);          % 主脚本若含 clear 会清空本工作区，故已先存状态
        load('_M1_driver_state.mat');
        src = sprintf('Snapshot_Epoch%04d.mat', EPOCHS);
        assert(exist(src,'file')==2, 'M1: 未找到 %s——主脚本快照名不符，请检查。', src);
        movefile(src, snap);
        if exist('Workspace_v40_nosup_v2.mat','file')
            movefile('Workspace_v40_nosup_v2.mat', sprintf('Workspace_M1_%s.mat', configs(k).tag));
        end
        if exist('Workspace_v40_nosup_v2_TrainResults.mat','file')
            movefile('Workspace_v40_nosup_v2_TrainResults.mat', sprintf('Workspace_M1_%s_TrainResults.mat', configs(k).tag));
        end
        fprintf('✓ %s 训练完成 → %s\n', configs(k).tag, snap);
    end
    delete('M1_CONFIG.mat');   % 避免误污染后续基线运行
    fprintf('\n全部 4 组训练完成。下一步：run_M1_ablation(2)。\n');

case 2  % ---- 评估 + zero-shot ----
    % 保护基线 zero-shot 产物（Table 7/8 数据源）：首次运行时先备份
    if ~exist('GenZeroShot_baseline_backup', 'dir') && exist('GenZeroShot_Summary.mat', 'file')
        mkdir('GenZeroShot_baseline_backup');
        for cf = dir('GenZeroShot_*.mat').'
            movefile(cf.name, fullfile('GenZeroShot_baseline_backup', cf.name));
        end
        fprintf('已把基线 GenZeroShot_* 备份至 GenZeroShot_baseline_backup/\n');
    end
    for k = 1:numel(configs)
        if ~configs(k).train, continue; end
        tag  = configs(k).tag;
        snap = sprintf('Snapshot_M1_%s_Epoch%04d.mat', tag, EPOCHS);
        assert(exist(snap,'file')==2, 'M1: 缺 %s（先跑 phase 1）', snap);
        CFG = make_cfg(configs(k), CONFIRMED, EPOCHS, snap);
        save('M1_CONFIG.mat', 'CFG');
        save('_M1_driver_state.mat', 'configs', 'k', 'tag', 'snap', 'CFG', 'EVAL_SCRIPT', 'ZEROSHOOT_SCRIPT');
        % -- 训练几何评估（evalc 捕获打印，解析整体 mean） --
        txt = evalc(sprintf('run(''%s'')', EVAL_SCRIPT));
        load('_M1_driver_state.mat');
        tok = regexp(txt, '整体:\s*mean=([\d.]+),\s*median=([\d.]+),\s*max=([\d.]+)', 'tokens', 'once');
        assert(~isempty(tok), 'M1: 无法从 evaluate 输出解析整体误差，请把输出贴给我。');
        tr = struct('mean', str2double(tok{1}), 'median', str2double(tok{2}), 'max', str2double(tok{3}));
        save('_M1_driver_state.mat', 'configs', 'k', 'tag', 'snap', 'CFG', 'tr', 'EVAL_SCRIPT', 'ZEROSHOOT_SCRIPT');
        % -- 6 几何 zero-shot（若脚本含 clear 会清本工作区，tr 已入状态文件） --
        run(ZEROSHOOT_SCRIPT);
        load('_M1_driver_state.mat');
        movefile('GenZeroShot_Summary.mat', sprintf('GenZeroShot_Summary_M1_%s.mat', tag));
        for cf = dir('GenZeroShot_case*.mat').'   % 逐案文件同步改名，防覆盖
            movefile(cf.name, sprintf('GenZeroShot_M1_%s_%s', tag, cf.name(13:end)));
        end
        S = load(sprintf('GenZeroShot_Summary_M1_%s.mat', tag));
        eo = S.results.err_overall(:).';
        zs = struct('mean6', mean(eo), 'worst6', max(eo), 'per_case', eo);
        save(sprintf('M1_eval_%s.mat', tag), 'tr', 'zs');
        fprintf('✓ %s: train mean=%.2f | zero-shot mean=%.2f worst=%.2f\n', ...
            tag, tr.mean, zs.mean6, zs.worst6);
    end
    delete('M1_CONFIG.mat');
    fprintf('\n评估完成。下一步：run_M1_ablation(3)。\n');

case 3  % ---- 汇总 Table R1 ----
    rows = {};
    rows(end+1,:) = {'A_full（基线，全锚点）', '4.18', '6.15', '8.52'};   % 已有 18-D 基线
    for k = 2:numel(configs)
        tag = configs(k).tag;
        f = sprintf('M1_eval_%s.mat', tag);
        assert(exist(f,'file')==2, 'M1: 缺 %s（先跑 phase 2）', f);
        d = load(f);
        rows(end+1,:) = {tag, sprintf('%.2f', d.tr.mean), ...
                         sprintf('%.2f', d.zs.mean6), sprintf('%.2f', d.zs.worst6)};
    end
    T = cell2table(rows, 'VariableNames', {'Config','TrainMAE_K','ZeroShot_mean6_K','ZeroShot_worst6_K'});
    disp(T);
    writetable(T, 'TableR1_M1_ablation.csv');
    % Markdown（答复信/手稿直接粘贴）
    fid = fopen('TableR1_M1_ablation.md','w');
    fprintf(fid, '| Config | Pipe anchors (L19) | External anchors (L20) | Upper weak anchors + interface source | Train MAE (K) | Unseen-geometry mean (K) | Unseen-geometry worst (K) |\n');
    fprintf(fid, '|---|---|---|---|---|---|---|\n');
    marks = @(b) char('✓'*b + '—'*(~b));
    for k = 1:numel(configs)
        fprintf(fid, '| %s | %s | %s | %s | %s | %s | %s |\n', configs(k).tag, ...
            marks(configs(k).w_pipe), marks(configs(k).w_ext), ...
            [marks(configs(k).w_weakU) ' (' configs(k).intf_source ')'], ...
            rows{k,2}, rows{k,3}, rows{k,4});
    end
    fclose(fid);
    save('TableR1_M1_ablation.mat', 'T', 'rows');
    fprintf('已写出 TableR1_M1_ablation.csv / .md / .mat\n');
    fprintf('把命令窗口这张表贴给我，我回填答复信 M1（Table R1）与 R2-1 的 which shows 数字。\n');

otherwise
    error('phase 取 0/1/2/3。');
end
end

function CFG = make_cfg(c, ok, epochs, snap)
CFG = struct('tag', c.tag, 'w_pipe', c.w_pipe, 'w_ext', c.w_ext, 'w_weakU', c.w_weakU, ...
    'intf_source', c.intf_source, ...
    'CONFIRMED', ok, 'epoch', epochs, 'snapfile', snap, 'dry_run', false);
end
