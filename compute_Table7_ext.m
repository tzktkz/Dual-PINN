%% compute_Table7_ext.m
% =========================================================================
% Table 7 扩展列重算脚本（EGY-D-26-27210 大修，审稿意见 M5）
%
% 功能：从已保存的预测结果 .mat 直接重算 Table 7 的两个扩展列，
%       不求解 FEM、不做网络前向，纯加载数据，秒级完成。
%
% 扩展列定义（与 Table 8 既有口径一致）：
%   relL2   = ||T_PINN - T_FEM||_2 / ||T_FEM||_2        （不去均值的相对 L2 偏差，
%                                                        同 Table 8 "Relative deviation"）
%   share70 = max|T_PINN - T_FEM| / 70 K x 100%          （同 Table 8 "Share of 70 K span"）
%   注：70 K 为固定参考温跨；0.8x/1.2x 载荷下实际温跨不同，
%       但为保证行间可比，仍统一除以 70 K（与 Table 8 口径一致）。
%
% 覆盖 9 行：
%   6 个未见几何零样本案例  GenZeroShot_case{1..6}_*.mat
%   3 个 M3 鲁棒性案例      M3_offcurve_n5_D013.mat / M3_Qheat_080.mat / M3_Qheat_120.mat
%   （训练行不在 Table 7 范围内，且 Workspace 未存训练行前向结果，故不含。）
%
% 自检：重算的 MAE 与 max 误差和回信 Table 7 / M3 运行日志比对，
%       |Δ|<=1e-3 记 OK；<=5e-2 记 WARN（若用去 round 补丁重新生成的
%       GenZeroShot 数据，微小偏移属预期，届时更新参考值）；
%       >5e-2 报错中止（说明文件/字段不对）。
%
% 输出：命令行表格 + Table7_ext_recompute.csv + Table7_ext_recompute.mat
%
% 用法：把本脚本放到上述 9 个 .mat 所在目录，运行即可。
% =========================================================================
clear; clc;

SPAN_REF = 70.0;            % K，固定参考温跨（Table 8 口径）
TOL_OK   = 1e-3;            % K，完全一致判据
TOL_WARN = 5e-2;            % K，超出则报错中止

%% ---------- 案例清单（mae_ref / max_ref 来自回信 Table 7 与 M3 日志） ----------
C = struct('file', {}, 'label', {}, 'n', {}, 'D', {}, 'mae_ref', {}, 'max_ref', {});
% --- Part 1：6 个未见几何零样本案例（Table 7 主体行） ---
C(end+1) = struct('file','GenZeroShot_case1_n3_D019.mat','label','n=3, D=19 mm', ...
                  'n',3,'D',0.019,'mae_ref',6.4104,'max_ref',30.1940);
C(end+1) = struct('file','GenZeroShot_case2_n4_D018.mat','label','n=4, D=18 mm', ...
                  'n',4,'D',0.018,'mae_ref',4.9728,'max_ref',25.4551);
C(end+1) = struct('file','GenZeroShot_case3_n6_D016.mat','label','n=6, D=16 mm', ...
                  'n',6,'D',0.016,'mae_ref',4.6607,'max_ref',24.4835);
C(end+1) = struct('file','GenZeroShot_case4_n7_D015.mat','label','n=7, D=15 mm', ...
                  'n',7,'D',0.015,'mae_ref',5.5447,'max_ref',22.9972);
C(end+1) = struct('file','GenZeroShot_case5_n8_D014.mat','label','n=8, D=14 mm', ...
                  'n',8,'D',0.014,'mae_ref',6.7729,'max_ref',24.8739);
C(end+1) = struct('file','GenZeroShot_case6_n9_D013.mat','label','n=9, D=13 mm', ...
                  'n',9,'D',0.013,'mae_ref',8.5153,'max_ref',26.6263);
n_unseen = numel(C);
% --- Part 2：3 个 M3 鲁棒性案例（Table 7 扩展行；n/D 以 .mat 内存储为准） ---
C(end+1) = struct('file','M3_offcurve_n5_D013.mat','label','off-curve n=5, D=13 mm', ...
                  'n',5,'D',0.013,'mae_ref',8.8797,'max_ref',28.4796);
C(end+1) = struct('file','M3_Qheat_080.mat','label','Q=0.8 Q_0 (train geom.)', ...
                  'n',5,'D',0.017,'mae_ref',3.8967,'max_ref',23.7711);
C(end+1) = struct('file','M3_Qheat_120.mat','label','Q=1.2 Q_0 (train geom.)', ...
                  'n',5,'D',0.017,'mae_ref',5.3118,'max_ref',25.6312);

%% ---------- 逐案例加载、重算、自检 ----------
R = struct('label',{},'n',{},'D',{},'N',{},'MAE',{},'median',{}, ...
           'max',{},'relL2',{},'share70',{},'check',{});
fid = fopen('Table7_ext_recompute.csv','w');
fprintf(fid, 'Case,n,D_mm,N_nodes,MAE_K,Median_K,Max_K,RelL2_pct,Share70_pct,Check\n');

fprintf('==================================================================================\n');
fprintf('Table 7 扩展列重算   relL2 = ||err||_2/||T_FEM||_2,  share70 = max(err)/70 K x 100%%\n');
fprintf('==================================================================================\n');
fprintf('%-26s %3s %5s %7s %8s %8s %8s %8s %9s  %s\n', ...
        'Case','n','D(mm)','nodes','MAE(K)','median','max(K)','relL2%','share70%','check');
fprintf('%s\n', repmat('-',1,102));

for k = 1:numel(C)
    if ~isfile(C(k).file)
        fclose(fid);
        error('缺少文件：%s\n请把本脚本放到全部 9 个 .mat 所在目录后重跑。', C(k).file);
    end
    S = load(C(k).file);
    % 字段检查
    for f = {'T_fem','T_pinn'}
        if ~isfield(S, f{1})
            fclose(fid);
            error('文件 %s 缺少字段 %s。', C(k).file, f{1});
        end
    end
    T_fem  = S.T_fem(:);
    T_pinn = S.T_pinn(:);
    err    = abs(T_pinn - T_fem);                 % 重算，作为权威值
    if isfield(S, 'err')                          % 与存档 err 交叉核对（容差宽松，仅提示）
        d = max(abs(S.err(:) - err));
        if d > 1e-6
            warning('%s：存档 err 与 |T_pinn-T_fem| 最大差 %.2e K，采用重算值。', C(k).file, d);
        end
    end
    % n / D：M3 文件内自带则以其为准
    n_use = C(k).n;  D_use = C(k).D;
    if isfield(S,'n'), n_use = S.n; end
    if isfield(S,'D'), D_use = S.D; end

    mae = mean(err);  med = median(err);  mx = max(err);
    rel = norm(err) / norm(T_fem) * 100;          % 相对 L2（%）
    sh  = mx / SPAN_REF * 100;                    % 70 K 温跨占比（%）

    % --- 自检（三档） ---
    dev = max(abs(mae - C(k).mae_ref), abs(mx - C(k).max_ref));
    if dev <= TOL_OK
        chk = 'OK';
    elseif dev <= TOL_WARN
        chk = 'WARN';
    else
        fclose(fid);
        error(['自检失败：%s\n  重算 MAE=%.4f / max=%.4f，参考值 %.4f / %.4f，偏差 %.4f K。\n' ...
               '  请确认 .mat 为最终归档版本（注意 GenZeroShot 去 round 补丁重生成后需更新参考值）。'], ...
              C(k).file, mae, mx, C(k).mae_ref, C(k).max_ref, dev);
    end

    R(k) = struct('label',C(k).label,'n',n_use,'D',D_use,'N',numel(err), ...
                  'MAE',mae,'median',med,'max',mx,'relL2',rel,'share70',sh,'check',chk);
    fprintf('%-26s %3d %5.0f %7d %8.4f %8.4f %8.4f %8.3f %8.2f%%  %s\n', ...
            C(k).label, n_use, D_use*1e3, numel(err), mae, med, mx, rel, sh, chk);
    fprintf(fid, '%s,%d,%.0f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%s\n', ...
            strrep(C(k).label, ',', ';'), n_use, D_use*1e3, numel(err), mae, med, mx, rel, sh, chk);
end

%% ---------- 6 案例统计（应与回信 Table 7 的 mean/worst 吻合） ----------
maes = [R(1:n_unseen).MAE];
fprintf('%s\n', repmat('-',1,102));
fprintf('6 个未见几何案例：mean MAE = %.4f K（回信 6.15），worst = %.4f K（回信 8.52）\n', ...
        mean(maes), max(maes));
fprintf('relL2 范围 %.3f%%–%.3f%%；share70 范围 %.2f%%–%.2f%%\n', ...
        min([R(1:n_unseen).relL2]), max([R(1:n_unseen).relL2]), ...
        min([R(1:n_unseen).share70]), max([R(1:n_unseen).share70]));

fclose(fid);
save('Table7_ext_recompute.mat', 'R', 'SPAN_REF');
fprintf('\n已写出 Table7_ext_recompute.csv 与 Table7_ext_recompute.mat\n');
fprintf('提示：WARN 行多为去 round 补丁重生成数据所致，确认后把新值回填到本脚本参考值。\n');
