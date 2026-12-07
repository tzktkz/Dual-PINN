%% plot_FigureR7_identifiability.m
% =========================================================================
% Figure R7 / 手稿 Figure B1：M2 反问题可辨识性扫描曲线
% （EGY-D-26-27210 大修；与答复信 v20 内嵌图一致）
%
% 内容：Stage A-0 的 41 点网格扫描（q = 0.60:0.02:1.40，冻结网络、仅 L_meas）
%       两条 V 形曲线（q_true = 1.2 蓝圆 / q_true = 0.8 红方），
%       真值竖虚线、扫描最小值星标、噪声地板 sigma/DeltaT_ref = 0.033，
%       以及两点调试标定后的最终辨识值 q_hat 注释。
%
% 数据源（优先）：同目录下 M2_inverse_q120.mat / M2_inverse_q080.mat
%   （run_M2_inverse.m v4 产物，顶层字段 q_scan_grid / q_scan_Lmeas /
%    q_true / q_hat）。
% 若 .mat 不在路径，则使用下方内嵌的参考数组（逐位取自 v4 运行日志），
%   两种来源不一致时给出 warning 但以 .mat 为准。
%
% 输出：Figure_R7_反问题可辨识性扫描.png（300 dpi）+ .pdf（矢量）
% =========================================================================
clear; clc;

%% ---------- 内嵌参考数据（v4 运行日志逐位转录，41 点） ----------
q_ref = 0.60:0.02:1.40;
L120_ref = [7.2499e-01 7.0130e-01 6.7762e-01 6.5395e-01 6.3029e-01 6.0665e-01 ...
            5.8301e-01 5.5940e-01 5.3579e-01 5.1221e-01 4.8865e-01 4.6512e-01 ...
            4.4161e-01 4.1814e-01 3.9471e-01 3.7133e-01 3.4800e-01 3.2475e-01 ...
            3.0158e-01 2.7853e-01 2.5561e-01 2.3286e-01 2.1036e-01 1.8817e-01 ...
            1.6643e-01 1.4535e-01 1.2525e-01 1.0668e-01 9.0595e-02 7.8540e-02 ...
            7.2550e-02 7.4109e-02 8.2793e-02 9.6700e-02 1.1393e-01 1.3321e-01 ...
            1.5376e-01 1.7514e-01 1.9707e-01 2.1940e-01 2.4201e-01];
L080_ref = [2.5393e-01 2.3125e-01 2.0882e-01 1.8674e-01 1.6514e-01 1.4423e-01 ...
            1.2437e-01 1.0615e-01 9.0561e-02 7.9175e-02 7.3958e-02 7.6189e-02 ...
            8.5284e-02 9.9377e-02 1.1667e-01 1.3595e-01 1.5648e-01 1.7783e-01 ...
            1.9974e-01 2.2203e-01 2.4462e-01 2.6741e-01 2.9037e-01 3.1346e-01 ...
            3.3665e-01 3.5991e-01 3.8325e-01 4.0664e-01 4.3007e-01 4.5355e-01 ...
            4.7706e-01 5.0059e-01 5.2415e-01 5.4774e-01 5.7134e-01 5.9495e-01 ...
            6.1859e-01 6.4223e-01 6.6589e-01 6.8956e-01 7.1323e-01];

%% ---------- 优先从 M2_inverse_*.mat 读取并与参考值交叉核对 ----------
q_g = q_ref;  L120 = L120_ref;  L080 = L080_ref;
q_hat_120 = 1.2060;  q_hat_080 = 0.8041;      % Stage A 精修后最终值（v4 日志）
if isfile('M2_inverse_q120.mat') && isfile('M2_inverse_q080.mat')
    S1 = load('M2_inverse_q120.mat', 'q_scan_grid','q_scan_Lmeas','q_true','q_hat');
    S2 = load('M2_inverse_q080.mat', 'q_scan_grid','q_scan_Lmeas','q_true','q_hat');
    assert(abs(S1.q_true-1.2)<1e-9 && abs(S2.q_true-0.8)<1e-9, 'M2 mat 与工况标签不符。');
    % 统一成行向量再比较，避免行/列混排触发隐式扩展
    g1v = S1.q_scan_grid(:).';  L1v = S1.q_scan_Lmeas(:).';  L2v = S2.q_scan_Lmeas(:).';
    if max(abs(g1v - q_ref)) > 1e-12 || ...
       max(abs(L1v - L120_ref)) > 5e-4 || ...
       max(abs(L2v - L080_ref)) > 5e-4
        warning('M2 mat 扫描数据与内嵌参考值有差异，按 .mat 绘制（若为重新运行产物请更新参考数组）。');
    end
    q_g = g1v;  L120 = L1v;  L080 = L2v;
    q_hat_120 = S1.q_hat;  q_hat_080 = S2.q_hat;
    fprintf('已从 M2_inverse_q120/q080.mat 读取扫描数据。\n');
else
    fprintf('未找到 M2_inverse_*.mat，使用内嵌参考数据（v4 日志）。\n');
end
err120 = (q_hat_120/1.2 - 1)*100;             % 辨识相对误差 %
err080 = (q_hat_080/0.8 - 1)*100;

%% ---------- 绘图 ----------
C_B = [0.1216 0.4667 0.7059];                 % 蓝（q_true=1.2）
C_R = [0.8392 0.1529 0.1569];                 % 红（q_true=0.8）
FS_ANN = 8.5;                                 % 注释字号（v20.1：缩小防重叠）
FONT = 'Helvetica';

fig = figure('Color','w','Units','centimeters','Position',[2 2 17.76 10.0]);
ax  = axes(fig); hold(ax,'on');
set(ax, 'FontName',FONT, 'FontSize',9.5, 'LineWidth',0.8, ...
        'Box','off', 'XGrid','on', 'YGrid','on', ...
        'GridAlpha',0.25, 'Layer','top', 'TickDir','out');

plot(ax, q_g, L120, '-o', 'Color',C_B, 'LineWidth',1.8, 'MarkerSize',5, ...
     'MarkerFaceColor',C_B, 'DisplayName','case $q_{\mathrm{true}}=1.2$ (600 W)');
plot(ax, q_g, L080, '-s', 'Color',C_R, 'LineWidth',1.8, 'MarkerSize',5, ...
     'MarkerFaceColor',C_R, 'DisplayName','case $q_{\mathrm{true}}=0.8$ (400 W)');

% 真值竖虚线 + 扫描最小值星标
yl = [0 0.78];
plot(ax, [1.2 1.2], yl, ':', 'Color',C_B, 'LineWidth',1.6, 'HandleVisibility','off');
plot(ax, [0.8 0.8], yl, ':', 'Color',C_R, 'LineWidth',1.6, 'HandleVisibility','off');
plot(ax, 1.2, min(L120), 'p', 'MarkerSize',17, 'MarkerFaceColor',C_B, ...
     'MarkerEdgeColor','k', 'LineWidth',0.9, 'HandleVisibility','off');
plot(ax, 0.8, min(L080), 'p', 'MarkerSize',17, 'MarkerFaceColor',C_R, ...
     'MarkerEdgeColor','k', 'LineWidth',0.9, 'HandleVisibility','off');

% 噪声地板
plot(ax, [0.59 1.41], [0.033 0.033], '--', 'Color',[0.5 0.5 0.5], ...
     'LineWidth',1.4, 'HandleVisibility','off');
text(ax, 1.395, 0.033, 'noise floor $\sigma/\Delta T_{\mathrm{ref}}=0.033$', ...
     'Interpreter','latex', 'HorizontalAlignment','right', ...
     'VerticalAlignment','middle', 'FontSize',FS_ANN, 'Color',[0.35 0.35 0.35], ...
     'BackgroundColor','w', 'Margin',1);

% 注释（q=0.8 放在左侧两线间空白区，避免压蓝线；q=1.2 在右侧空白区）
% 注1：latex 解释器下多行文本用 cell 数组，一行一个元素
% 注2：latex 解释器不接受裸 %（注释符），必须经 sprintf 写成 \%（源串 \\%% -> 输出 \%）
text(ax, 0.615, 0.375, {'scan minimum at $q=0.80$', ...
     sprintf('$\\hat{q}=%.4f$ (%+.2f\\%%)', q_hat_080, err080)}, ...
     'Interpreter','latex', 'FontSize',FS_ANN, 'Color',C_R, ...
     'HorizontalAlignment','left', 'VerticalAlignment','middle');
curved_arrow(ax, [0.72 0.33], [0.795 min(L080)+0.022], C_R, +0.10);
text(ax, 1.215, 0.300, {'scan minimum at $q=1.20$', ...
     sprintf('$\\hat{q}=%.4f$ (%+.2f\\%%)', q_hat_120, err120)}, ...
     'Interpreter','latex', 'FontSize',FS_ANN, 'Color',C_B, ...
     'HorizontalAlignment','left', 'VerticalAlignment','middle');
curved_arrow(ax, [1.27 0.26], [1.205 min(L120)+0.022], C_B, -0.10);

xlim(ax, [0.59 1.41]);  ylim(ax, yl);
xlabel(ax, 'heat-load multiplier $q$  ($Q_{\mathrm{heat}}=q\times 500$ W)', ...
       'Interpreter','latex', 'FontSize',10.5);
ylabel(ax, 'normalized measurement misfit $L_{\mathrm{meas}}$', ...
       'Interpreter','latex', 'FontSize',10.5);
leg = legend(ax, 'Location','north', 'Interpreter','latex', 'FontSize',9);
leg.Box = 'on';

%% ---------- 导出 ----------
out = 'Figure_R7_反问题可辨识性扫描';
if exist('exportgraphics','file')
    exportgraphics(fig, [out '.png'], 'Resolution', 300);
    exportgraphics(fig, [out '.pdf'], 'ContentType', 'vector');
else
    print(fig, [out '.png'], '-dpng', '-r300');
    print(fig, [out '.pdf'], '-dpdf', '-painters');
end
fprintf('已导出 %s.png / .pdf\n', out);

%% ======================= 局部函数 =======================
function curved_arrow(ax, p0, p1, col, bend)
% 数据坐标系下的二次贝塞尔弧箭头：p0 起点（注释文字侧），p1 终点（星标侧），
% bend 为横向弯折量（数据单位，正=向右鼓）。
    t  = linspace(0, 1, 40);
    pm = [(p0(1)+p1(1))/2 + bend, (p0(2)+p1(2))/2];
    bx = (1-t).^2.*p0(1) + 2*(1-t).*t.*pm(1) + t.^2.*p1(1);
    by = (1-t).^2.*p0(2) + 2*(1-t).*t.*pm(2) + t.^2.*p1(2);
    plot(ax, bx, by, '-', 'Color',col, 'LineWidth',1.2, 'HandleVisibility','off');
    % 箭头头部（小三角，沿末段切向）
    d  = [bx(end)-bx(end-2), by(end)-by(end-2)];  d = d/norm(d);
    xr = diff(ax.XLim);  yr = diff(ax.YLim);
    hl = 0.016*xr;  hw = 0.006*yr;                % 头长/头宽（随坐标范围缩放）
    n  = [-d(2), d(1)];
    tip = p1;  base = p1 - hl*d;
    patch(ax, [tip(1) base(1)+hw*n(1) base(1)-hw*n(1)], ...
              [tip(2) base(2)+hw*n(2) base(2)-hw*n(2)], col, ...
          'EdgeColor','none', 'HandleVisibility','off');
end
