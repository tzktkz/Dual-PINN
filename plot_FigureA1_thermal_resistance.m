%% plot_FigureA1_thermal_resistance.m
% =========================================================================
% Figure A1（手稿 Appendix A）：热阻网络与等效汇温
% （EGY-D-26-27210 大修；与答复信 v5 起所用 Figure_A1_热阻网络图 一致）
%
%   (a) physical model：上板（发热，k_block）/ 下板基板（k_plate，n 根水管），
%       顶面与底面自然对流汇 T_air，管内水汇 T_cool；
%   (b) thermal-resistance network：界面节点 T_U(H)=b_coef 经
%       水路 R_sub+R_pipe（串联，至 T_cool）与气路 R_air（至 T_air）并联，
%       等效为 1/h_eff,upper 接 T_eq。
%
% 所有数值由顶部参数现场计算（非硬编码）：
%   R_sub=(H/2)/k_plate=2.00e-2，R_pipe=A_plan/(h_bar_m*A_pipe)=1.69e-3，
%   R_air=1/h_ext=5.00e-2（均 m^2*K/W，单位平面积 A=W*L 口径），
%   g1=1/(R_sub+R_pipe)=46.10，g2=1/R_air=20.0，
%   h_eff,upper=g1+g2=66.10 W/(m^2*K)，T_eq=(g1*T_cool+g2*T_air)/(g1+g2)=284.2 K。
%
% v2（2026-12-07）版式修复：对照交付版 PDF（Figure_A1_热阻网络图.pdf，
% 18.0 x 8.16 cm）重写画布部分——
%   1) 画布固定 18.0 x 8.2 cm，并强制 WindowStyle='normal'（防止图窗被
%      停靠到 IDE 面板后 Position 失效、导出页尺寸失控）；
%   2) 两个坐标轴改用厘米绝对定位，且不再设 daspect —— 数据区精确填满
%      轴框。旧版 normalized Position + daspect([1 1 1]) 的组合会让
%      MATLAB 在轴框内对数据区做 letterbox 居中，(b) 面板数据高瘦、
%      (a) 面板宽扁，实测 R2025a 下 (b) 被挤到页面右 1/3、(a) 垂直
%      漂移，版面散乱；
%   3) 字号按交付版实测下调（标题 8 pt、正文 6.6–7.2 pt、小字 5.6 pt）；
%   4) z 标注右对齐收于板缘。
% v3（2026-12-07）：取消两板间隙——上板与基板在界面 z=H 处物理贴合，
%   留缝易误读为脱开换热；恢复贴合几何（q'' 箭头止于界面上沿），
%   并将 Qdot 显示格式由 3.125e+05 改为 3.125×10^5（与手稿图一致）。
%   其余数据坐标与数值一律未变，仅版面与字号。
%
% 输出：Figure_A1_热阻网络图.png（300 dpi）+ .pdf（矢量）
% =========================================================================
clear; clc;

%% ---------- 参数（训练几何；hA_pipe 取生产脚本 Hausen 输出） ----------
H = 0.02;            % m，单层板厚
W = 0.2;  L = 0.4;   % m，宽 / 长
n = 5;  D = 0.017;   % 管数 / 管径 m
k_plate = 0.5;       % W/(m*K) 基板
k_block = 80;        % W/(m*K) 上板
h_ext   = 20;        % W/(m^2*K) 自然对流
Qdot    = 3.125e5;   % W/m^3 体积热源
T_cool  = 278.15;    % K 冷却水
T_air   = 298.15;    % K 环境空气
hA_pipe = 47.27;     % W/K，h_bar_m*A_pipe（训练几何 Hausen 沿程均值，生产脚本输出）

A_plan = W*L;
R_sub  = (H/2)/k_plate;        % m^2*K/W（单位平面积口径）
R_pipe = A_plan/hA_pipe;
R_air  = 1/h_ext;
g1 = 1/(R_sub + R_pipe);       % W/(m^2*K)
g2 = 1/R_air;
h_eff_upper = g1 + g2;
T_eq = (g1*T_cool + g2*T_air)/h_eff_upper;
fprintf('R_sub=%.3e  R_pipe=%.3e  R_air=%.3e  g1=%.2f  g2=%.1f  h_eff,upper=%.2f  T_eq=%.2f\n', ...
        R_sub, R_pipe, R_air, g1, g2, h_eff_upper, T_eq);

%% ---------- 画布（固定 18.0 x 8.2 cm，厘米绝对定位，勿用 daspect） ----------
FW = 18.0;  FH = 8.2;          % cm，与交付版 PDF 页面一致
fig = figure('Color','w', 'Units','centimeters', 'Position',[2 2 FW FH], ...
             'WindowStyle','normal', 'PaperPositionMode','auto', ...
             'InvertHardcopy','off');

% 面板 (a)：数据 x[-0.20,3.55] / y[-0.92,3.05]，轴框 7.20 x 7.70 cm
axA = axes(fig, 'Units','centimeters', 'Position',[0.15 0.25 7.20 7.70]);
hold(axA,'on'); axis(axA,'off');
xlim(axA,[-0.20 3.55]); ylim(axA,[-0.92 3.05]);

% 面板 (b)：数据 x[-0.30,2.15] / y[-0.50,2.85]，轴框 10.40 x 7.70 cm
axB = axes(fig, 'Units','centimeters', 'Position',[7.45 0.25 10.40 7.70]);
hold(axB,'on'); axis(axB,'off');
xlim(axB,[-0.30 2.60]); ylim(axB,[-0.50 2.85]);

FS_T = 8.0;   % 面板标题
FS_L = 7.0;   % 一般标注
FS_K = 6.7;   % 参数行 / 公式
FS_R = 6.5;   % 电阻三行标注
FS_S = 5.6;   % 水管小字

%% ================= (a) physical model =================
% 两层板（x 0.30–3.10；下板 z 0–1，上板 z 1–2，界面 z=H 处贴合）
patch(axA, [0.30 3.10 3.10 0.30], [0 0 1 1], [0.87 0.93 0.99], 'EdgeColor','k', 'LineWidth',1.0);
patch(axA, [0.30 3.10 3.10 0.30], [1 1 2 2], [0.99 0.93 0.85], 'EdgeColor','k', 'LineWidth',1.0);
% 5 根水管
for xc = linspace(0.62, 2.78, 5)
    circ(axA, [xc 0.50], 0.115, [0.60 0.80 0.95], 'k');
end
% 板内文字
text(axA, 1.70, 1.68, 'upper plate (heat-generating)', 'HorizontalAlignment','center', ...
     'FontAngle','italic', 'FontSize',FS_L);
text(axA, 1.70, 1.36, sprintf('$k_{\\mathrm{block}}=%g$ W/(m$\\cdot$K),  $\\dot{Q}=%.3f\\times10^{5}$ W/m$^3$', k_block, Qdot/1e5), ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_K);
text(axA, 1.70, 0.80, sprintf('substrate, $k_{\\mathrm{plate}}=%.1f$ W/(m$\\cdot$K)', k_plate), ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_L);
text(axA, 1.70, 0.06, {sprintf('$n$ pipes ($D$): water at $T_{\\mathrm{cool}}=%.2f$ K', T_cool), ...
     '$\bar{h}_m(L)$ from Hausen correlation'}, ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_S);
% 右侧 z 标注（右对齐收于板缘，避免越入面板 b）
text(axA, 3.42, 2.0, '$z=2H$', 'Interpreter','latex', 'FontSize',FS_K, ...
     'HorizontalAlignment','right', 'VerticalAlignment','middle');
text(axA, 3.42, 1.0, '$z=H$ (interface)', 'Interpreter','latex', 'FontSize',FS_K, ...
     'HorizontalAlignment','right', 'VerticalAlignment','middle');
text(axA, 3.42, 0.0, '$z=0$', 'Interpreter','latex', 'FontSize',FS_K, ...
     'HorizontalAlignment','right', 'VerticalAlignment','middle');
% 左侧 H 尺寸双箭头
darrow(axA, [0.14 1.0], [0.14 2.0], 'k');
text(axA, 0.00, 1.5, '$H$', 'Interpreter','latex', 'FontSize',FS_L, 'HorizontalAlignment','right');
darrow(axA, [0.14 0.0], [0.14 1.0], 'k');
text(axA, 0.00, 0.5, '$H$', 'Interpreter','latex', 'FontSize',FS_L, 'HorizontalAlignment','right');
% 顶面/底面对流
barrow(axA, [1.70 2.04], [1.70 2.46], 'k', 0);
text(axA, 1.70, 2.58, sprintf('$h_{\\mathrm{ext}}=%g$ W/(m$^2\\cdot$K) $\\rightarrow T_{\\mathrm{air}}=%.2f$ K', h_ext, T_air), ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_K);
barrow(axA, [1.70 -0.04], [1.70 -0.42], 'k', 0);
text(axA, 1.70, -0.54, '$h_{\mathrm{ext}}\rightarrow T_{\mathrm{air}}$ (natural convection)', ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_K);
% 界面热流 q''
barrow(axA, [0.45 1.18], [0.45 1.03], 'k', 0);
text(axA, 0.39, 1.10, '$q^{\prime\prime}$', 'Interpreter','latex', 'FontSize',FS_L, ...
     'HorizontalAlignment','right', 'VerticalAlignment','middle');
% 页内说明
text(axA, -0.20, -0.82, 'width $W$ (length $L$ into the page)', 'Interpreter','latex', ...
     'FontSize',6.5, 'FontAngle','italic');
text(axA, -0.20, 2.92, '(a) physical model', 'FontSize',FS_T);

%% ================= (b) thermal-resistance network =================
ytop = 2.45;                 % 顶部母线高度
% 顶部母线 + 界面节点
plot(axB, [0.55 1.45], [ytop ytop], 'k-', 'LineWidth',1.2);
circ(axB, [1.00 ytop], 0.030, 'k', 'k');
text(axB, 1.00, ytop+0.14, 'interface node: $T_U(H)=b_{\mathrm{coef}}$', ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',7.2);
% --- 左支路（水路，串联 R_sub + R_pipe → T_cool） ---
plot(axB, [0.55 0.55], [ytop 2.32], 'k-', 'LineWidth',1.2);
zigzag(axB, [0.55 2.32], [0.55 1.90], 4, 0.055, 1.2);                    % R_sub
plot(axB, [0.55 0.55], [1.90 1.78], 'k-', 'LineWidth',1.2);
zigzag(axB, [0.55 1.78], [0.55 1.36], 4, 0.055, 1.2);                    % R_pipe
plot(axB, [0.55 0.55], [1.36 1.18], 'k-', 'LineWidth',1.2);
ground_sym(axB, [0.55 1.18], 0.16, 1.2);
text(axB, 0.55, 0.94, sprintf('$T_{\\mathrm{cool}}=%.2f$ K', T_cool), ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_L);
text(axB, 0.47, 2.11, {'$R_{\mathrm{sub}}=(H/2)/k_{\mathrm{plate}}$', ...
     sprintf('$=%.2f\\times10^{-2}$ m$^2\\cdot$K/W', R_sub*1e2), '(ref.\ area $A=WL$)'}, ...
     'Interpreter','latex', 'HorizontalAlignment','right', 'VerticalAlignment','middle', 'FontSize',FS_R);
text(axB, 0.47, 1.57, {'$R_{\mathrm{pipe}}=1/(\bar{h}_m\pi nD/W)$', ...
     sprintf('$=%.2f\\times10^{-3}$ m$^2\\cdot$K/W', R_pipe*1e3), '(pipe-wall area $n\pi DL$)'}, ...
     'Interpreter','latex', 'HorizontalAlignment','right', 'VerticalAlignment','middle', 'FontSize',FS_R);
% --- 右支路（气路，R_air → T_air） ---
plot(axB, [1.45 1.45], [ytop 2.32], 'k-', 'LineWidth',1.2);
zigzag(axB, [1.45 2.32], [1.45 1.78], 5, 0.055, 1.2);                    % R_air
plot(axB, [1.45 1.45], [1.78 1.60], 'k-', 'LineWidth',1.2);
ground_sym(axB, [1.45 1.60], 0.16, 1.2);
text(axB, 1.45, 1.36, sprintf('$T_{\\mathrm{air}}=%.2f$ K', T_air), ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_L);
text(axB, 1.53, 2.05, {'$R_{\mathrm{air}}=1/h_{\mathrm{ext}}$', ...
     sprintf('$=%.2f\\times10^{-2}$ m$^2\\cdot$K/W', R_air*1e2), '(ref.\ area $A=WL$)'}, ...
     'Interpreter','latex', 'HorizontalAlignment','left', 'VerticalAlignment','middle', 'FontSize',FS_R);
% --- 中部说明 ---
text(axB, 1.00, 0.82, 'water path: series;  two paths: parallel', ...
     'HorizontalAlignment','center', 'FontAngle','italic', 'FontSize',FS_K);
plot(axB, 0.90, 0.66, 'v', 'MarkerSize',4, 'MarkerFaceColor','k', 'MarkerEdgeColor','k');
text(axB, 0.97, 0.66, 'equivalent', 'FontAngle','italic', 'FontSize',FS_K, 'VerticalAlignment','middle');
% --- 等效电路（位置按交付版实测标定，T_eq 文本收于页内） ---
yeq = 0.30;
circ(axB, [0.33 yeq], 0.030, 'k', 'k');
text(axB, 0.33, yeq-0.14, '$T_U(H)$', 'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_L);
plot(axB, [0.33 0.42], [yeq yeq], 'k-', 'LineWidth',1.2);
zigzag(axB, [0.42 yeq], [0.72 yeq], 4, 0.055, 1.2);                      % 1/h_eff,upper
text(axB, 0.57, yeq+0.10, '$1/h_{\mathrm{eff,upper}}$', 'Interpreter','latex', ...
     'HorizontalAlignment','center', 'FontSize',FS_L);
plot(axB, [0.72 0.75], [yeq yeq], 'k-', 'LineWidth',1.2);
plot(axB, [0.77 0.77], [yeq-0.11 yeq+0.11], 'k-', 'LineWidth',1.2);      % 电池长极
plot(axB, [0.81 0.81], [yeq-0.055 yeq+0.055], 'k-', 'LineWidth',3.5);    % 电池短极
text(axB, 0.89, yeq, sprintf('$T_{\\mathrm{eq}}=%.1f$ K,  $h_{\\mathrm{eff,upper}}=g_1+g_2=%.2f$ W/(m$^2\\cdot$K)', T_eq, h_eff_upper), ...
     'Interpreter','latex', 'VerticalAlignment','middle', 'FontSize',FS_L);
% --- 底部公式 ---
text(axB, 1.00, 0.00, sprintf('$g_1=1/(R_{\\mathrm{sub}}+R_{\\mathrm{pipe}})=%.2f$ W/(m$^2\\cdot$K),   $g_2=1/R_{\\mathrm{air}}=%.1f$ W/(m$^2\\cdot$K)', g1, g2), ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_K);
text(axB, 1.00, -0.16, '$T_{\mathrm{eq}}=(g_1T_{\mathrm{cool}}+g_2T_{\mathrm{air}})/(g_1+g_2)$;  all resistances per unit plan area $A=W\times L$', ...
     'Interpreter','latex', 'HorizontalAlignment','center', 'FontSize',FS_K);
text(axB, -0.30, 2.78, '(b) thermal-resistance network defining $h_{\mathrm{eff,upper}}$ (training geometry)', ...
     'Interpreter','latex', 'FontSize',FS_T);

%% ---------- 导出（导出前复位图窗尺寸，保证页尺寸与窗口状态无关） ----------
try, fig.WindowState = 'normal'; catch, end          % 防止最大化/停靠状态下导出
set(fig, 'Units','centimeters', 'Position',[2 2 FW FH]);
drawnow;
out = 'Figure_A1_热阻网络图';
if exist('exportgraphics','file')
    exportgraphics(fig, [out '.png'], 'Resolution', 300);
    exportgraphics(fig, [out '.pdf'], 'ContentType', 'vector');
else
    set(fig, 'PaperSize', [FW FH], 'PaperPosition', [0 0 FW FH], 'PaperUnits','centimeters');
    print(fig, [out '.png'], '-dpng', '-r300');
    print(fig, [out '.pdf'], '-dpdf', '-painters');
end
fprintf('已导出 %s.png / .pdf\n', out);

%% ======================= 局部函数 =======================
function zigzag(ax, p1, p2, nteeth, amp, lw)
% 锯齿电阻：p1->p2（水平或垂直），nteeth 个齿，amp 齿振幅（数据单位）
    d = p2 - p1;  L = norm(d);  u = d/L;  nv = [-u(2), u(1)];
    m = 2*nteeth + 2;
    s = linspace(0, 1, m);
    off = zeros(1, m);  off(2:end-1) = amp * (-1).^(0:m-3);
    P = p1 + s'.*d + off'.*nv;              % m×2：行向量隐式扩展
    plot(ax, P(:,1), P(:,2), 'k-', 'LineWidth', lw, 'HandleVisibility','off');
end

function ground_sym(ax, p, w, lw)
% 接地符号：p 为导线末端，三横线依次变短向下
    ws = [1.0 0.6 0.3]*w;  dy = 0.045;
    for i = 1:3
        plot(ax, p(1)+[-ws(i) ws(i)]/2, (p(2)-i*dy)*[1 1], 'k-', ...
             'LineWidth', lw, 'HandleVisibility','off');
    end
end

function circ(ax, c, r, fc, ec)
% 实心圆（数据坐标；两轴 sx≈sy，视觉上为圆）
    th = linspace(0, 2*pi, 60);
    patch(ax, c(1)+r*cos(th), c(2)+r*sin(th), fc, 'EdgeColor', ec, ...
          'LineWidth', 1.0, 'HandleVisibility','off');
end

function barrow(ax, p0, p1, col, bend)
% 弧箭头（bend=0 即直线），数据坐标
    t  = linspace(0, 1, 30);
    pm = [(p0(1)+p1(1))/2 + bend, (p0(2)+p1(2))/2];
    bx = (1-t).^2.*p0(1) + 2*(1-t).*t.*pm(1) + t.^2.*p1(1);
    by = (1-t).^2.*p0(2) + 2*(1-t).*t.*pm(2) + t.^2.*p1(2);
    plot(ax, bx, by, '-', 'Color', col, 'LineWidth', 1.2, 'HandleVisibility','off');
    d = [bx(end)-bx(end-2), by(end)-by(end-2)];  d = d/norm(d);
    L  = norm(p1 - p0);
    hl = min(0.06, 0.25*L);  hw = 0.42*hl;        % 头长/头宽随箭头长度缩放
    nv = [-d(2), d(1)];  base = p1 - hl*d;
    patch(ax, [p1(1) base(1)+hw*nv(1) base(1)-hw*nv(1)], ...
              [p1(2) base(2)+hw*nv(2) base(2)-hw*nv(2)], col, ...
          'EdgeColor','none', 'HandleVisibility','off');
end

function darrow(ax, p0, p1, col)
% 双头箭头（尺寸标注用）
    barrow(ax, p0, p1, col, 0);
    barrow(ax, p1, p0, col, 0);
end
