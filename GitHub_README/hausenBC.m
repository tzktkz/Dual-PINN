function [hLoc, Tb, hMean, NuM] = hausenBC(y, P)
%hausenBC  Local film coefficient and coolant bulk temperature along the
%          pipes for laminar thermally-developing flow (Hausen correlation).
%          Replaces the uniform h_pipe = 128.75 W/m^2/K (Nu = 3.66) boundary
%          condition of paper ATE-D-26-18587 (Option D: full Hausen switch).
%
%   [hLoc, Tb] = hausenBC(y, P)
%   [hLoc, Tb, hMean, NuM] = hausenBC(y, P)
%
%   y : distance from the water inlet [m] (scalar or vector, y > 0).
%       If your plate coordinate is yc in [-L/2, +L/2] with the inlet face
%       at yc = -L/2, call  hausenBC(yc + P.L/2, P).
%   P : parameter struct; any omitted field falls back to the paper value:
%         .mDot   mass flow rate per pipe        [kg/s]    (0.02)
%         .D      pipe inner diameter            [m]       (0.017)
%         .kW     water conductivity @20 degC    [W/m/K]   (0.598)
%         .mu     water dynamic viscosity @20 C  [Pa s]    (1.002e-3)
%         .cp     water specific heat            [J/kg/K]  (4182)
%         .TIn    inlet water temperature        [K]       (278.15)
%         .L      pipe length                    [m]       (0.40)
%         .nPipe  number of pipes                [-]       (5)
%         .QWater total heat absorbed by ALL pipes [W]     (415.9,
%                 from the Abaqus Job-Hausen energy balance, 83.2% of 500 W;
%                 used only for the Tb profile)
%         .TbY/.TbVal  (optional) measured/FEM bulk-temperature table;
%                 if supplied, Tb = interp1(TbY, TbVal, y, 'linear','extrap')
%                 instead of the built-in linear profile.
%         .yMin   regularisation distance from inlet [m]   (1e-3)
%
%   hLoc : local film coefficient  h_loc(y) = d[y*h_m(y)]/dy  [W/m^2/K]
%   Tb   : coolant bulk temperature T_b(y)                    [K]
%   hMean: length-mean coefficient h_m(y) = Nu_m*kW/D         [W/m^2/K]
%   NuM  : Hausen mean Nusselt number
%          Nu_m(y) = 3.66 + 0.0668*Gz ./ (1 + 0.04*Gz.^(2/3)),
%          Gz(y) = Re*Pr*D./y   (Graetz number)
%
%   Physics note: thermal entrance length 0.05*Re*Pr*D = 8.9 m >> L = 0.4 m,
%   so the whole pipe is in the thermal entrance region and Nu = 3.66
%   (fully developed) never applies. The Robin BC for the PINN / FEM is
%       -k dT/dn = h_loc(y) * (T_wall - T_b(y)).
%
%   Call with no arguments (>> hausenBC) to print bin-averaged values for
%   comparison with the 10-bin H_BIN/TB_BIN table in the Abaqus generator
%   script (telescoping identity: bin average of h_loc over [a,b] is
%   (b*h_m(b) - a*h_m(a)) / (b - a); the 10-bin mean equals h_m(L)).

% ---------------------------------------------------------------- self-test
if nargin == 0
    P = struct();
    L = 0.40; nB = 10;
    edges = (0:nB).' * (L/nB);
    [~,~,hMe] = hausenBC(edges(2:end), P);
    hEdge = [0; hMe];                       % h_m(0) = 0 by telescoping def.
    yh    = edges .* hEdge;                 % y*h_m(y)
    hBin  = diff(yh) ./ (L/nB);             % bin-averaged local h
    yc    = (edges(1:end-1) + edges(2:end)) / 2;
    hL    = hausenBC(yc, P);
    fprintf(' bin   y_center    h_loc(y)   h_bin_averaged\n');
    for i = 1:nB
        fprintf(' %3d   %7.3f   %9.1f   %12.1f\n', i, yc(i), hL(i), hBin(i));
    end
    fprintf(' mean of bin averages = %.1f W/m^2/K  (= h_m(L), vs uniform 128.75)\n', ...
        mean(hBin));
    [~, Tb] = hausenBC([0.02; 0.38], P);
    fprintf(' Tb(y=0.02 m) = %.3f K, Tb(y=0.38 m) = %.3f K\n', Tb(1), Tb(2));
    fprintf(' Expected agreement with the Abaqus H_BIN table within a few %%;\n');
    fprintf(' first bin ~1011 (Abaqus 1013.53), last bin ~285 (Abaqus 280.92).\n');
    hLoc = []; Tb = []; hMean = []; NuM = [];
    return
end

% ------------------------------------------------------------ parameters
if nargin < 2 || isempty(P), P = struct(); end
d = @(name, val) getfielddef(P, name, val);
mDot  = d('mDot',  0.02);
D     = d('D',     0.017);
kW    = d('kW',    0.598);
mu    = d('mu',    1.002e-3);
cp    = d('cp',    4182.0);
TIn   = d('TIn',   278.15);
L     = d('L',     0.40);
nPipe = d('nPipe', 5);
QW    = d('QWater', 415.9);
yMin  = d('yMin',  1e-3);

% ------------------------------------------------- Hausen local h_loc(y)
Re = 4*mDot/(pi*D*mu);          % 1495 for the paper case
Pr = mu*cp/kW;                  % 7.01
C  = Re*Pr*D;                   % Graetz numerator: Gz = C/y

yq = max(abs(y), yMin);         % regularise the inlet singularity
Gz = C ./ yq;

f   = 0.0668*Gz ./ (1 + 0.04*Gz.^(2/3));            % Nu_m - 3.66
df  = 0.0668*(1 + (0.04/3)*Gz.^(2/3)) ./ ...
      (1 + 0.04*Gz.^(2/3)).^2;                      % df/dGz

NuM   = 3.66 + f;
hMean = (kW/D) .* NuM;
% h_loc(y) = d[y*h_m]/dy = h_m + y*dh_m/dy,  dGz/dy = -Gz/y
hLoc  = (kW/D) .* (3.66 + f - Gz .* df);

% --------------------------------------------- bulk temperature T_b(y)
if isfield(P, 'TbY') && isfield(P, 'TbVal')
    Tb = interp1(P.TbY(:), P.TbVal(:), y, 'linear', 'extrap');
else
    % uniform heat pickup along the pipe -> linear bulk temperature rise;
    % total rise anchored to the Abaqus-verified Q_water
    dTb = QW / (nPipe*mDot*cp);     % ~0.99 K for the paper case
    Tb  = TIn + dTb .* (y ./ L);
end
end

function v = getfielddef(S, name, val)
if isstruct(S) && isfield(S, name), v = S.(name); else, v = val; end
end
