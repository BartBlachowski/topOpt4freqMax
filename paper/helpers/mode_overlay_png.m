function mode_overlay_png(prob, mdl, x, v, psi, Mf, f, kMode, om, mac, file)
%MODE_OVERLAY_PNG  One panel of Figure 11: a reference shape of the design domain (blue,
%   all elements) and a structural mode of the optimized design (red, elements with
%   x > 0.5), both deformed.
%
%   v, psi: the two shapes on the free dofs f;  Mf: mass matrix of the final design on
%   the free dofs.  Both shapes are normalized to unit mass norm, given the same sign and
%   drawn at one common amplitude scale.  kMode, om, mac: position of the structural
%   mode, its frequency and its mass-weighted MAC with v (title of the panel).
nn = (mdl.nelx+1)*(mdl.nely+1);  id = (1:nn)';
X = floor((id-1)/(mdl.nely+1))*mdl.hx;  Y = mod(id-1, mdl.nely+1)*mdl.hy;
E = mdl.edofMat(:, 2:2:8)/2;                                  % element -> node numbers
v = v/sqrt(v'*Mf*v);  psi = psi/sqrt(psi'*Mf*psi);
if v'*Mf*psi < 0, psi = -psi; end
U1 = zeros(mdl.ndof, 1);  U1(f) = v;  U2 = zeros(mdl.ndof, 1);  U2(f) = psi;
solid = x > 0.5;  sn = unique(E(solid, :));
sc = 0.25*min(prob.L, prob.H) / max(hypot(U1(2*sn-1), U1(2*sn)));
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1800 400]);
ax = axes(fig);  hold(ax, 'on');
patch(ax, 'Faces', E, 'Vertices', [X + sc*U1(1:2:end), Y + sc*U1(2:2:end)], ...
    'FaceColor', [0 0.35 0.9], 'FaceAlpha', 0.45, 'EdgeColor', 'none');
patch(ax, 'Faces', E(solid, :), 'Vertices', [X + sc*U2(1:2:end), Y + sc*U2(2:2:end)], ...
    'FaceColor', [0.9 0.1 0.1], 'FaceAlpha', 0.45, 'EdgeColor', 'none');
axis(ax, 'equal', 'off');
set(ax, 'LooseInset', [0 0 0 0]);
ylim(ax, [-0.38 1.38]*prob.H);                                % common range for all panels
xlim(ax, [min(X) max(X)] + 0.005*prob.L*[-1 1]);
title(ax, sprintf('mode %d,  \\omega_%d = %.1f rad/s,  MAC_M = %.3f', kMode, kMode, om, mac), ...
    'FontWeight', 'normal', 'FontSize', 40);
set(fig, 'Position', [0 0 1800 round(1800*1.76*prob.H/(1.01*prob.L)) + 90]);   % same size for all panels
exportgraphics(fig, file, 'Resolution', 150, 'Padding', 'figure');
close(fig);
end
