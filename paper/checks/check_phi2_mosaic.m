function check_phi2_mosaic()
%CHECK_PHI2_MOSAIC  Pictures of phi_2^(0) against each of the five lowest structural modes
%   of every design of the alpha sweep (clamped beam 400x50, building 80x240).  About 3 min.
%
%   Writes results/phi2_mosaic/<problem>/<problem>_alpha_<a>_mode_<k>.png, k = 1..5 (25
%   pictures per problem), drawn as in check_phi2_tracking: phi_2^(0) (blue), the second
%   reference mode of the design domain, on the full design domain (all elements: at the
%   start there is no topology yet); structural mode k of the final design (red) on the
%   elements with x > 0.5; the undeformed final design (grey).  Both shapes are normalized
%   to unit mass norm (M of the final design), with the same sign and one common scale
%   factor.  The title gives the mass-weighted MAC (Eq. (9)) of mode k with phi_2^(0); the
%   picture of the structural mode with the highest MAC among all structural modes is
%   marked "best match".  Also writes results/phi2_mosaic/phi2_mosaic.csv.
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
alphas = [1 0.75 0.5 0.25 0];
nShow = 5;
rows = {};
for prob = {problem_clamped_beam(), problem_building()}
    p = prob{1};  mdl = fe_mesh(p);
    out = results_dir(fullfile('phi2_mosaic', p.name));
    nn = (mdl.nelx+1)*(mdl.nely+1);  id = (1:nn)';
    X = floor((id-1)/(mdl.nely+1))*mdl.hx;  Y = mod(id-1, mdl.nely+1)*mdl.hy;
    E = mdl.edofMat(:, 2:2:8)/2;                 % element -> node numbers
    for a = alphas
        P = proposed_freq(p, struct('alpha', a));
        [~, ~, info] = structural_modes(p, P.x, 1, struct('mdl', mdl, 'kStart', 100));
        sel = find(info.keep);  f = info.free;  Mf = info.Mf;  V = info.Vraw;
        v = P.phi0(f, 2);
        mac = zeros(numel(sel), 1);
        for k = 1:numel(sel), mac(k) = mac_mass(v, V(:, sel(k)), Mf); end
        [~, kBest] = max(mac);
        for k = 1:min(nShow, numel(sel))
            om = sqrt(info.lambdaRaw(sel(k)));
            drawOverlay(p, mdl, X, Y, E, P.x, v, V(:, sel(k)), Mf, f, om, k, mac(k), ...
                k == kBest, a, P.omega0(2), out);
            fprintf('%-12s alpha=%.2f  structural mode %d: omega %7.1f rad/s, MAC %.3f%s\n', ...
                p.name, a, k, om, mac(k), repmat(' (best match)', 1, k == kBest));
            rows(end+1, :) = {string(p.name), a, k, om, mac(k), k == kBest, kBest, mac(kBest)}; %#ok<AGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'problem', 'alpha', 'mode', 'omega', 'MAC', ...
    'isBest', 'bestMode', 'bestMAC'});
writetable(T, fullfile(results_dir('phi2_mosaic'), 'phi2_mosaic.csv'));
end

function drawOverlay(p, mdl, X, Y, E, x, v, psi, Mf, f, om, kMode, macK, isBest, a, om20, out)
v = v/sqrt(v'*Mf*v);  psi = psi/sqrt(psi'*Mf*psi);
if v'*Mf*psi < 0, psi = -psi; end
U1 = zeros(mdl.ndof, 1);  U1(f) = v;  U2 = zeros(mdl.ndof, 1);  U2(f) = psi;
solid = x > 0.5;  sn = unique(E(solid, :));
sc = 0.25*min(p.L, p.H) / max(hypot(U1(2*sn-1), U1(2*sn)));
fig = figure('Visible', 'off', 'Color', 'w');
if p.H > p.L, set(fig, 'Position', [0 0 700 1400]); else, set(fig, 'Position', [0 0 1800 520]); end
ax = axes(fig);  hold(ax, 'on');
h0 = patch(ax, 'Faces', E(solid, :), 'Vertices', [X Y], 'FaceColor', [0.85 0.85 0.85], 'EdgeColor', 'none');
h1 = patch(ax, 'Faces', E, 'Vertices', [X + sc*U1(1:2:end), Y + sc*U1(2:2:end)], ...
    'FaceColor', [0 0.35 0.9], 'FaceAlpha', 0.45, 'EdgeColor', 'none');
h2 = patch(ax, 'Faces', E(solid, :), 'Vertices', [X + sc*U2(1:2:end), Y + sc*U2(2:2:end)], ...
    'FaceColor', [0.9 0.1 0.1], 'FaceAlpha', 0.45, 'EdgeColor', 'none');
axis(ax, 'equal', 'off');
legend(ax, [h1 h2 h0], {sprintf('\\phi_2^{(0)} (reference shape, design domain, \\omega_2^{(0)} = %.2f rad/s)', om20), ...
    sprintf('structural mode %d of the final design, \\omega = %.1f rad/s', kMode, om), ...
    'undeformed design (x > 0.5)'}, 'Location', 'southoutside', 'Box', 'off');
best = '';
if isBest, best = '   (best match to \phi_2^{(0)})'; end
title(ax, sprintf('%s, \\alpha = %.2f:  structural mode %d,  MAC_M = %.3f%s', ...
    strrep(p.name, '_', ' '), a, kMode, macK, best), 'FontWeight', 'normal');
exportgraphics(fig, fullfile(out, sprintf('%s_alpha_%.2f_mode_%d.png', p.name, a, kMode)), 'Resolution', 150);
close(fig);
end
