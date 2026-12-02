function T = r3_mode_overlays()
%R3_MODE_OVERLAYS  MAC overlay pictures for Sections 2.4, 4.2 and 4.3 (revision copy of
%   checks/check_phi2_tracking.m, pictures only).  About 2 min.
%
%   For each design of the alpha sweep (clamped beam 400x50, building 80x240) it draws
%     blue: phi_2^(0), the second reference mode of the design domain (x = 1 everywhere,
%           Step I of proposed_freq), on the full initial design domain (all elements,
%           including the passive frame of the building), deformed by phi_2^(0);
%     red:  the best-matching structural mode of the final design (mass-weighted MAC,
%           Eq. (9)) on the elements with x > 0.5 (also the second-best mode when its
%           MAC exceeds 0.3, in a separate *_second_best.png);
%     grey: the undeformed final design (x > 0.5).
%   Both shapes are normalized to unit mass norm (M of the final design) with the same sign
%   and drawn with one common scale factor.
%   Output: results/r3/mode_overlays/*.png and, if it exists, the folder
%   ~/Reviews/MDPI_Frequency_maximization_of_planar_structures/mode_overlays.
%   T: one row per picture (problem, alpha, rank, mode, MAC, omega, other mode, other MAC).
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
out = results_dir(fullfile('r3', 'mode_overlays'));
revDir = fullfile(getenv('HOME'), 'Reviews', 'MDPI_Frequency_maximization_of_planar_structures', 'mode_overlays');
alphas = [1 0.75 0.5 0.25 0];
rows = {};
for prob = {problem_clamped_beam(), problem_building()}
    p = prob{1};  mdl = fe_mesh(p);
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
        [ms, ord] = sort(mac, 'descend');
        for r = 1:2
            if r == 2 && ms(2) < 0.3, break; end
            om = sqrt(info.lambdaRaw(sel(ord(r))));
            fn = drawOverlay(p, mdl, X, Y, E, P.x, v, V(:, sel(ord(r))), Mf, f, om, ord(r), ms(r), ...
                r, a, ord(3-r), ms(3-r), P.omega0(2), out);
            if isfolder(revDir), copyfile(fullfile(out, fn), fullfile(revDir, fn)); end
            fprintf('%-34s mode %2d MAC %.3f (other: mode %2d MAC %.3f), omega %.1f, omega2^(0) %.2f\n', ...
                fn, ord(r), ms(r), ord(3-r), ms(3-r), om, P.omega0(2));
            rows(end+1, :) = {string(p.name), a, r, ord(r), ms(r), om, ord(3-r), ms(3-r), P.omega0(2)}; %#ok<AGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'problem', 'alpha', 'rank', 'mode', 'MAC', 'omega', ...
    'otherMode', 'otherMAC', 'omega2_0'});
writetable(T, fullfile(out, 'mode_overlays.csv'));
end

function fn = drawOverlay(p, mdl, X, Y, E, x, v, psi, Mf, f, om, kMode, macK, rank, a, kOther, macOther, om20, out)
v = v/sqrt(v'*Mf*v);  psi = psi/sqrt(psi'*Mf*psi);
if v'*Mf*psi < 0, psi = -psi; end
U1 = zeros(mdl.ndof, 1);  U1(f) = v;  U2 = zeros(mdl.ndof, 1);  U2(f) = psi;
solid = x > 0.5;  sn = unique(E(solid, :));
sc = 0.25*min(p.L, p.H) / max(hypot(U1(2*sn-1), U1(2*sn)));   % same scale as before (solid nodes)
fprintf('   amplitude ratio design domain / solid nodes: %.2f\n', ...
    max(hypot(U1(1:2:end), U1(2:2:end))) / max(hypot(U1(2*sn-1), U1(2*sn))));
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
title(ax, sprintf('%s, \\alpha = %.2f:  MAC_M = %.3f', strrep(p.name, '_', ' '), a, macK), ...
    'FontWeight', 'normal');
suffix = {'', '_second_best'};
fn = sprintf('%s_alpha_%.2f_phi2_overlay%s.png', p.name, a, suffix{rank});
exportgraphics(fig, fullfile(out, fn), 'Resolution', 150);
close(fig);
end
