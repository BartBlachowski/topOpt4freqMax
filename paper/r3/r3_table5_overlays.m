function T = r3_table5_overlays()
%R3_TABLE5_OVERLAYS  Mode-switching figure for Table 5 (clamped beam, Sec. 4.2).
%   For alpha = 1 and alpha = 0 (the two rows of Table 5 where the phi_2^(0)-shaped
%   mode is not the second structural mode) two panels are drawn:
%     left:  the second structural mode of the final design,
%     right: the structural mode with the largest MAC_M with phi_2^(0) (Table 5).
%   blue: phi_2^(0) of the design domain on all elements, deformed;
%   red:  the structural mode on the elements with x > 0.5, deformed.
%   No undeformed outline (unlike r3_mode_overlays).  Shapes normalized to unit mass
%   norm (M of the final design), same sign, one common scale (as r3_mode_overlays).
%   Prints MAC_M of every panel mode with phi_1^(0) and phi_2^(0) for checking the text.
%   Output: results/r3/table5_overlays/clamped_modeswitch_a{1,0}_m{k}.png + .csv;
%   PNGs also copied to the revision figures folder if it exists.
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
out = results_dir(fullfile('r3', 'table5_overlays'));
figDir = fullfile(getenv('HOME'), 'Reviews', 'MDPI_Frequency_maximization_of_planar_structures', 'revision', 'figures');
p = problem_clamped_beam();  mdl = fe_mesh(p);
nn = (mdl.nelx+1)*(mdl.nely+1);  id = (1:nn)';
X = floor((id-1)/(mdl.nely+1))*mdl.hx;  Y = mod(id-1, mdl.nely+1)*mdl.hy;
E = mdl.edofMat(:, 2:2:8)/2;
rows = {};
for a = [1 0]
    P = proposed_freq(p, struct('alpha', a));
    [~, ~, info] = structural_modes(p, P.x, 1, struct('mdl', mdl, 'kStart', 100));
    sel = find(info.keep);  f = info.free;  Mf = info.Mf;  V = info.Vraw;
    v1 = P.phi0(f, 1);  v2 = P.phi0(f, 2);
    m1 = zeros(numel(sel), 1);  m2 = m1;
    for k = 1:numel(sel)
        m1(k) = mac_mass(v1, V(:, sel(k)), Mf);  m2(k) = mac_mass(v2, V(:, sel(k)), Mf);
    end
    [~, kBest] = max(m2);
    for k = unique([2 kBest], 'stable')
        om = sqrt(info.lambdaRaw(sel(k)));
        fn = sprintf('clamped_modeswitch_a%d_m%d.png', a, k);
        draw(p, mdl, X, Y, E, P.x, v2, V(:, sel(k)), Mf, f, k, om, m2(k), P.omega0(2), fullfile(out, fn));
        if isfolder(figDir), copyfile(fullfile(out, fn), fullfile(figDir, fn)); end
        fprintf('alpha %.2f  mode %d  omega %.2f  MAC_M(phi1^0) %.3f  MAC_M(phi2^0) %.3f  -> %s\n', ...
            a, k, om, m1(k), m2(k), fn);
        rows(end+1, :) = {a, k, om, m1(k), m2(k), P.omega0(2), fn}; %#ok<AGROW>
    end
    fprintf('alpha %.2f  omega_1..6: %s\n', a, mat2str(sqrt(info.lambdaRaw(sel(1:6)))', 5));
    fprintf('alpha %.2f  MAC_M(phi2^0) modes 1..6: %s\n', a, mat2str(m2(1:6)', 3));
end
T = cell2table(rows, 'VariableNames', {'alpha', 'mode', 'omega', 'MAC_phi1', 'MAC_phi2', 'omega2_0', 'file'});
writetable(T, fullfile(out, 'table5_overlays.csv'));
end

function draw(p, mdl, X, Y, E, x, v, psi, Mf, f, kMode, om, mac, om20, file)
v = v/sqrt(v'*Mf*v);  psi = psi/sqrt(psi'*Mf*psi);
if v'*Mf*psi < 0, psi = -psi; end
U1 = zeros(mdl.ndof, 1);  U1(f) = v;  U2 = zeros(mdl.ndof, 1);  U2(f) = psi;
solid = x > 0.5;  sn = unique(E(solid, :));
sc = 0.25*min(p.L, p.H) / max(hypot(U1(2*sn-1), U1(2*sn)));
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1800 400]);
ax = axes(fig);  hold(ax, 'on');
h1 = patch(ax, 'Faces', E, 'Vertices', [X + sc*U1(1:2:end), Y + sc*U1(2:2:end)], ...
    'FaceColor', [0 0.35 0.9], 'FaceAlpha', 0.45, 'EdgeColor', 'none');
h2 = patch(ax, 'Faces', E(solid, :), 'Vertices', [X + sc*U2(1:2:end), Y + sc*U2(2:2:end)], ...
    'FaceColor', [0.9 0.1 0.1], 'FaceAlpha', 0.45, 'EdgeColor', 'none');
axis(ax, 'equal', 'off');
set(ax, 'LooseInset', [0 0 0 0]);
ylim(ax, [-0.38 1.38]*p.H);   % common range for all panels (largest deformed extent -0.347..1.347 H)
xlim(ax, [min(X) max(X)] + 0.005*p.L*[-1 1]);
title(ax, sprintf('mode %d,  \\omega_%d = %.1f rad/s,  MAC_M = %.3f', kMode, kMode, om, mac), 'FontWeight', 'normal', 'FontSize', 40);
set(fig, 'Position', [0 0 1800 round(1800*1.76*p.H/(1.01*p.L)) + 90]);   % axes aspect + title row: identical size for all panels
exportgraphics(fig, file, 'Resolution', 150, 'Padding', 'figure');
close(fig);
end
