function T = r3_w6_pilot(mus, nelx, nely, suffix)
%R3_W6_PILOT  Reviewer 3, R3.11 (W6): SS beam with a concentrated mass at mid-span,
%   all three methods, filter radius R = 0.06 m for every method, stagnation_x
%   (W = 10, eps = 1e-2), single thread.  Frequencies: common evaluator.
%   Output: results/r3/w6/w6_pilot.csv, w6_pilot_designs.mat, w6_pilot_designs.png.
if nargin < 1 || isempty(mus), mus = [0.2 1.0]; end
if nargin < 2, nelx = 160; nely = 20; end
if nargin < 4, suffix = ''; end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'setup_paths.m'));  addpath(fileparts(mfilename('fullpath')));
maxNumCompThreads(1);
out = results_dir(fullfile('r3', 'w6'));
tag = sprintf('%dx%d', nelx, nely);  ftag = [tag suffix];
diary(fullfile(out, ['w6_pilot_' ftag '.log']));  diary on;  c = onCleanup(@() diary('off'));
R = 0.06;
rows = {};  designs = struct('mu', {}, 'method', {}, 'x', {}, 'omega', {});
for mu = mus
    [prob, im] = r3_w6_problem(nelx, nely, mu);
    fprintf('\nmu = %.2f  m_c = %.3f kg  patch %d elements, %d nodes\n', mu, im.mc, numel(im.patch), numel(im.nodes));
    D = du_olhoff(prob, struct('filterRadius', R));
    Y = yuksel_freq(prob, struct('filterRadius', R));
    P = proposed_freq(prob, struct('filterRadius', R));
    runs = {'Du-Olhoff', D.x, sprintf('%d+%d', D.nOuter, D.nInner), D.time.total; ...
            'Yuksel-Yilmaz', Y.x, sprintf('%d+%d', Y.iterations), Y.time.total; ...
            'Proposed', P.x, sprintf('%d', P.iterations), P.time.total};
    oD = NaN;
    for k = 1:3
        x = runs{k,2};
        t0 = tic;  [om, Phi, inf] = structural_modes(prob, x, 2);  tEval = toc(t0);
        s1 = r3_w6_modeinfo(prob, x, Phi(:,1));  s2 = r3_w6_modeinfo(prob, x, Phi(:,2));
        if k == 1, oD = om(1); end
        mac = NaN;
        if k == 3, f = inf.free;  mac = mac_mass(P.phi0(f,1), Phi(f,1), inf.Mf); end
        gap = 100*(om(1)/oD - 1);
        fprintf('  %-14s it %-10s %7.2f s  omega1 %8.3f  omega2 %8.3f  phi1 %-15s (ky %.2f kns %.2f sym %+.2f)  phi2 %-15s  rejBelow %d  MAC %.4f  vol %.4f  gap %+.2f%%\n', ...
            runs{k,1}, runs{k,3}, runs{k,4}, om, s1.type, s1.ky, s1.kns, s1.sym, s2.type, inf.nRejectedBelow, mac, mean(x), gap);
        rows(end+1, :) = {tag, mu, im.mc, runs{k,1}, runs{k,3}, runs{k,4}, tEval, om(1), om(2), ...
            s1.type, s1.ky, s1.kns, s1.sym, s2.type, inf.nRejectedBelow, mac, mean(x), gap}; %#ok<AGROW>
        designs(end+1) = struct('mu', mu, 'method', runs{k,1}, 'x', x, 'omega', om); %#ok<AGROW>
    end
    save(fullfile(out, ['w6_pilot_designs_' ftag '.mat']), 'designs');
end
T = cell2table(rows, 'VariableNames', {'mesh', 'mu', 'mc_kg', 'method', 'iterations', 'solver_time_s', 'eval_time_s', ...
    'omega1', 'omega2', 'phi1_type', 'phi1_ky', 'phi1_kns', 'phi1_sym', 'phi2_type', 'rejected_below', ...
    'MAC_phi1_phi10', 'volume', 'gap_to_DO_pct'});
writetable(T, fullfile(out, ['w6_pilot_' ftag '.csv']));
disp(T);
% 2 x 3 figure: rows mu, columns DO / YY / proposed
prob = problem_ss_beam(nelx, nely, 0.5);
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1500 140*numel(mus)+60]);
tl = tiledlayout(fig, numel(mus), 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:numel(designs)
    ax = nexttile(tl);
    imagesc(ax, [0 prob.L], [0 prob.H], 1 - reshape(designs(k).x, nely, nelx));
    set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');  hold(ax, 'on');
    plot(ax, prob.L/2, prob.H/2, 'r.', 'MarkerSize', 10);
    title(ax, sprintf('%s, \\mu = %.1f: \\omega_1 = %.2f, \\omega_2 = %.2f', designs(k).method, designs(k).mu, designs(k).omega), ...
        'FontWeight', 'normal', 'FontSize', 9);
end
exportgraphics(fig, fullfile(out, ['w6_pilot_designs_' ftag '.png']), 'Resolution', 200);
if nelx == 160 && isempty(suffix), copyfile(fullfile(out, ['w6_pilot_designs_' ftag '.png']), fullfile(out, 'w6_pilot_designs.png')); end
close(fig);
end
