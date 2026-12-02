function r3_gray_continue()
%R3_GRAY_CONTINUE  Step 3 of the gray-zone diagnosis: continue the Du-Olhoff run at
%   800x100 from the stored Table 2 design (same settings, R = 0.06 m) with a tighter
%   stop: stagnation_x with eps_x = eps_M = 1e-3, W = 10, or 300 extra outer iterations.
%   The adaptive move box and its history restart (not stored with the campaign).
%   Logs omega1/omega2 (common evaluator) and the gray fraction every 10 outer iterations.
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
maxNumCompThreads(1);
out = fullfile(results_dir('r3'), 'gray');
S = load(fullfile(out, 'gray_diag.mat'), 'DO800');  x0 = S.DO800;
prob = problem_ss_beam(800, 100);
o0 = structural_modes(prob, x0, 2);
fprintf('start: stored design omega1 %.3f omega2 %.3f gray %.4f\n', o0, mean(x0 > 0.1 & x0 < 0.9));
t = tic;
r = r3_gray_du_olhoff(prob, struct('x0', x0, 'filterRadius', 0.06, 'stopTol', 1e-3, 'stopWindow', 10, ...
    'maxOuter', 300, 'logEvery', 10));
tt = toc(t);
oc = structural_modes(prob, r.x, 2);
fprintf('END status %s, %d outer + %d inner, %.0f s; omega1 %.3f omega2 %.3f (common), native %.3f %.3f; gray %.4f Mnd %.4f\n', ...
    r.status, r.nOuter, r.nInner, tt, oc, r.omega(1:2), mean(r.x > 0.1 & r.x < 0.9), 4*mean(r.x.*(1-r.x)));
r.wall = tt;  r.omegaCommon = oc;
save(fullfile(out, 'do_800x100_continued.mat'), 'r', 'x0');
writetable(r.log, fullfile(out, 'do_800x100_continued_log.csv'));
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1600 650]);
tl = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
pl = {x0, sprintf('stored Table 2 design (126 outer): \\omega_1 = %.2f rad/s, gray fraction %.3f', o0(1), mean(x0 > 0.1 & x0 < 0.9)); ...
      r.x, sprintf('continued, eps = 1e-3 (+%d outer, %s): \\omega_1 = %.2f rad/s, gray fraction %.3f', r.nOuter, r.status, oc(1), mean(r.x > 0.1 & r.x < 0.9))};
for i = 1:2
    ax = nexttile(tl);
    imagesc(ax, [0 prob.L], [0 prob.H], 1 - reshape(pl{i,1}, prob.nely, prob.nelx));
    set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');
    title(ax, pl{i,2}, 'FontWeight', 'normal');
end
exportgraphics(fig, fullfile(out, 'do_800x100_continued.png'), 'Resolution', 200);  close(fig);
end
