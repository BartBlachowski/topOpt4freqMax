function r3_gray_variant(name)
%R3_GRAY_VARIANT  Du-Olhoff at 800x100 from scratch with ONE setting changed against the
%   Table 2 run (stagnation_x W = 10, eps = 1e-2, R = 0.06 m, uniform start 0.5).
%   name: 'R012'   R = 0.012 m (1.2 elements, as 160x20 in Table 2)
%         'R024'   R = 0.024 m (2.4 elements, as 320x40 in Table 2)
%         'move2'  adaptive move box max 0.2 / min 0.01 (Table 2: 0.1 / 0.002)
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
maxNumCompThreads(1);
out = fullfile(results_dir('r3'), 'gray');
o = struct('filterRadius', 0.06, 'stopTol', 1e-2, 'stopWindow', 10, 'maxOuter', 1000, 'logEvery', 10);
switch name
    case 'R012',  o.filterRadius = 0.012;  lbl = 'R = 0.012 m (1.2 el.)';
    case 'R024',  o.filterRadius = 0.024;  lbl = 'R = 0.024 m (2.4 el.)';
    case 'move2', o.moveMax = 0.2;  o.moveMin = 0.01;  lbl = 'move box 0.2 / 0.01';
    otherwise, error('unknown variant %s', name);
end
prob = problem_ss_beam(800, 100);
t = tic;  r = r3_gray_du_olhoff(prob, o);  tt = toc(t);
oc = structural_modes(prob, r.x, 2);
[I, ~] = meshgrid(1:prob.nelx, 1:prob.nely);  xc = (I(:) - 0.5)*prob.L/prob.nelx;  e = xc < 1.5 | xc > prob.L - 1.5;
g = r.x > 0.1 & r.x < 0.9;
k = numel(r.relCh);  W = 10;
fprintf(['END %s: status %s, %d outer + %d inner, %.0f s; omega1 %.3f omega2 %.3f (common), native %.3f %.3f; ' ...
    'gray whole %.4f ends %.4f middle %.4f; Mnd %.4f; stop margins maxRelCh %.2e range(Mnd) %.2e\n'], ...
    name, r.status, r.nOuter, r.nInner, tt, oc, r.omega(1:2), mean(g), mean(g(e)), mean(g(~e)), 4*mean(r.x.*(1-r.x)), ...
    max(r.relCh(k-W+1:k)), max(r.grey(k-W:k)) - min(r.grey(k-W:k)));
r.wall = tt;  r.omegaCommon = oc;  r.label = lbl;  r.opts = o;
r.grayWhole = mean(g);  r.grayEnds = mean(g(e));
save(fullfile(out, ['do_800x100_var_' name '.mat']), 'r');
writetable(r.log, fullfile(out, ['do_800x100_var_' name '_log.csv']));
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1600 330]);
ax = axes(fig);  imagesc(ax, [0 prob.L], [0 prob.H], 1 - reshape(r.x, prob.nely, prob.nelx));
set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');
title(ax, sprintf('DO 800x100, %s: \\omega_1 = %.2f rad/s, gray %.3f (ends %.3f), %d+%d it.', ...
    lbl, oc(1), mean(g), mean(g(e)), r.nOuter, r.nInner), 'FontWeight', 'normal');
exportgraphics(fig, fullfile(out, ['do_800x100_var_' name '.png']), 'Resolution', 200);  close(fig);
end
