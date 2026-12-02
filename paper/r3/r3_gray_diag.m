function r3_gray_diag()
%R3_GRAY_DIAG  Gray zones of the Du-Olhoff design at 800x100 (Figure 14 / Table 10,
%   = the Table 2 DO runs, R = 0.06 m).  Steps 1-2 of the diagnosis:
%   (1) gray fraction (0.1 < x < 0.9) and mean 4x(1-x) over the whole beam and over the
%       two end regions (element centre within 1.5 m of x = 0 or x = 8) for the stored DO
%       designs (Table 2 campaign) and the proposed / Yuksel-Yilmaz R = 0.06 m designs (W1a),
%       plus iterations and stop status -> results/r3/gray/gray_table.csv
%   (2) eigenvalue sensitivity of the 800x100 DO design in DO's own model (Pedersen
%       stiffness, linear mass, filtered as in DO) -> gray_sens_800x100.csv / .png
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
maxNumCompThreads(1);
out = fullfile(results_dir('r3'), 'gray');  if ~exist(out, 'dir'), mkdir(out); end
recFile = fullfile(getenv('HOME'), 'Coding', 'topOpt4freqMax', 'examples', 'Performance', ...
    'paper_benchmark', 'campaign_mac_stagnation_x_PAPER', 'benchmark_records.mat');
meshes = [160 20; 240 30; 320 40; 400 50; 480 60; 560 70; 640 80; 720 90; 800 100];
S = load(recFile, 'records');  recs = S.records;
W = load(fullfile(results_dir('r3'), 'w1a_designs.mat'));  W1a = W.designs;
o = detectImportOptions(fullfile(results_dir('r3'), 'w1a_fixed_radius.csv'));
o = setvartype(o, intersect(o.VariableNames, {'mesh','method','iterations','stop'}), 'string');
A = readtable(fullfile(results_dir('r3'), 'w1a_fixed_radius.csv'), o);
rows = {};  DO800 = [];
for k = 1:9
    prob = problem_ss_beam(meshes(k,1), meshes(k,2));  ms = sprintf('%dx%d', meshes(k,:));
    q = recs(arrayfun(@(r) isequal(double(r.mesh(:)'), meshes(k,:)) && strcmp(r.method_key, 'olhoff') && ~r.is_warmup, recs));
    xd = doCommon(prob, double(q.x(:)), q);
    st = q.stopping;
    rows(end+1,:) = [{ms, 'du_olhoff', sprintf('%d+%d', q.counts.outer_iterations, q.counts.inner_iterations_total), ...
        sprintf('%s: maxRelCh %.2e, range(Mnd) %.2e', q.status, st.final_stagnation_relative_change, st.final_stagnation_grayness_range)}, ...
        num2cell(grayStats(prob, xd))]; %#ok<AGROW>
    if k == 9, DO800 = xd; end
    for m = ["proposed", "yuksel"]
        x = W1a(arrayfun(@(d) isequal(d.mesh, meshes(k,:)) && strcmp(d.method, m), W1a)).x;
        a = A(A.mesh == ms & A.method == m, :);
        rows(end+1,:) = [{ms, char(m) + " R=0.06", char(a.iterations), char(a.stop)}, num2cell(grayStats(prob, x))]; %#ok<AGROW>
    end
end
T = cell2table(rows, 'VariableNames', {'mesh','method','iterations','stop','gray_frac','Mnd','gray_frac_ends', ...
    'Mnd_ends','gray_frac_middle','Mnd_middle','omega1','omega2'});
writetable(T, fullfile(out, 'gray_table.csv'));  disp(T);

% ---- (2) sensitivity of the 800x100 DO design --------------------------------------
prob = problem_ss_beam(800, 100);
r = r3_gray_du_olhoff(prob, struct('x0', DO800, 'sensOnly', true));
s = r.sens;  x = DO800;
[xc, ~] = centres(prob);  ends = xc < 1.5 | xc > prob.L - 1.5;
cls = {'gray, end zones', ends & x > 0.1 & x < 0.9; 'gray, middle', ~ends & x > 0.1 & x < 0.9; ...
       'solid (x>=0.9), all', x >= 0.9; 'solid (x>=0.9), end zones', ends & x >= 0.9; ...
       'solid (x>=0.9), middle', ~ends & x >= 0.9; 'void (x<=0.1), all', x <= 0.1; 'void (x<=0.1), end zones', ends & x <= 0.1};
rr = {};
for v = {'raw', 'filtered'}
    g = s.(v{1});  gm = max(abs(g));
    for c = 1:size(cls,1)
        m = cls{c,2};
        rr(end+1,:) = {v{1}, cls{c,1}, nnz(m), mean(abs(g(m)))/gm, median(abs(g(m)))/gm, mean(g(m))/gm, mean(g(m) > 0)}; %#ok<AGROW>
    end
end
TS = cell2table(rr, 'VariableNames', {'sensitivity','region','n','mean_abs_over_max','median_abs_over_max','mean_signed_over_max','share_positive'});
writetable(TS, fullfile(out, 'gray_sens_800x100.csv'));  disp(TS);
fprintf('native omega1..3 = %.3f %.3f %.3f rad/s, R = %.2f elements\n', s.omega(1:3), s.Rel);
save(fullfile(out, 'gray_diag.mat'), 'T', 'TS', 's', 'DO800');
% maps
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1600 900]);
tl = tiledlayout(fig, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
show(nexttile(tl), prob, 1 - x, gray, [0 1], 'Du-Olhoff 800x100 (stored Table 2 design), 1 - x');
for v = {'raw', 'filtered'}
    g = s.(v{1});
    show(nexttile(tl), prob, log10(abs(g)/max(abs(g)) + 1e-8), parula, [-6 0], ...
        sprintf('log_{10} |d\\lambda_1/dx_e| / max, %s (DO model: Pedersen stiffness, linear mass%s)', v{1}, ...
        ternary(strcmp(v{1}, 'filtered'), ', Sigmund filter R = 6 el.', '')));
    colorbar;
end
exportgraphics(fig, fullfile(out, 'gray_sens_800x100.png'), 'Resolution', 200);  close(fig);
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1600 330]);
g = s.filtered;  gm = max(abs(g));
show(axes(fig), prob, g/gm, redblue(), [-0.05 0.05], 'filtered d\lambda_1/dx_e / max, signed, clipped to \pm0.05');  colorbar;
exportgraphics(fig, fullfile(out, 'gray_sens_800x100_signed.png'), 'Resolution', 200);  close(fig);
end

function xd = doCommon(prob, xs, q)
% stored design: pick the orientation that reproduces the stored common-evaluator omega1
cand = {xs, reshape(flipud(reshape(xs, prob.nely, prob.nelx)), [], 1)};
om = cellfun(@(c) structural_modes(prob, c, 1), cand);
T = readtable(fullfile(results_dir('r3'), 'w1_mesh_convergence.csv'), 'TextType', 'string');
ref = T.omega1(T.mesh == sprintf('%dx%d', prob.nelx, prob.nely) & T.method == "du_olhoff");
[d, c] = min(abs(om - ref));  assert(d < 1e-6*ref);  xd = cand{c};
end

function v = grayStats(prob, x)
x = x(:);  [xc, ~] = centres(prob);  ends = xc < 1.5 | xc > prob.L - 1.5;
gf = @(m) mean(x(m) > 0.1 & x(m) < 0.9);  mn = @(m) 4*mean(x(m).*(1 - x(m)));
om = structural_modes(prob, x, 2);
v = [gf(true(size(x))), mn(true(size(x))), gf(ends), mn(ends), gf(~ends), mn(~ends), om(1), om(2)];
end

function [xc, yc] = centres(prob)
dx = prob.L/prob.nelx;  dy = prob.H/prob.nely;
[I, J] = meshgrid(1:prob.nelx, 1:prob.nely);   % common numbering: column-major, ely from bottom
xc = (I(:) - 0.5)*dx;  yc = (J(:) - 0.5)*dy;
end

function show(ax, prob, v, cmap, cl, ttl)
imagesc(ax, [0 prob.L], [0 prob.H], reshape(v, prob.nely, prob.nelx));
set(ax, 'YDir', 'normal');  colormap(ax, cmap);  clim(ax, cl);  axis(ax, 'image');
hold(ax, 'on');  xline(ax, [1.5 prob.L-1.5], 'r--');  title(ax, ttl, 'FontWeight', 'normal');
end

function c = redblue()
t = linspace(0, 1, 128)';  c = [[t; ones(128,1)], [t; flipud(t)], [ones(128,1); flipud(t)]];
end

function o = ternary(c, a, b)
if c, o = a; else, o = b; end
end
