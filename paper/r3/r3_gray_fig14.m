function r3_gray_fig14(useContinued, outFile)
%R3_GRAY_FIG14  Figure 14 (w1_designs_3x3.png of r3_w1_collect: same layout, sizes and
%   titles) with Du-Olhoff designs replaced by the continued runs (eps = 1e-3) of
%   r3_gray_continue / r3_gray_continue_mesh.
%   useContinued: meshes (nelx) whose DO panel uses the continued design, e.g. 800 or
%   [160 400 800].  outFile: PNG path (default results/r3/gray/mesh_designs_3x3_continued.png).
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
if nargin < 1, useContinued = 800; end
out = results_dir('r3');  gdir = fullfile(out, 'gray');
if nargin < 2, outFile = fullfile(gdir, 'mesh_designs_3x3_continued.png'); end
meshes = [160 20; 400 50; 800 100];
S = load(fullfile(out, 'w1a_designs.mat'));  W1a = S.designs;
T = readtable(fullfile(out, 'w1_mesh_convergence.csv'), 'TextType', 'string');
D = load(fullfile(gdir, 'gray_diag.mat'), 'DO800');
rowsName = {'Du-Olhoff (R = 0.06 m)', 'Yuksel-Yilmaz, R = 0.06 m', 'Proposed, R = 0.06 m'};
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 1800 520]);
tl = tiledlayout(fig, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for i = 1:3
    for jj = 1:3
        prob = problem_ss_beam(meshes(jj,1), meshes(jj,2));  ms = sprintf('%dx%d', meshes(jj,:));
        switch i
            case 1
                if ismember(meshes(jj,1), useContinued)
                    f = fullfile(gdir, ['do_' ms '_continued.mat']);
                    C = load(f, 'r');  x = C.r.x;  om = C.r.omegaCommon(1);
                else
                    x = storedDO(prob, ms, D);  om = T.omega1(T.mesh == ms & T.method == "du_olhoff");
                end
            case 2
                x = W1a(arrayfun(@(d) isequal(d.mesh, meshes(jj,:)) && strcmp(d.method, 'yuksel'), W1a)).x;
                om = T.omega1(T.mesh == ms & T.method == "yuksel" & contains(T.filter, "fixed"));
            case 3
                x = W1a(arrayfun(@(d) isequal(d.mesh, meshes(jj,:)) && strcmp(d.method, 'proposed'), W1a)).x;
                om = T.omega1(T.mesh == ms & T.method == "proposed" & contains(T.filter, "fixed"));
        end
        ax = nexttile(tl);
        imagesc(ax, [0 prob.L], [0 prob.H], 1 - reshape(x, prob.nely, prob.nelx));
        set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');
        title(ax, sprintf('%s, %s: \\omega_1 = %.1f rad/s', rowsName{i}, ms, om), 'FontWeight', 'normal', 'FontSize', 10);
    end
end
exportgraphics(fig, outFile, 'Resolution', 250);  close(fig);
fprintf('wrote %s\n', outFile);
end

function x = storedDO(prob, ms, D)
% stored Table 2 DO design in the common numbering (orientation fixed by omega1)
if strcmp(ms, '800x100'), x = D.DO800; return; end
recFile = fullfile(getenv('HOME'), 'Coding', 'topOpt4freqMax', 'examples', 'Performance', ...
    'paper_benchmark', 'campaign_mac_stagnation_x_PAPER', 'benchmark_records.mat');
S = load(recFile, 'records');  recs = S.records;
q = recs(arrayfun(@(r) isequal(double(r.mesh(:)'), [prob.nelx prob.nely]) && strcmp(r.method_key, 'olhoff') && ~r.is_warmup, recs));
xs = double(q.x(:));
cand = {xs, reshape(flipud(reshape(xs, prob.nely, prob.nelx)), [], 1)};
T = readtable(fullfile(results_dir('r3'), 'w1_mesh_convergence.csv'), 'TextType', 'string');
ref = T.omega1(T.mesh == ms & T.method == "du_olhoff");
om = cellfun(@(c) structural_modes(prob, c, 1), cand);
[~, c] = min(abs(om - ref));  x = cand{c};
end
