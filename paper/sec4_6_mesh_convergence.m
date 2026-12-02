function T = sec4_6_mesh_convergence(quick)
%SEC4_6_MESH_CONVERGENCE  Section 4.6: mesh convergence of the optimized designs of the
%   simply supported beam (V_f = 0.5).  Table 10 and Figure 15.
%
%   T = sec4_6_mesh_convergence()        nine meshes 160x20 ... 800x100.  The static
%                                        methods take about 10 min; the Du-Olhoff
%                                        continuation takes about 4 h, plus about 2.5 h
%                                        if the designs of sec4_1_ss_beam_benchmark are
%                                        not available
%   T = sec4_6_mesh_convergence(true)    quick: 160x20 only, Du-Olhoff continuation
%                                        capped at 20 outer iterations (about 3 min)
%
%   Columns of Table 10 (omega_1 under the common evaluator):
%     Du-Olhoff (R)        the Du-Olhoff design of Table 2 (physical filter radius
%                          R = 0.06 m, its native setting), continued from its final
%                          design with the stopping tolerance 1e-3 (W = 10, at most 300
%                          further outer iterations);
%     Yuksel-Yilmaz (R),   the static methods with the same physical radius R = 0.06 m,
%     Proposed (R)         all other settings native;
%     (native)             radius 2.5 elements (Yuksel-Yilmaz) and 2 elements (proposed),
%                          as in Table 2;
%     Gap                  proposed (R) relative to Du-Olhoff (R).
%   The Du-Olhoff designs of Table 2 are read from results/sec4_1_benchmark/designs.mat
%   when sec4_1_ss_beam_benchmark has been run, and are computed here otherwise.
%   Output in results/sec4_6_mesh_convergence/: table10.csv, designs.mat and
%   fig15_designs.png (rows: Du-Olhoff, Yuksel-Yilmaz, proposed, all with R = 0.06 m;
%   columns: 160x20, 400x50, 800x100).
if nargin < 1, quick = false; end
run(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'setup_paths.m'));
out = results_dir('sec4_6_mesh_convergence');
maxNumCompThreads(1);
R = 0.06;  capDO = 300;
meshes = [160 20; 240 30; 320 40; 400 50; 480 60; 560 70; 640 80; 720 90; 800 100];
paper = [169.2 157.8 158.4 157.7 153.9; 167.3 160.1 157.3 159.6 157.1; 165.8 158.7 157.6 158.8 158.9; ...
         166.4 158.8 157.7 159.2 160.0; 166.0 161.4 157.5 159.4 160.3; 165.7 161.4 157.5 159.7 160.9; ...
         165.5 161.2 157.4 160.0 161.1; 165.6 161.2 157.5 160.2 161.4; 165.4 161.2 157.4 160.0 161.7];
if quick, meshes = meshes(1, :); capDO = 20; end
B = [];  bench = fullfile(fileparts(out), 'sec4_1_benchmark', 'designs.mat');
if exist(bench, 'file'), S = load(bench);  B = S.designs; end
rows = {};  designs = struct('mesh', {}, 'method', {}, 'x', {}, 'omega1', {});
for k = 1:size(meshes, 1)
    prob = problem_ss_beam(meshes(k,1), meshes(k,2));  ms = sprintf('%dx%d', meshes(k,:));
    % Du-Olhoff: design of Table 2, then continued with the tolerance 1e-3
    x0 = [];
    for j = 1:numel(B)
        if isequal(B(j).mesh, meshes(k,:)) && strcmp(B(j).method, 'Du-Olhoff'), x0 = B(j).x; end
    end
    if isempty(x0), D0 = du_olhoff(prob);  x0 = D0.x; end
    o0 = structural_modes(prob, x0, 1);
    D = du_olhoff(prob, struct('x0', x0, 'stopTol', 1e-3, 'maxOuter', capDO));
    oD = structural_modes(prob, D.x, 1);
    % static methods: physical radius and native radius
    PR = proposed_freq(prob, struct('filterRadius', R));  oPR = structural_modes(prob, PR.x, 1);
    YR = yuksel_freq(prob, struct('filterRadius', R));    oYR = structural_modes(prob, YR.x, 1);
    P  = proposed_freq(prob);                             oP  = structural_modes(prob, P.x, 1);
    Y  = yuksel_freq(prob);                               oY  = structural_modes(prob, Y.x, 1);
    gap = 100*(oPR/oD - 1);
    fprintf(['%-8s Du-Olhoff (R) %.1f (Table 2 design %.1f, +%d outer, %s) | Yuksel-Yilmaz (R) %.1f | proposed (R) %.1f | ' ...
        'native %.1f / %.1f | gap %+.1f%%\n'], ms, oD, o0, D.nOuter, D.status, oYR, oPR, oY, oP, gap);
    if ~quick
        v = [oD oYR oPR oY oP];  names = {'Du-Olhoff (R)', 'Yuksel-Yilmaz (R)', 'proposed (R)', 'Yuksel-Yilmaz (native)', 'proposed (native)'};
        for c = 1:5, compare_with_paper(sprintf('%s %s omega1', ms, names{c}), v(c), paper(k, c), 'rad/s'); end
    end
    rows(end+1, :) = {ms, oD, oYR, oPR, oY, oP, gap, o0, D.nOuter, D.status, sprintf('%d+%d', YR.iterations), PR.iterations}; %#ok<AGROW>
    designs(end+1) = struct('mesh', meshes(k,:), 'method', 'Du-Olhoff', 'x', D.x, 'omega1', oD); %#ok<AGROW>
    designs(end+1) = struct('mesh', meshes(k,:), 'method', 'Yuksel-Yilmaz', 'x', YR.x, 'omega1', oYR); %#ok<AGROW>
    designs(end+1) = struct('mesh', meshes(k,:), 'method', 'Proposed', 'x', PR.x, 'omega1', oPR); %#ok<AGROW>
    save(fullfile(out, 'designs.mat'), 'designs');
end
T = cell2table(rows, 'VariableNames', {'mesh', 'du_olhoff_R', 'yuksel_R', 'proposed_R', 'yuksel_native', 'proposed_native', ...
    'gap_pct', 'du_olhoff_table2', 'du_olhoff_extra_outer', 'du_olhoff_status', 'yuksel_R_iterations', 'proposed_R_iterations'});
writetable(T, fullfile(out, 'table10.csv'));
% Figure 15: designs with R = 0.06 m on 160x20, 400x50 and 800x100 (those computed)
cols = find(ismember(meshes(:,1), [160 400 800]))';
meth = {'Du-Olhoff', 'Yuksel-Yilmaz', 'Proposed'};
rowName = {['Du' char(8211) 'Olhoff (R = 0.06 m)'], ['Yuksel' char(8211) 'Yilmaz, R = 0.06 m'], 'Proposed, R = 0.06 m'};
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [50 50 600*numel(cols) 520]);
tl = tiledlayout(fig, 3, numel(cols), 'TileSpacing', 'compact', 'Padding', 'compact');
for i = 1:3
    for k = cols
        d = designs(arrayfun(@(q) isequal(q.mesh, meshes(k,:)) && strcmp(q.method, meth{i}), designs));
        prob = problem_ss_beam(meshes(k,1), meshes(k,2));
        ax = nexttile(tl);
        imagesc(ax, [0 prob.L], [0 prob.H], 1 - reshape(d.x, prob.nely, prob.nelx));
        set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');
        title(ax, sprintf('%s, %dx%d: \\omega_1 = %.1f rad/s', rowName{i}, meshes(k,:), d.omega1), ...
            'FontWeight', 'normal', 'FontSize', 10);
    end
end
exportgraphics(fig, fullfile(out, 'fig15_designs.png'), 'Resolution', 250);  close(fig);
end
