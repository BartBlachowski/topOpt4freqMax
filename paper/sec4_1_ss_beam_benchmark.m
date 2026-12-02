function T = sec4_1_ss_beam_benchmark(quick, nRep)
%SEC4_1_SS_BEAM_BENCHMARK  Section 4.1: benchmark of the three methods on the simply
%   supported beam.  Table 2 (iterations and run times on nine meshes), Figures 5-7
%   (designs at 400x50) and Figure 8 (stage time versus mesh size).
%
%   T = sec4_1_ss_beam_benchmark()             meshes 160x20 ... 800x100; Du-Olhoff
%                                              dominates the run time (about 3 h)
%   T = sec4_1_ss_beam_benchmark(true)         quick: 160x20 and 240x30, one timed run
%                                              per entry, about 6 min
%   T = sec4_1_ss_beam_benchmark(false, nRep)  nRep timed runs of the static methods
%   F = sec4_1_ss_beam_benchmark('reference')  no optimization: Figure 8 and its fits from
%                                              the run times printed in Table 2
%                                              (paper/reference/table2_paper.csv)
%
%   All methods with their native settings (Table 3) and the stagnation_x stop (W = 10,
%   1e-2), single thread.  Yuksel-Yilmaz and proposed: median of nRep = 5 timed runs
%   after one discarded run on the same mesh; Du-Olhoff: one run.
%   Count 1 / Count 2 and Time 1 / Time 2: outer iterations / inner MMA iterations and
%   outer loop without the MMA solves / MMA solves (Du-Olhoff); Stage 1 / Stage 2
%   (Yuksel-Yilmaz); reference eigenanalysis / static iterations (proposed).  Stage time
%   = Time 1 + Time 2.  Total = wall time of the solver call plus the final modal
%   analysis with the common evaluator.  Times depend on the machine; those of the paper
%   were measured on Apple silicon with MATLAB R2025b.
%   Output in results/sec4_1_benchmark/: table2.csv, designs.mat (final designs, used by
%   sec4_6_mesh_convergence), fig5-fig7 (designs), fig8a/fig8b and fig8_fits.csv.
if nargin < 1, quick = false; end
run(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'setup_paths.m'));
out = results_dir('sec4_1_benchmark');
if ischar(quick) || isstring(quick)
    assert(strcmpi(quick, 'reference'), 'sec4_1_ss_beam_benchmark: unknown option "%s"', quick);
    R = readtable(fullfile(fileparts(mfilename('fullpath')), 'reference', 'table2_paper.csv'), 'TextType', 'string');
    T = complexity_fit_png(R, out);
    return
end
if nargin < 2 || isempty(nRep), nRep = 5; end
maxNumCompThreads(1);
meshes = [160 20; 240 30; 320 40; 400 50; 480 60; 560 70; 640 80; 720 90; 800 100];
if quick, meshes = meshes(1:2, :); nRep = 1; end
w = problem_ss_beam(48, 6);  proposed_freq(w);  yuksel_freq(w);  du_olhoff(w, struct('maxOuter', 5));   % warm-up
rows = {};  designs = struct('mesh', {}, 'method', {}, 'x', {});
for k = 1:size(meshes, 1)
    prob = problem_ss_beam(meshes(k,1), meshes(k,2));  ms = sprintf('%dx%d', meshes(k,:));  Ne = prod(meshes(k,:));
    % Du-Olhoff: one run
    t0 = tic;  D = du_olhoff(prob);  oD = structural_modes(prob, D.x, 2);  tD = toc(t0);
    tS = [D.time.outerExclInner, D.time.inner];
    rows(end+1, :) = {ms, Ne, "Du-Olhoff", D.nOuter, D.nInner, tS(1), tS(2), sum(tS), tD, tD, tD, 1, oD(1)}; %#ok<AGROW>
    designs(end+1) = struct('mesh', meshes(k,:), 'method', 'Du-Olhoff', 'x', D.x); %#ok<AGROW>
    fprintf('%-8s Du-Olhoff      %4d outer %5d inner  stage %8.2f s (MMA %4.1f%%)  total %8.2f s  omega1 %.1f\n', ...
        ms, D.nOuter, D.nInner, sum(tS), 100*tS(2)/sum(tS), tD, oD(1));
    % Yuksel-Yilmaz and proposed: nRep timed runs (run 0 is discarded when nRep > 1)
    names = ["Yuksel-Yilmaz", "Proposed"];
    for m = 1:2
        tt = zeros(nRep, 3);                                   % Time 1, Time 2, Total
        for r = double(nRep == 1):nRep
            t0 = tic;
            if m == 1
                S = yuksel_freq(prob);  c = S.iterations(1:2);  ts = [S.time.stage1, S.time.stage2];
            else
                S = proposed_freq(prob);  c = [1, S.iterations];  ts = [S.time.reference, S.time.loop];
            end
            o = structural_modes(prob, S.x, 2);
            if r > 0, tt(r, :) = [ts, toc(t0)]; end
        end
        md = median(tt, 1);
        rows(end+1, :) = {ms, Ne, names(m), c(1), c(2), md(1), md(2), md(1) + md(2), md(3), min(tt(:,3)), max(tt(:,3)), nRep, o(1)}; %#ok<AGROW>
        designs(end+1) = struct('mesh', meshes(k,:), 'method', char(names(m)), 'x', S.x); %#ok<AGROW>
        fprintf('%-8s %-14s %4d + %4d           stage %8.2f s              total %8.2f s (%.2f-%.2f)  omega1 %.1f\n', ...
            ms, names(m), c, md(1) + md(2), md(3), min(tt(:,3)), max(tt(:,3)), o(1));
    end
    save(fullfile(out, 'designs.mat'), 'designs');
end
T = cell2table(rows, 'VariableNames', {'Mesh', 'Ne', 'Method', 'Count1', 'Count2', 'Time1_s', 'Time2_s', ...
    'StageTime_s', 'Total_s', 'Total_min_s', 'Total_max_s', 'nRuns', 'omega1'});
writetable(T, fullfile(out, 'table2.csv'));
% speedups of the proposed method (total run time)
tot = reshape(T.Total_s, 3, [])';                              % columns: Du-Olhoff, Yuksel-Yilmaz, proposed
fprintf('proposed method: %.0f-%.0f times faster than Du-Olhoff, %.2f-%.2f times faster than Yuksel-Yilmaz\n', ...
    min(tot(:,1)./tot(:,3)), max(tot(:,1)./tot(:,3)), min(tot(:,2)./tot(:,3)), max(tot(:,2)./tot(:,3)));
% Figures 5-7: designs at 400x50 (quick: at the finest mesh computed)
kf = find(meshes(:,1) == 400, 1);  if isempty(kf), kf = size(meshes, 1); end
files = {'fig5_du_olhoff', 'fig6_yuksel_yilmaz', 'fig7_proposed'};
for m = 1:3
    d = designs(3*(kf-1) + m);
    save_design_png(problem_ss_beam(d.mesh(1), d.mesh(2)), d.x, fullfile(out, sprintf('%s_%dx%d.png', files{m}, d.mesh)));
end
complexity_fit_png(T, out);                                    % Figure 8
end
