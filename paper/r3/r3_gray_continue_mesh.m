function r3_gray_continue_mesh(nelx)
%R3_GRAY_CONTINUE_MESH  Continue the stored Table 2 Du-Olhoff run on mesh nelx x nelx/8
%   from its final design, same settings (R = 0.06 m), tighter stop: stagnation_x with
%   eps_x = eps_M = 1e-3, W = 10, at most 300 extra outer iterations (as
%   r3_gray_continue at 800x100).  The adaptive move box restarts at 0.1.
%   Output: results/r3/gray/do_<mesh>_continued.mat / _log.csv
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
maxNumCompThreads(1);
out = fullfile(results_dir('r3'), 'gray');
nely = nelx/8;  ms = sprintf('%dx%d', nelx, nely);
prob = problem_ss_beam(nelx, nely);
recFile = fullfile(getenv('HOME'), 'Coding', 'topOpt4freqMax', 'examples', 'Performance', ...
    'paper_benchmark', 'campaign_mac_stagnation_x_PAPER', 'benchmark_records.mat');
S = load(recFile, 'records');  recs = S.records;
q = recs(arrayfun(@(r) isequal(double(r.mesh(:)'), [nelx nely]) && strcmp(r.method_key, 'olhoff') && ~r.is_warmup, recs));
xs = double(q.x(:));
cand = {xs, reshape(flipud(reshape(xs, nely, nelx)), [], 1)};
om = cellfun(@(c) structural_modes(prob, c, 1), cand);
T = readtable(fullfile(results_dir('r3'), 'w1_mesh_convergence.csv'), 'TextType', 'string');
ref = T.omega1(T.mesh == ms & T.method == "du_olhoff");
[d, c] = min(abs(om - ref));  assert(d < 1e-6*ref);  x0 = cand{c};
o0 = structural_modes(prob, x0, 2);
fprintf('%s start: stored design omega1 %.3f omega2 %.3f gray %.4f\n', ms, o0, mean(x0 > 0.1 & x0 < 0.9));
t = tic;
r = r3_gray_du_olhoff(prob, struct('x0', x0, 'filterRadius', 0.06, 'stopTol', 1e-3, 'stopWindow', 10, ...
    'maxOuter', 300, 'logEvery', 10));
tt = toc(t);
oc = structural_modes(prob, r.x, 2);
[I, ~] = meshgrid(1:nelx, 1:nely);  xc = (I(:) - 0.5)*prob.L/nelx;  e = xc < 1.5 | xc > prob.L - 1.5;
g = r.x > 0.1 & r.x < 0.9;
fprintf('END %s: status %s, +%d outer + %d inner, %.0f s; omega1 %.3f omega2 %.3f (common); gray whole %.4f ends %.4f middle %.4f\n', ...
    ms, r.status, r.nOuter, r.nInner, tt, oc, mean(g), mean(g(e)), mean(g(~e)));
r.wall = tt;  r.omegaCommon = oc;  r.omegaStored = o0;
r.grayWhole = mean(g);  r.grayEnds = mean(g(e));  r.grayMiddle = mean(g(~e));
r.storedOuter = q.counts.outer_iterations;  r.storedInner = q.counts.inner_iterations_total;
save(fullfile(out, ['do_' ms '_continued.mat']), 'r', 'x0');
writetable(r.log, fullfile(out, ['do_' ms '_continued_log.csv']));
end
