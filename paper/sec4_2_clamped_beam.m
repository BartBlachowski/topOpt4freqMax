function T = sec4_2_clamped_beam(quick)
%SEC4_2_CLAMPED_BEAM  Section 4.2: clamped beam optimized for a combination of the first
%   two modes.  Table 6 (MAC-tracked modes), Figure 10 (designs for five values of the
%   load weight alpha) and Figure 11 (mode switching at alpha = 1 and alpha = 0).
%
%   T = sec4_2_clamped_beam()        400x50, about 3 min
%   T = sec4_2_clamped_beam(true)    quick: 160x20
%
%   Output in results/sec4_2_clamped_beam/: table6.csv (with the lowest two structural
%   frequencies given in the caption of Figure 10), clamped_beam_alpha_<a>.png
%   (Figure 10a-e) and fig11_alpha<a>_mode<k>.png: for alpha = 1 and alpha = 0 the second
%   structural mode and the structural mode that matches phi_2^(0) best, each drawn over
%   the reference shape phi_2^(0) of the design domain.
if nargin < 1, quick = false; end
run(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'setup_paths.m'));
out = results_dir('sec4_2_clamped_beam');
if quick, prob = problem_clamped_beam(160, 20);  paper = [];
else,     prob = problem_clamped_beam();          paper = [368.24 288.83 259.52 231.06 115.87]; end
[T, runs] = alpha_sweep(prob, out, paper);
writetable(T, fullfile(out, 'table6.csv'));
% Figure 11: mode switching at the two ends of the alpha range
mdl = fe_mesh(prob);
for a = [1 0]
    r = runs([runs.alpha] == a);
    [~, ~, info] = structural_modes(prob, r.x, 1, struct('mdl', mdl, 'kStart', 100));
    sel = find(info.keep);  f = info.free;
    mac = zeros(numel(sel), 1);
    for k = 1:numel(sel), mac(k) = mac_mass(r.phi0(f, 2), info.Vraw(:, sel(k)), info.Mf); end
    [~, kBest] = max(mac);
    for k = unique([2 kBest], 'stable')
        om = sqrt(info.lambdaRaw(sel(k)));
        file = fullfile(out, sprintf('fig11_alpha%d_mode%d.png', a, k));
        mode_overlay_png(prob, mdl, r.x, r.phi0(f, 2), info.Vraw(:, sel(k)), info.Mf, f, k, om, mac(k), file);
        fprintf('Figure 11, alpha = %d: structural mode %d, omega = %.1f rad/s, MAC_M with phi_2^(0) = %.3g\n', a, k, om, mac(k));
    end
end
end
