function [T, runs] = alpha_sweep(prob, outDir, paperOmega1)
%ALPHA_SWEEP  Two-mode load weighting of Sections 4.2 and 4.3 on one example.
%
%   [T, runs] = alpha_sweep(prob, outDir, paperOmega1)
%
%   Objective (Eq. (15)): alpha c_1 + (1 - alpha) c_2 with the inertial loads of the first
%   two modes of the solid design domain, alpha = 1, 0.75, 0.5, 0.25, 0.  For every design:
%   the lowest two structural frequencies (captions of Figures 10 and 12) and the tracked
%   modes of Tables 6 and 7: for each reference shape phi_j^(0), the structural mode among
%   the 100 lowest eigenpairs with the largest mass-weighted MAC (Eq. (11)), its position
%   among the structural modes, its MAC, its frequency and the gain relative to the solid
%   design domain, (omega_j / omega_j^(0) - 1) x 100%.
%   The designs are written to outDir as <name>_alpha_<a>.png.  paperOmega1 (optional):
%   omega_1 printed in the paper for the five designs, for a comparison line.
%   runs: struct array with alpha, x, phi0, omega0 of the five designs.
if nargin < 3, paperOmega1 = []; end
alphas = [1 0.75 0.5 0.25 0];
mdl = fe_mesh(prob);
rows = {};  runs = struct('alpha', {}, 'x', {}, 'phi0', {}, 'omega0', {});
for ia = 1:numel(alphas)
    P = proposed_freq(prob, struct('alpha', alphas(ia)));
    [om, ~, info] = structural_modes(prob, P.x, 2, struct('mdl', mdl));
    tr = trackModes(prob, mdl, P.x, P.phi0);
    om0 = P.omega0(:);  gain = 100*(tr(:,3)./om0(1:2) - 1);
    fprintf(['%-12s alpha=%.2f  %3d it  omega1/2 = %7.2f / %7.2f | phi1: mode %2d MAC %.3f %7.1f (%+4.0f%%) | ' ...
        'phi2: mode %2d MAC %.3f %7.1f (%+4.0f%%)\n'], prob.name, alphas(ia), P.iterations, om, ...
        tr(1,1), tr(1,2), tr(1,3), gain(1), tr(2,1), tr(2,2), tr(2,3), gain(2));
    if ~isempty(paperOmega1)
        compare_with_paper(sprintf('%s alpha=%.2f omega1', prob.name, alphas(ia)), om(1), paperOmega1(ia), 'rad/s');
    end
    rows(end+1, :) = {prob.name, alphas(ia), P.iterations, om(1), om(2), info.nRejectedBelow, ...
        tr(1,1), tr(1,2), tr(1,3), gain(1), tr(2,1), tr(2,2), tr(2,3), gain(2)}; %#ok<AGROW>
    runs(end+1) = struct('alpha', alphas(ia), 'x', P.x, 'phi0', P.phi0, 'omega0', om0); %#ok<AGROW>
    save_design_png(prob, P.x, fullfile(outDir, sprintf('%s_alpha_%.2f.png', prob.name, alphas(ia))));
end
fprintf('%s: solid design domain omega_1^(0) = %.2f, omega_2^(0) = %.2f rad/s\n', prob.name, runs(1).omega0(1:2));
T = cell2table(rows, 'VariableNames', {'case', 'alpha', 'iterations', 'omega1', 'omega2', 'n_rejected', ...
    'phi1_mode', 'phi1_MAC', 'phi1_omega', 'phi1_gain_pct', 'phi2_mode', 'phi2_MAC', 'phi2_omega', 'phi2_gain_pct'});
end

function tr = trackModes(prob, mdl, x, phi0)
% Mode tracking of Section 2.4: among the structural modes of the 100 lowest eigenpairs,
% the best mass-MAC match of each reference shape: [position, MAC, omega].
[~, ~, info] = structural_modes(prob, x, 1, struct('mdl', mdl, 'kStart', 100));
sel = find(info.keep);  f = info.free;
tr = zeros(2, 3);
for j = 1:2
    m = zeros(numel(sel), 1);
    for k = 1:numel(sel), m(k) = mac_mass(phi0(f, j), info.Vraw(:, sel(k)), info.Mf); end
    [best, kb] = max(m);
    tr(j, :) = [kb, best, sqrt(info.lambdaRaw(sel(kb)))];
end
end
