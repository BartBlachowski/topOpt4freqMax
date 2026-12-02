function T = sec4_3_building(quick)
%SEC4_3_BUILDING  Section 4.3: multi-story building with passive elements.  Table 7
%   (MAC-tracked modes), Figure 12 (design domain and designs for five values of alpha)
%   and the study of the reference shape at the end of the section.
%
%   T = sec4_3_building()        80x240, about 4 min
%   T = sec4_3_building(true)    quick: 40x120
%
%   Output in results/sec4_3_building/: table7.csv (with the lowest two structural
%   frequencies given in the caption of Figure 12), fig12a_design_domain.png,
%   building_alpha_<a>.png (Figure 12b-f) and reference_mode.csv.
%   Reference-shape study (alpha = 1): the mode of the solid design domain (the method),
%   the fundamental mode of a nonuniform design whose density decreases linearly with
%   height at the same volume, and the solid-domain mode with a smooth perturbation of
%   10% of its mass norm that respects the supports.
if nargin < 1, quick = false; end
run(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'setup_paths.m'));
out = results_dir('sec4_3_building');
if quick, prob = problem_building(40, 120);  paper = [];
else,     prob = problem_building();          paper = [87.11 56.00 45.37 35.27 35.95]; end
mdl = fe_mesh(prob);
% Figure 12a: passive frame (solid) and the design region at its uniform starting density
x0 = prob.volfrac*ones(mdl.nEl, 1);  x0(mdl.pas) = 1;
x0(mdl.act) = (prob.volfrac*mdl.nEl - numel(mdl.pas))/numel(mdl.act);
save_design_png(prob, x0, fullfile(out, 'fig12a_design_domain.png'));
T = alpha_sweep(prob, out, paper);
writetable(T, fullfile(out, 'table7.csv'));

% ---- choice of the reference shape (alpha = 1) --------------------------------------
base = proposed_freq(prob, struct('maxIter', 1));               % only for phi_1^(0)
f = mdl.free;  v = base.phi0(:,1);  om0 = base.omega0(1);
[~, Ms] = assemble_KM(mdl, ones(mdl.nEl,1), prob.E, prob.Emin, prob.rho, prob.rhoMin);
% graded design: active density 1.6 at the base to 0.4 at the top (relative), same volume
x = x0;
yc = repmat(((1:mdl.nely)' - 0.5)/mdl.nely, mdl.nelx, 1);  prof = 1.6 - 1.2*yc;
x(mdl.act) = x(mdl.act).*prof(mdl.act)/mean(prof(mdl.act));  x = min(1, max(1e-3, x));
[K, M] = assemble_KM(mdl, x, prob.E, prob.Emin, prob.rho, prob.rhoMin);
[V, D] = eigs(K(f,f), M(f,f), 1, 'smallestabs', struct('tol', 1e-12, 'v0', sin((1:numel(f))'*0.7071067811865476) + 0.5));
vg = zeros(mdl.ndof,1);  vg(f) = V/sqrt(V'*Ms(f,f)*V);
% perturbed solid-domain mode
nn = mdl.ndof/2;  ids = (1:nn)';
nx = floor((ids-1)/(mdl.nely+1))/mdl.nelx;  ny = mod(ids-1, mdl.nely+1)/mdl.nely;
pert = zeros(mdl.ndof,1);  pert(1:2:end) = sin(3*pi*ny).*cos(pi*nx);  pert(2:2:end) = 0.5*sin(2*pi*ny).*sin(2*pi*nx);
pert(setdiff(1:mdl.ndof, f)) = 0;
vp = v + 0.10*pert/sqrt(pert(f)'*Ms(f,f)*pert(f));  vp = vp/sqrt(vp(f)'*Ms(f,f)*vp(f));
refs = {'solid', v, om0;  'graded', vg, sqrt(D);  'perturbed', vp, om0};
rows = {};
for k = 1:3
    P = proposed_freq(prob, struct('reference', struct('omega0', refs{k,3}, 'phi0', refs{k,2})));
    om = structural_modes(prob, P.x);
    fprintf('%-9s reference: omega %.1f rad/s, MAC with the solid-domain mode %.3f, %d iterations, omega1/2 = %.2f / %.2f rad/s\n', ...
        refs{k,1}, refs{k,3}, mac_mass(refs{k,2}(f), v(f), Ms(f,f)), P.iterations, om);
    rows(end+1, :) = {refs{k,1}, refs{k,3}, mac_mass(refs{k,2}(f), v(f), Ms(f,f)), P.iterations, om(1), om(2)}; %#ok<AGROW>
end
R = cell2table(rows, 'VariableNames', {'reference', 'omega_reference', 'MAC_with_solid', 'iterations', 'omega1', 'omega2'});
writetable(R, fullfile(out, 'reference_mode.csv'));
end
