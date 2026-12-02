function r3_w6_checks()
%R3_W6_CHECKS  Reviewer 3, R3.11 (W6), checks of the nonstructural-mass extension.
%   (a) prob without nsMass/passive: 160x20 proposed, Yuksel-Yilmaz and Du-Olhoff
%       reproduce the stored Table 2 / W1 values (and designs, where stored);
%   (b) uniform design x = V_f (patch solid) with the mass: omega_1 from the code vs a
%       hand Rayleigh estimate for an SS Euler-Bernoulli beam with a central mass;
%   (c) the patch (with and without mass) creates no localized mode below omega_1.
%   Output: results/r3/w6/w6_checks.log (diary).
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'setup_paths.m'));  addpath(fileparts(mfilename('fullpath')));
maxNumCompThreads(1);
out = results_dir(fullfile('r3', 'w6'));
diary(fullfile(out, 'w6_checks.log'));  diary on;  c = onCleanup(@() diary('off'));
fprintf('W6 checks, %s\n', datestr(now));

% ---- (a) regression: nothing changes without nsMass --------------------------------
prob = problem_ss_beam(160, 20, 0.5);
ref = struct('prop', 153.858354947692, 'yy', 157.705440576357, 'do', 168.7000412616, ...
             'propR', 158.37, 'yyR', 157.84);              % Table 2 csv; W1a (2 decimals)
P = proposed_freq(prob);                       oP = structural_modes(prob, P.x);
PR = proposed_freq(prob, struct('filterRadius', 0.06));  oPR = structural_modes(prob, PR.x);
Y = yuksel_freq(prob);                         oY = structural_modes(prob, Y.x);
YR = yuksel_freq(prob, struct('filterRadius', 0.06));    oYR = structural_modes(prob, YR.x);
D = du_olhoff(prob, struct('filterRadius', 0.06));       oD = structural_modes(prob, D.x);
fprintf('(a) proposed native  it %d  omega1 %.10f  stored %.10f  diff %.2e\n', P.iterations, oP(1), ref.prop, oP(1)-ref.prop);
fprintf('(a) Yuksel native    it %d+%d  omega1 %.10f  stored %.10f  diff %.2e\n', Y.iterations, oY(1), ref.yy, oY(1)-ref.yy);
fprintf('(a) Du-Olhoff        outer %d inner %d  omega1 %.10f  stored %.10f  diff %.2e\n', D.nOuter, D.nInner, oD(1), ref.do, oD(1)-ref.do);
fprintf('(a) proposed R=0.06  it %d  omega1 %.4f  W1a %.2f\n', PR.iterations, oPR(1), ref.propR);
fprintf('(a) Yuksel R=0.06    it %d+%d  omega1 %.4f  W1a %.2f\n', YR.iterations, oYR(1), ref.yyR);
w1 = fullfile(root, 'results', 'r3', 'w1a_designs.mat');
if exist(w1, 'file')
    S = load(w1);
    for k = 1:numel(S.designs)
        d = S.designs(k);
        if isequal(d.mesh, [160 20])
            xn = PR.x;  if strcmp(d.method, 'yuksel'), xn = YR.x; end
            fprintf('(a) W1a stored %s design R=0.06: max|x - x_stored| = %.3e\n', d.method, max(abs(xn - d.x)));
        end
    end
end

% ---- (b) Rayleigh check on the uniform design ----------------------------------------
fprintf('\n(b) uniform design x = V_f = 0.5, patch solid\n');
E = prob.E;  H = prob.H;  L = prob.L;  vf = 0.5;
EI = vf^3*E*H^3/12;  rA = vf*prob.rho*H;
for mu = [0 0.2 1.0]
    [pm, im] = r3_w6_problem(160, 20, mu);
    x = vf*ones(160*20, 1);  x(im.patch) = 1;
    [om, Phi, inf] = structural_modes(pm, x, 3);
    lam1 = sqrt(inf.lambdaRaw(1));
    hand = sqrt((pi^4*EI/(2*L^3)) / (rA*L/2 + im.mc));        % sine shape, Rayleigh
    if mu == 0, om0 = om(1); end
    ratio = om0*sqrt((rA*L/2)/(rA*L/2 + im.mc));               % code's mu = 0 value scaled
    s = r3_w6_modeinfo(pm, x, Phi(:,1));
    fprintf('    mu %.1f  m_c %.2f kg  omega1 %.3f (raw %.3f, %d rejected below)  omega2 %.3f  omega3 %.3f\n', ...
        mu, im.mc, om(1), lam1, inf.nRejectedBelow, om(2), om(3));
    fprintf('           hand EB Rayleigh %.3f (code/hand %+.1f%%);  omega1(mu=0)*sqrt(M0/(M0+m_c)) %.3f (%+.1f%%);  phi1 %s ky %.3f kns %.3f sym %.2f\n', ...
        hand, 100*(om(1)/hand - 1), ratio, 100*(om(1)/ratio - 1), s.type, s.ky, s.kns, s.sym);
end
x = vf*ones(160*20,1);  om = structural_modes(prob, x, 1);
fprintf('    plain beam (no patch, no mass) omega1 %.3f, hand EB %.3f\n', om(1), sqrt((pi^4*EI/(2*L^3))/(rA*L/2)));

% ---- (c) local modes from the patch ---------------------------------------------------
fprintf('\n(c) lowest raw eigenpairs on the uniform design (keep flag, kns, type)\n');
for mu = [0 0.2 1.0]
    [pm, im] = r3_w6_problem(160, 20, mu);
    x = vf*ones(160*20, 1);  x(im.patch) = 1;
    [~, ~, inf] = structural_modes(pm, x, 6);
    U = zeros(numel(pm.nsMass), 1);
    for j = 1:min(6, numel(inf.lambdaRaw))
        U(:) = 0;  U(inf.free) = inf.Vraw(:, j);  s = r3_w6_modeinfo(pm, x, U);
        fprintf('    mu %.1f  mode %d  omega %9.3f  keep %d  kns %.3f  ky %.3f  sym %+.2f  %s\n', ...
            mu, j, sqrt(inf.lambdaRaw(j)), inf.keep(j), s.kns, s.ky, s.sym, s.type);
    end
end
end
