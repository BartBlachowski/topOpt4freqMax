function [prob, info] = problem_ss_beam_mass(nelx, nely, mu, patchSize)
%PROBLEM_SS_BEAM_MASS  Simply supported beam of Section 4.1 (8 m x 1 m, V_f = 0.5) with
%   a concentrated nonstructural mass m_c at mid-span and mid-height (Section 4.7).
%
%   [prob, info] = problem_ss_beam_mass(nelx, nely, mu)       patch 0.1 m x 0.1 m
%   [prob, info] = problem_ss_beam_mass(nelx, nely, mu, a)    patch a x a [m]
%
%   mu = m_c / (rho_0 V_f V_0): m_c relative to the mass of the design material.  m_c is
%   spread equally over the ux and uy dofs of the nodes of a small square patch (2x2
%   elements at 160x20, 4x4 at 320x40) centred at (L/2, H/2); the patch is passive solid.
%   prob.nsMass: diagonal of the nonstructural mass matrix, common dof numbering
%   (fe_mesh); prob.passive: the patch elements.  info: mc, patch, nodes, mu.
if nargin < 4 || isempty(patchSize), patchSize = 0.1; end
prob = problem_ss_beam(nelx, nely, 0.5);
hx = prob.L/nelx;  hy = prob.H/nely;
e = (0:nelx*nely-1)';
xc = (floor(e/nely) + 0.5)*hx;  yc = (mod(e, nely) + 0.5)*hy;
patch = find(abs(xc - prob.L/2) < patchSize/2 & abs(yc - prob.H/2) < patchSize/2);
mdl = fe_mesh(prob);
nodes = unique((mdl.edofMat(patch, 2:2:8))/2);          % 1-based node ids
mc = mu*prob.rho*prob.volfrac*prob.L*prob.H;
ns = zeros(mdl.ndof, 1);
ns(2*nodes - 1) = mc/numel(nodes);  ns(2*nodes) = mc/numel(nodes);
prob.passive = patch;
prob.nsMass = ns;
prob.name = sprintf('ss_beam_mass_mu%03.0f', 100*mu);
info = struct('mc', mc, 'patch', patch, 'nodes', nodes, 'mu', mu);
end
