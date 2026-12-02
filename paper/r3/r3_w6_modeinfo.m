function s = r3_w6_modeinfo(prob, x, phi)
%R3_W6_MODEINFO  Type of a mode phi (all dofs, common numbering) of design x:
%   ky   share of kinetic energy in uy (structural + nonstructural mass, full M)
%   kns  share of kinetic energy carried by the nonstructural mass
%   sym  correlation of uy with its mirror image about x = L/2 (+1 symmetric, -1 anti)
%   symx same for ux with sign flip (axial mode symmetric in the x sense)
%   type 'sym-bending' | 'antisym-bending' | 'axial' | 'mixed'
mdl = fe_mesh(prob);
[~, M] = assemble_KM(mdl, min(1, max(0, x(:))), prob.E, 1e-6*prob.E, prob.rho, 1e-6*prob.rho);
kin = phi .* (M*phi);  T = sum(kin);
s.ky = sum(kin(2:2:end))/T;
s.kns = 0;
if isfield(prob, 'nsMass') && ~isempty(prob.nsMass), s.kns = sum(prob.nsMass(:).*phi.^2)/T; end
uy = reshape(phi(2:2:end), prob.nely+1, prob.nelx+1);  ux = reshape(phi(1:2:end), prob.nely+1, prob.nelx+1);
uyM = fliplr(uy);  uxM = -fliplr(ux);
s.sym = sum(uy(:).*uyM(:))/max(norm(uy(:))^2, realmin);
s.symx = sum(ux(:).*uxM(:))/max(norm(ux(:))^2, realmin);
if s.ky > 0.7 && s.sym > 0.7,      s.type = 'sym-bending';
elseif s.ky > 0.7 && s.sym < -0.7, s.type = 'antisym-bending';
elseif s.ky < 0.3,                 s.type = 'axial';
else,                              s.type = 'mixed';
end
end
