function T = r3_refmodes_fig()
%R3_REFMODES_FIG  Reference modes of the solid design domain (x = 1 everywhere) for
%   Figures 10 and 11: the first two eigenpairs of the clamped beam (Sec. 4.2, 400x50)
%   and of the building (Sec. 4.3, 80x240), computed exactly as in Step I of
%   proposed_freq (same mesh, same SIMP/mass law, same eigs settings).
%   Each mode is drawn as the deformed design domain (dark elements on the deformed
%   mesh, light grey outline of the undeformed domain), amplitude 8% of L (beam) and
%   15% of W (building), no axes.  Beam panels 1436 px wide (as alpha_*.png), building
%   panels 909 px high (as building_alpha_*.png).
%   Output: results/r3/refmodes/refmode_{clamped,building}_{1,2}.png, refmodes.csv;
%   the PNGs are also copied to the revision figures folder if it exists.
run(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'setup_paths.m'));
maxNumCompThreads(1);
out = results_dir(fullfile('r3', 'refmodes'));
figDir = fullfile(getenv('HOME'), 'Reviews', 'MDPI_Frequency_maximization_of_planar_structures', 'revision', 'figures');
cases = {problem_clamped_beam(), 'clamped',  [290.89 725.34], 0.08, 'width',  1436;
         problem_building(),     'building', [66.13 303.11],  0.15, 'height', 909};
rows = {};
for ic = 1:size(cases, 1)
    prob = cases{ic,1};  tag = cases{ic,2};  paperOm = cases{ic,3};
    mdl = fe_mesh(prob);  f = mdl.free;
    [K, M] = assemble_KM(mdl, ones(mdl.nEl,1), prob.E, prob.Emin, prob.rho, prob.rhoMin, 3, 0);
    v0 = sin((1:numel(f))'*0.7071067811865476) + 0.5;
    [V, D] = eigs(K(f,f), M(f,f), 2, 'smallestabs', struct('tol', 1e-12, 'v0', v0));
    [lam, ix] = sort(real(diag(D)));  V = V(:, ix);  om = sqrt(lam);
    for k = 1:2
        phi = zeros(mdl.ndof, 1);  phi(f) = V(:,k)/sqrt(V(:,k)'*M(f,f)*V(:,k));
        ux = phi(1:2:end);  uy = phi(2:2:end);
        % mode character: kinetic-energy share of x / y motion, symmetry about the midline
        Mx = M(1:2:end, 1:2:end);  My = M(2:2:end, 2:2:end);
        ekx = ux'*Mx*ux;  eky = uy'*My*uy;  shX = ekx/(ekx + eky);
        [nx, ny] = nodeXY(mdl);
        [mirror, sgn] = mirrorMap(mdl, nx, ny, tag);
        % even part about the midline: symmetric mode -> ~1, antisymmetric -> ~0
        us = [ux, uy];  um = us(mirror, :).*sgn;
        symShare = sum(sum((us + um).^2))/(sum(sum((us + um).^2)) + sum(sum((us - um).^2)));
        fprintf('%-8s mode %d: omega = %8.2f rad/s (paper %.2f, diff %+.3f%%)  KE share x-motion %.3f  symmetric share %.3f\n', ...
            tag, k, om(k), paperOm(k), 100*(om(k)/paperOm(k) - 1), shX, symShare);
        rows(end+1, :) = {tag, k, om(k), paperOm(k), shX, symShare}; %#ok<AGROW>
        % sign: beam -> largest vertical deflection upward; building -> top sways right
        if strcmp(tag, 'clamped'), [~, i] = max(abs(uy)); s = sign(uy(i));
        else, [~, i] = max(abs(ux)); s = sign(ux(i)); end
        if s == 0, s = 1; end
        amp = cases{ic,4}*prob.L/max(hypot(ux, uy));
        file = fullfile(out, sprintf('refmode_%s_%d.png', tag, k));
        plotMode(mdl, nx + s*amp*ux, ny + s*amp*uy, file, cases{ic,5}, cases{ic,6});
        if exist(figDir, 'dir'), copyfile(file, figDir); end
    end
    if any(abs(round(om(:)', 2) - paperOm) > 0.006)
        warning('r3_refmodes_fig:freq', '%s: frequencies differ from the paper', tag);
    end
end
T = cell2table(rows, 'VariableNames', {'case', 'mode', 'omega', 'omega_paper', 'KE_share_x', 'symmetric_share'});
writetable(T, fullfile(out, 'refmodes.csv'));
end

function [nx, ny] = nodeXY(mdl)
ids = (1:(mdl.nelx+1)*(mdl.nely+1))';
nx = floor((ids-1)/(mdl.nely+1))*mdl.hx;  ny = mod(ids-1, mdl.nely+1)*mdl.hy;
end

function [mirror, sgn] = mirrorMap(mdl, nx, ny, tag)
% node index of the mirror image and the sign flip of [ux uy]: beam about x = L/2,
% building about x = W/2 (vertical axis in both cases)
ix = round(nx/mdl.hx);  iy = round(ny/mdl.hy);
mirror = (mdl.nelx - ix)*(mdl.nely+1) + iy + 1;  sgn = [-1 1];
if ~any(strcmp(tag, {'clamped', 'building'})), error('unknown case'); end
end

function plotMode(mdl, X, Y, file, dim, px)
e = (1:mdl.nEl)' - 1;  elx = floor(e/mdl.nely);  ely = mod(e, mdl.nely);
n1 = (mdl.nely+1)*elx + ely + 1;  n2 = (mdl.nely+1)*(elx+1) + ely + 1;
F = [n1, n2, n2 + 1, n1 + 1];
fig = figure('Visible', 'off', 'Color', 'w');
ax = axes(fig, 'Position', [0 0 1 1]);  hold(ax, 'on');
patch(ax, 'Faces', F, 'Vertices', [X Y], 'FaceColor', [0.15 0.15 0.15], 'EdgeColor', 'none');
plot(ax, [0 mdl.L mdl.L 0 0], [0 0 mdl.H mdl.H 0], '-', 'Color', [0.7 0.7 0.7], 'LineWidth', 1);
axis(ax, 'equal', 'off');
xl = [min([X; 0]) max([X; mdl.L])];  yl = [min([Y; 0]) max([Y; mdl.H])];
pad = 0.01*max(diff(xl), diff(yl));
xlim(ax, xl + [-pad pad]);  ylim(ax, yl + [-pad pad]);
tmp = [tempname '.png'];
exportgraphics(fig, tmp, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig);
I = imread(tmp);  delete(tmp);
if strcmp(dim, 'width'), I = imresize(I, [NaN px]); else, I = imresize(I, [px NaN]); end
imwrite(I, file);
end
