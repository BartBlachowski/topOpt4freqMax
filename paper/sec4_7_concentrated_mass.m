function T = sec4_7_concentrated_mass(quick)
%SEC4_7_CONCENTRATED_MASS  Section 4.7: simply supported beam (V_f = 0.5) with a
%   concentrated nonstructural mass at mid-span.  Table 11 and Figure 16.
%
%   T = sec4_7_concentrated_mass()        160x20 and 320x40, mu = 0.2, 0.5, 1.0 (~10 min)
%   T = sec4_7_concentrated_mass(true)    quick: 160x20 only (about 2 min)
%
%   mu = m_c/(rho_0 V_f V_0) is the mass relative to the mass of the design material; the
%   mass sits on a solid 0.1 m x 0.1 m patch (configs/problem_ss_beam_mass).  All three
%   methods use the physical filter radius R = 0.06 m and the stagnation_x stop (W = 10,
%   1e-2); the times are those of a single run.  Frequencies: lowest two structural
%   modes under the common evaluator.
%   Further columns, quoted in the text: type of the fundamental mode, share of the
%   concentrated mass in its kinetic energy, number of localized modes rejected below
%   omega_2, and for the proposed design the MAC_M between its fundamental mode and
%   phi_1^(0).
%   Output in results/sec4_7_concentrated_mass/: table11.csv, designs.mat and
%   fig16_designs_<mesh>.png (rows: mu; columns: Du-Olhoff, Yuksel-Yilmaz, proposed).
if nargin < 1, quick = false; end
run(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'setup_paths.m'));
out = results_dir('sec4_7_concentrated_mass');
maxNumCompThreads(1);
R = 0.06;  mus = [0.2 0.5 1.0];
meshes = [160 20; 320 40];
paper = cat(3, [134.8 132.0 131.1; 110.4 111.1 109.4; 90.2 91.4 89.1], ...
               [134.5 133.8 130.7; 111.0 112.3 109.6; 90.3 92.3 89.8]);     % omega_1: mu x method x mesh
if quick, meshes = meshes(1, :); end
meth = {'Du-Olhoff', 'Yuksel-Yilmaz', 'Proposed'};
rows = {};  designs = struct('mesh', {}, 'mu', {}, 'method', {}, 'x', {}, 'omega', {});
for im = 1:size(meshes, 1)
    nelx = meshes(im,1);  nely = meshes(im,2);  ms = sprintf('%dx%d', nelx, nely);
    for iu = 1:numel(mus)
        [prob, info] = problem_ss_beam_mass(nelx, nely, mus(iu));
        D = du_olhoff(prob, struct('filterRadius', R));
        Y = yuksel_freq(prob, struct('filterRadius', R));
        P = proposed_freq(prob, struct('filterRadius', R));
        runs = {D.x, sprintf('%d+%d', D.nOuter, D.nInner), D.time.total; ...
                Y.x, sprintf('%d+%d', Y.iterations), Y.time.total; ...
                P.x, sprintf('%d', P.iterations), P.time.total};
        oD = NaN;
        for k = 1:3
            x = runs{k,1};
            [om, Phi, nfo] = structural_modes(prob, x, 2);
            s = modeType(prob, x, Phi(:,1));
            if k == 1, oD = om(1); end
            mac = NaN;
            if k == 3, f = nfo.free;  mac = mac_mass(P.phi0(f,1), Phi(f,1), nfo.Mf); end
            gap = 100*(om(1)/oD - 1);
            fprintf('%-7s mu %.1f (m_c = %.2f kg) %-14s it %-9s %7.2f s  omega1 %7.2f  omega2 %7.2f  gap %+5.2f%%  %s, mass share %.2f\n', ...
                ms, mus(iu), info.mc, meth{k}, runs{k,2}, runs{k,3}, om, gap, s.type, s.kns);
            compare_with_paper(sprintf('%s mu=%.1f %s omega1', ms, mus(iu), meth{k}), om(1), paper(iu, k, im), 'rad/s');
            rows(end+1, :) = {ms, mus(iu), meth{k}, runs{k,2}, runs{k,3}, om(1), om(2), gap, s.type, s.kns, ...
                nfo.nRejectedBelow, mac}; %#ok<AGROW>
            designs(end+1) = struct('mesh', meshes(im,:), 'mu', mus(iu), 'method', meth{k}, 'x', x, 'omega', om); %#ok<AGROW>
        end
        save(fullfile(out, 'designs.mat'), 'designs');
    end
    % Figure 16 for this mesh: rows mu, columns methods; the square marks the mass patch
    base = problem_ss_beam(nelx, nely, 0.5);  a = 0.1;
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 2000 520]);
    tl = tiledlayout(fig, numel(mus), 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    for iu = 1:numel(mus)
        for k = 1:3
            d = designs(arrayfun(@(q) isequal(q.mesh, meshes(im,:)) && q.mu == mus(iu) && strcmp(q.method, meth{k}), designs));
            ax = nexttile(tl);
            imagesc(ax, [0 base.L], [0 base.H], 1 - reshape(d.x, nely, nelx));
            set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');  hold(ax, 'on');
            rectangle(ax, 'Position', [base.L/2 - a/2, base.H/2 - a/2, a, a], 'EdgeColor', [0.85 0 0], 'LineWidth', 1.2);
            title(ax, sprintf('%s, \\mu = %.1f: \\omega_1 = %.1f rad/s', strrep(meth{k}, '-', char(8211)), mus(iu), d.omega(1)), ...
                'FontWeight', 'normal', 'FontSize', 10);
        end
    end
    exportgraphics(fig, fullfile(out, sprintf('fig16_designs_%s.png', ms)), 'Resolution', 300);  close(fig);
end
T = cell2table(rows, 'VariableNames', {'mesh', 'mu', 'method', 'iterations', 'time_s', 'omega1', 'omega2', 'gap_pct', ...
    'mode1_type', 'mass_energy_share', 'rejected_below', 'MAC_M_phi1_phi10'});
writetable(T, fullfile(out, 'table11.csv'));
end

function s = modeType(prob, x, phi)
% Character of a mode phi (all dofs) of the design x:
%   kns   share of the kinetic energy carried by the concentrated mass
%   type  'sym-bending' | 'antisym-bending' | 'axial' | 'mixed', from the share of the
%         kinetic energy in the vertical motion and the symmetry of uy about mid-span
mdl = fe_mesh(prob);
[~, M] = assemble_KM(mdl, min(1, max(0, x(:))), prob.E, 1e-6*prob.E, prob.rho, 1e-6*prob.rho);
kin = phi .* (M*phi);  Tk = sum(kin);
ky = sum(kin(2:2:end))/Tk;
s.kns = sum(prob.nsMass(:).*phi.^2)/Tk;
uy = reshape(phi(2:2:end), prob.nely+1, prob.nelx+1);  uyM = fliplr(uy);
sym = sum(uy(:).*uyM(:))/max(norm(uy(:))^2, realmin);
if ky > 0.7 && sym > 0.7,      s.type = 'sym-bending';
elseif ky > 0.7 && sym < -0.7, s.type = 'antisym-bending';
elseif ky < 0.3,               s.type = 'axial';
else,                          s.type = 'mixed';
end
end
