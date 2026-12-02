function T = r3_w6_collect()
%R3_W6_COLLECT  Reviewer 3, R3.11 (W6): collects the W6 runs into results/r3/w6/w6_all.csv
%   and draws the 3x3 design figure for 320x40 (w6_designs_320x40.png, 300 dpi).
%   Extra columns: strut_mean_x / strut_grey = mean density and mean 4x(1-x) of the
%   mid-span elements (|x - L/2| < 0.05 m) between the patch and the chords
%   (0.1 m < y < 0.4 m and 0.6 m < y < 0.9 m); grey_all = mean 4x(1-x) of the design.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'setup_paths.m'));  addpath(fileparts(mfilename('fullpath')));
out = results_dir(fullfile('r3', 'w6'));
files = {'w6_pilot_160x20.csv', 'w6_pilot_160x20_mu050.csv', 'w6_pilot_320x40.csv'};
A = [];
for k = 1:numel(files), A = [A; readtable(fullfile(out, files{k}), 'TextType', 'string')]; end %#ok<AGROW>
mats = {'w6_pilot_designs_160x20.mat', 'w6_pilot_designs_160x20_mu050.mat', 'w6_pilot_designs_320x40.mat'};
D = struct('mesh', {}, 'mu', {}, 'method', {}, 'x', {}, 'omega', {});
meshOf = {'160x20', '160x20', '320x40'};
for k = 1:numel(mats)
    S = load(fullfile(out, mats{k}));
    for j = 1:numel(S.designs)
        d = S.designs(j);
        D(end+1) = struct('mesh', meshOf{k}, 'mu', d.mu, 'method', d.method, 'x', d.x, 'omega', d.omega); %#ok<AGROW>
    end
end
n = height(A);  sm = NaN(n,1);  sg = NaN(n,1);  ga = NaN(n,1);
for i = 1:n
    j = find(strcmp({D.mesh}, A.mesh(i)) & abs([D.mu] - A.mu(i)) < 1e-12 & strcmp({D.method}, A.method(i)), 1);
    nn = sscanf(A.mesh(i), '%dx%d');  nelx = nn(1);  nely = nn(2);
    X = reshape(D(j).x, nely, nelx);
    xc = ((1:nelx) - 0.5)*8/nelx;  yc = ((1:nely)' - 0.5)/nely;
    rows = (yc > 0.1 & yc < 0.4) | (yc > 0.6 & yc < 0.9);  cols = abs(xc - 4) < 0.05;
    S = X(rows, cols);  sm(i) = mean(S(:));  sg(i) = mean(4*S(:).*(1 - S(:)));  ga(i) = mean(4*X(:).*(1 - X(:)));
end
A.strut_mean_x = sm;  A.strut_grey = sg;  A.grey_all = ga;
[~, ord] = sortrows([double(A.mesh == "320x40"), A.mu, double(A.method == "Yuksel-Yilmaz") + 2*double(A.method == "Proposed")]);
A = A(ord, :);
T = A(:, {'mesh', 'mu', 'mc_kg', 'method', 'iterations', 'solver_time_s', 'omega1', 'omega2', 'phi1_type', 'phi2_type', ...
    'phi1_kns', 'MAC_phi1_phi10', 'gap_to_DO_pct', 'rejected_below', 'volume', 'strut_mean_x', 'strut_grey', 'grey_all'});
T = renamevars(T, {'solver_time_s', 'phi1_kns', 'MAC_phi1_phi10'}, {'total_time_s', 'mass_energy_share_phi1', 'MAC_M_phi1_phi10'});
writetable(T, fullfile(out, 'w6_all.csv'));
disp(T);

% ---- 3x3 figure, 320x40 --------------------------------------------------------------
nelx = 320;  nely = 40;  L = 8;  H = 1;  a = 0.1;
mus = [0.2 0.5 1.0];  meth = {'Du-Olhoff', 'Yuksel-Yilmaz', 'Proposed'};
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 2000 520]);
tl = tiledlayout(fig, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for r = 1:3
    for c = 1:3
        j = find(strcmp({D.mesh}, '320x40') & abs([D.mu] - mus(r)) < 1e-12 & strcmp({D.method}, meth{c}), 1);
        ax = nexttile(tl);
        imagesc(ax, [0 L], [0 H], 1 - reshape(D(j).x, nely, nelx));
        set(ax, 'YDir', 'normal');  colormap(ax, gray);  clim(ax, [0 1]);  axis(ax, 'image', 'off');  hold(ax, 'on');
        rectangle(ax, 'Position', [L/2 - a/2, H/2 - a/2, a, a], 'EdgeColor', [0.85 0 0], 'LineWidth', 1.2);
        title(ax, sprintf('%s, \\mu = %.1f: \\omega_1 = %.1f rad/s', meth{c}, mus(r), D(j).omega(1)), ...
            'FontWeight', 'normal', 'FontSize', 10);
    end
end
exportgraphics(fig, fullfile(out, 'w6_designs_320x40.png'), 'Resolution', 300);
close(fig);
end
