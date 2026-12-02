function F = complexity_fit_png(T, outDir)
%COMPLEXITY_FIT_PNG  Figure 8: stage time (Time 1 + Time 2 of Table 2) versus the number
%   of elements N_e for the three methods, with the power-law fits T = C N_e^b.
%
%   F = complexity_fit_png(T, outDir)
%
%   T: table with the columns Ne, Method ("Du-Olhoff" | "Yuksel-Yilmaz" | "Proposed") and
%   StageTime_s, as written by sec4_1_ss_beam_benchmark.
%   (a) fig8a_fit_loglog.png: C and b from a least-squares fit of log T on log N_e;
%   (b) fig8b_fit_fixed_exponent.png: b = 3/2 fixed, C from a least-squares fit of T.
%   F: table of the fitted C, b and R^2, also written to fig8_fits.csv.
meth = ["Du-Olhoff", "Yuksel-Yilmaz", "Proposed"];
Ne = unique(T.Ne);  t = NaN(numel(Ne), 3);
for m = 1:3
    for r = 1:numel(Ne)
        k = T.Ne == Ne(r) & string(T.Method) == meth(m);
        if any(k), t(r, m) = T.StageTime_s(find(k, 1)); end
    end
end
labels = strrep(cellstr(meth), '-', char(8211));            % en dash in the legend
[Cf, bf, R2f] = fitPower(Ne, t, []);
[Cx, bx, R2x] = fitPower(Ne, t, 1.5);
rows = cell(3, 6);
for m = 1:3
    fprintf('Figure 8 %-14s free: C = %.4e  b = %.4f  R2 = %.4f | b = 3/2: C = %.4e  R2 = %.4f\n', ...
        meth(m), Cf(m), bf(m), R2f(m), Cx(m), R2x(m));
    rows(m, :) = {meth(m), Cf(m), bf(m), R2f(m), Cx(m), R2x(m)};
end
F = cell2table(rows, 'VariableNames', {'method', 'C_free', 'b_free', 'R2_free', 'C_fixed15', 'R2_fixed15'});
writetable(F, fullfile(outDir, 'fig8_fits.csv'));
drawFit(Ne, labels, t, Cf, bf, true, 'Stage-time complexity fit:  T(N_e) = C \cdot N_e^{exp}  (log-log)', ...
    fullfile(outDir, 'fig8a_fit_loglog.png'));
drawFit(Ne, labels, t, Cx, bx, false, sprintf(['Stage-time fixed-exponent fit (C estimated only):  ' ...
    'T(N_e) = C \\cdot N_e^{%.2f}  (linear)'], 1.5), fullfile(outDir, 'fig8b_fit_fixed_exponent.png'));
end

function [C, b, R2] = fitPower(Ne, t, bFixed)
% Per method: T = C Ne^b.  bFixed empty: C and b from log T = log C + b log Ne (R2 on
% log T).  bFixed given: C = (Ne^b)'T / (Ne^b)'(Ne^b) (R2 on T).
C = NaN(1, size(t, 2));  b = C;  R2 = C;
for m = 1:size(t, 2)
    ok = isfinite(t(:, m)) & t(:, m) > 0;
    if nnz(ok) < 2, continue; end
    if isempty(bFixed)
        A = [log(Ne(ok)), ones(nnz(ok), 1)];  y = log(t(ok, m));
        q = A \ y;  b(m) = q(1);  C(m) = exp(q(2));  yh = A*q;
    else
        g = Ne(ok).^bFixed;  y = t(ok, m);
        b(m) = bFixed;  C(m) = (g'*y)/(g'*g);  yh = C(m)*g;
    end
    R2(m) = 1 - sum((y - yh).^2)/max(sum((y - mean(y)).^2), realmin);
end
end

function drawFit(Ne, labels, t, C, b, isLog, ttl, file)
colors  = [0.0000 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.4660 0.6740 0.1880];
markers = {'o', 's', '^'};
fig = figure('Visible', 'off', 'Color', 'white');
ax = axes('Parent', fig);  hold(ax, 'on');
for m = 1:numel(labels)
    ok = isfinite(t(:, m)) & t(:, m) > 0;
    if ~any(ok), continue; end
    plot(ax, Ne(ok), t(ok, m), markers{m}, 'MarkerSize', 8, 'LineWidth', 1.5, 'MarkerFaceColor', colors(m, :), ...
        'MarkerEdgeColor', colors(m, :), 'LineStyle', 'none', 'DisplayName', sprintf('%s (data)', labels{m}));
    if isfinite(b(m))
        NeFine = linspace(min(Ne(ok)), max(Ne(ok)), 100);
        plot(ax, NeFine, C(m)*NeFine.^b(m), '-', 'Color', colors(m, :), 'LineWidth', 2, ...
            'DisplayName', sprintf('%s fit: C = %s, exp = %.2f', labels{m}, sciLabel(C(m)), b(m)));
    end
end
if isLog
    set(ax, 'XScale', 'log', 'YScale', 'log');
    decadeTickLabels(ax);
end
xlabel(ax, 'Number of elements N_e', 'FontSize', 12);
ylabel(ax, 'Stage time T = Time 1 + Time 2 (s)', 'FontSize', 12);
title(ax, ttl, 'Interpreter', 'tex', 'FontSize', 12);
grid(ax, 'on');  box(ax, 'on');
legend(ax, 'Location', 'best', 'FontSize', 9);
exportgraphics(fig, file, 'Resolution', 180, 'BackgroundColor', 'white');
close(fig);
end

function s = sciLabel(v)
% Mantissa x 10^exponent with a true minus sign (U+2212), e.g. 3.13 x 10^-2.
e = floor(log10(abs(v)));  m = v/10^e;
if abs(round(m, 2)) >= 10, m = m/10; e = e + 1; end
s = sprintf('%.2f \\times 10^{%s}', m, strrep(sprintf('%d', e), '-', char(8722)));
end

function decadeTickLabels(ax)
% Decade tick labels of a log axis with a true minus sign (U+2212) in negative exponents.
drawnow;
for axn = 'XY'
    tk = get(ax, [axn 'Tick']);
    lab = arrayfun(@(v) sprintf('10^{%s}', strrep(sprintf('%d', round(log10(v))), '-', char(8722))), ...
        tk, 'UniformOutput', false);
    set(ax, [axn 'Tick'], tk, [axn 'TickLabel'], lab);
end
end
