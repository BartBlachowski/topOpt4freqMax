function run_all(quick)
%RUN_ALL  Reproduce every table and figure of the paper, section by section.
%
%   run_all(true)    quick check of every script on coarse meshes (about 30 min)
%   run_all          full reproduction.  About 11 h single-threaded: the Du-Olhoff runs
%                    of Sections 4.1 (3 h), 4.1 matched settings (2 h) and 4.6 (4 h)
%                    dominate.  Results go to results/<script name>/.
%
%   Each script can also be run on its own; README.md lists what each one reproduces.
if nargin < 1, quick = false; end
run(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'setup_paths.m'));
steps = {
    'Section 2.2: Figures 1-4 (steps of the method)',                 @() sec2_2_method_steps()
    'Section 2.3: Table 1 (compliance and fundamental frequency)',    @() sec2_3_spectral_check()
    'Section 4.1: Table 2, Figures 5-8 (benchmark)',                  @() sec4_1_ss_beam_benchmark(quick)
    'Section 4.1: Tables 3-4 (matched settings)',                     @() sec4_1_matched_settings(quick)
    'Section 4.1: Figure 9 (frequency histories)',                    @() sec4_1_frequency_histories()
    'Section 4.2: Table 6, Figures 10-11 (clamped beam)',             @() sec4_2_clamped_beam(quick)
    'Section 4.3: Table 7, Figure 12 (building)',                     @() sec4_3_building(quick)
    'Section 4.4: Table 8 (load sensitivity)',                        @() sec4_4_load_sensitivity(quick)
    'Section 4.5: Table 9, Figures 13-14 (direct optimization)',      @() sec4_5_direct_comparison(quick)
    'Section 4.6: Table 10, Figure 15 (mesh convergence)',            @() sec4_6_mesh_convergence(quick)
    'Section 4.7: Table 11, Figure 16 (concentrated mass)',           @() sec4_7_concentrated_mass(quick)
    'Appendix A: selection of structural modes',                      @() check_mode_selection(quick)
    'Appendix B: Du-Olhoff implementation against Du & Olhoff (2007)', @() check_du_olhoff_reference()
    'Appendix B: finite-difference check of the complete derivative', @() check_full_derivative_fd()
    'Section 4.2: sign invariance of the two-load objective',         @() check_sign_invariance()};
if ~quick
    steps(end+1, :) = {'Section 4.1: Table 5 (stopping tolerance 1e-3)', @() sec4_1_tolerance()};
    steps(end+1, :) = {'Sections 4.2-4.3: distribution of phi_2^(0) over the modes', @() check_phi2_tracking()};
end
for k = 1:size(steps, 1)
    fprintf('\n===== %s =====\n', steps{k,1});
    t = tic;  steps{k,2}();  fprintf('(%.0f s)\n', toc(t));
end
end
