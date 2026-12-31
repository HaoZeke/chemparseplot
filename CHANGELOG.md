# Changelog

<!-- towncrier release notes start -->

## [1.21.0](https://github.com/HaoZeke/chemparseplot/tree/v1.21.0) - 2026-12-31

### Added

- Draw the path of a spectral instanton orbit for a journal. `plot.spectral_instanton.plot_orbit_figure` shows the atoms along the orbit, the bond that breaks and the bond that forms, and the energy. `plot_orbit_path` and `plot_orbit_distances` draw the first two panels on axes of your own.

### Changed

- Require `rgsafemath` 0.25.0 or newer, export certified exponential, logarithm, sigmoid, and reproducible-sum helpers through `chemparseplot._numerics`, and route free-energy surface, landscape, metadynamics, force-check, ring, and instanton numerics through those helpers.
- `chemparseplot.api.suite_pins` calls `rgpycrumbs.api.suite_pins`.
  A missing rgpycrumbs install returns an empty dict and stays silent.
  No `rgpycrumbs.api` module warns that release 1.11.0 is required.
  No callable `suite_pins` warns the same way.
  Both of those warnings return an empty dict.
  An import error while loading `rgpycrumbs.api` warns with that error.
  That warning also returns an empty dict.
  On rgpycrumbs 1.10.10 a project file pinned numpy to 1.26.4.
  That file also pinned scipy to 1.11.4.
  `RGPKGS_LOCK_PINS` was `{"numpy": "2.0.0"}`.
  The old call returned `{"numpy": "1.26.4", "scipy": "1.11.4"}`.
  The same inputs now return `{}`.
  On 1.10.10 the environment pin alone returned `{"numpy": "2.0.0"}`.
  That call now returns `{}`.

### Fixed

- Interactive figures on the documentation site now link back to the manual
  and include its reading controls, usage figures and citation links.
  The standalone figure files still work offline.
- Links to the manual show the same figure in Twitter cards and Open Graph previews.
- The edit link on each manual page opens its Org source. Generated reference pages without an Org chapter omit the link. A missing page returns HTTP 404 and lists links to the manual.
- Options such as `columns="onehalf"` show as code in the manual instead of falling apart at the second equals sign.

## [1.20.0](https://github.com/HaoZeke/chemparseplot/tree/v1.20.0) - 2026-12-23

### Removed

- `chemparseplot.plot.render.kabsch`. Only the structure strips called it, and they applied its rotation the wrong way round. They now use the rigid fit of the other path plots.

### Added

- Compute distances, angles and dot products where the compiled `rgsafemath` module does not load. NumPy versions of its functions then take over. They meet the same rounding bounds and return the same special values.
- Keep a spectral instanton orbit in one CON file. `parse.spectral_instanton.write_orbit` and `read_orbit` store the measured energies and forces of each node with its imaginary time, the temperature, the energy zero, the coefficient convention, the residual and the size of the fluctuation grid. An unfinished trial lists the nodes it lacks. The [format](https://chemparseplot.rgoswami.me/reference/spectral_orbit.html) has a version number.
- `load_dimer_trajectory` reads the mode that eOn writes after every iteration (`mode_NNN.dat`) into `DimerTrajectoryData.iteration_modes`, and `plot_dimer_mode_evolution` takes their `iterations` and a `label`. A mode of zero length leaves a gap in that plot; it was drawn as perpendicular to the final mode.

### Changed

- Require rgsafemath 0.10.1. In version 0.9.0 angles below about 1e-154 radians lose digits, and at 1e-162 they become zero.
- The `neb` and `test` extras ask for `readcon` 0.25 or newer. The `readcon-db` release they name already needed it, so no installation changes.

### Fixed

- A geometry without recorded forces reads as NaN instead of zero force in band records, stored evaluations and HDF5 bands. A profile through such a band follows the energies and has no flat spots at the missing images. A landscape whose evaluations lack a gradient fits the energies alone, and its legend says so. `write_observation_archive` leaves such rows out.
- A step size, convergence measure, eigenvalue, torque, angle or number of rotations that the frames of a minimization or saddle search do not record is missing in the table instead of zero, and a recorded one is kept when another is absent. The energy profile leaves out the eigenvalue panel when no eigenvalue is recorded, and `plot_single_ended_convergence` raises when there is nothing to draw.
- All CON readers return energies in eV and forces in eV/Å, whatever units the file declares. `frames_to_table`, `read_band`, `read_observations` and the `parallel_force` stamps of NEB frames kept the stored numbers or ignored a declared force unit, although the plots label them in eV and eV/Å. `frame_forces_ev_angstrom` gives the forces of one frame.
- Readers of CON frames follow the declared units of masses and forces. `read_oracle_batch` labelled every mass as amu, and force tables ignored `units.force`. Orbit and Arrhenius plots now refuse data that contradict their axes: imaginary times out of order or outside one period, values that are not finite, and quantities of another dimension.
- Readers of bands, observation archives and spectral orbits keep the orientation of a cell that the CON file stores as `lattice_vectors`, and follow the length unit the file declares. They built the cell from its lengths and angles, which turned it against the atoms. `write_band_con` now stores the vectors too. `frame_cell_angstrom` gives the cell of one frame.
- Structure renders of a path fit every frame to the first one. They applied the inverse rotation, so a frame stored in another orientation was turned further away, and the wrong hydrogen could be marked as the one that transfers. All rigid fits now share one function.
- The curves of `plot_mep_profile_grid` have the slopes of the measured forces. The horizontal axis is a fraction of the path, but the slopes were taken per angstrom, so a path of 4 Å was drawn four times too flat at its images. The two end images were always drawn flat.
- The step sizes, energies, forces and eigenvalues stamped on the frames of a minimization or saddle search are read in eV and angstrom from files that declare other units, as the plots of these searches label them.
- The trajectories of a Gaussian process dimer close the HDF5 record and the trajectory file when a step fails, and `create_nwchem_trajectory` no longer leaves an empty trajectory behind when `NWCHEM_COMMAND` is not set.
- `EONSaddleStatus` names the four newer codes of eOn: a dimer that lost its mode, a dimer that returned to its best point, an ARTn error, and a climb that reached a known saddle. They were reported as `UNKNOWN`.
- `extract_energy_data` refuses an ORCA surface table with a row that it cannot read, such as one with `nan`. It returned the rows above that one as if they were the whole scan. A table over two scanned coordinates is refused as well; its three columns were read as pairs, which gave wrong distances and energies.
- `load_dimer_trajectory` refuses a `mode.dat` that does not hold one row for each atom. A file of another structure was accepted as long as its number of values was divisible by three.
- `min_e_result` reads the energy of a minimization from eOn 2.13 and later. These clients write the number of the final status, and the reader looked for its name, so every successful run gave `None`. It also reads energies in exponent form and refuses a table without a status or an energy. One reader of `results.dat` now serves minimizations, saddle searches and old bands.
- `parse_orca_ir_spectrum` reads the infrared table of ORCA 6, which has a line of units under its column titles. The reader stopped at that line and returned an empty list. A row that starts with a mode number but cannot be read is an error now instead of the end of the table.
- `read_observations` returns the evaluations that `n_rows` counts from two-dimensional arrays too, and reads gradients that were not stored as NaN. Arrays with too few rows, partial atoms and missing fields are refused with the name of the group. A search whose stored evaluations cannot be read raises instead of being drawn as one without evaluations. Atomic numbers that do not fit the atoms of a CON band or an observation archive are refused.
- `write_atoms_as_con` refuses a list of energies whose length differs from the number of structures. A shorter list left the last frames without an energy, and the rest of a longer one was dropped.


## [1.19.0](https://github.com/HaoZeke/chemparseplot/tree/v1.19.0) - 2026-12-20

### Added

- Draw a light and a dark figure from the same measurements with `chemparseplot.plot.theme.save_web_pair`. For a single reaction map, pass `theme="ruhi-dark"` to use a dark background. The energy scale and the colours of the contours carry the same meaning in both views.
- The interactive viewer follows the display setting. Changing it keeps the selected image and the orientation of the molecule.

### Fixed

- Convert each total energy to eV once when reading a trajectory. Check the number of images and their forces against the band metadata in EON and HDF5 files.
- Leave gaps for missing measurements in cost comparisons and partial geometry scans. Diagnose empty profiles and inconsistent inputs to the structure strip.

### Documentation

- The [figure guide](https://chemparseplot.rgoswami.me/howto/create_neb_figures.html) plots a barrier of 0.42 eV and shows how to embed the two PNG files in a web page. The Landfold example reads the full occupancy grid and its projected reference structures.

## [1.18.3](https://github.com/HaoZeke/chemparseplot/tree/v1.18.3) - 2026-12-19

### Fixed

- Break distance ties on regular grids using row and column offsets weighted by the physical bin widths. The sampler uses the scaled norm from rgsafemath. Rounding the LJ38 coordinates for CSV preserves the same 300 training cells as the native Python result.
- Extend fitted Landfold maps to include the projected reference structures. The coordinates affect the plotting limits. The fit, its residuals and the distances to measured sites still use the observations alone.
- Mark individual structures by name and put the key for grouped markers below the axes. The labels on the variance contours take reference positions into account.

### Documentation

- Place the FCC and icosahedral minima on the [LJ38 occupancy map](https://chemparseplot.rgoswami.me/reference/plotting_api.html). The example uses the same coordinates for the figure and the returned numerical grid.

## [1.18.2](https://github.com/HaoZeke/chemparseplot/tree/v1.18.2) - 2026-12-19

### Fixed

- Keep the requested resolution in labelled molecular panels. The [structure rendering guide](https://chemparseplot.rgoswami.me/reference/structure_render.html) checks the printed width of a PNG. Both XYZRender and Solvis support the example.
- Preserve small displacements and large force magnitudes when reading bands, selecting Sella frames and computing ORCA distances. The coordinate map, bond annotations and interactive viewer use the same scaled lengths.
- Compute distances in blocks with the native row norm in rgsafemath. A descriptor search can find nearest neighbours without allocating a tensor for every pair of environments.

### Documentation

- Follow all 390 evaluations in the [readcon database](https://chemparseplot.rgoswami.me/howto/parse_eon_neb.html). The [figure guide](https://chemparseplot.rgoswami.me/howto/create_neb_figures.html) shows the complete fitted surface, the uncertainty contours and the structures at the two endpoints and the highest image. The Diels–Alder example compares the two forming C–C distances in a common view.
- Carry the input digest from the native Lennard-Jones cluster calculation into the [Landfold free energy plot](https://chemparseplot.rgoswami.me/howto/create_landfold_fes.html).

## [1.18.1](https://github.com/HaoZeke/chemparseplot/tree/v1.18.1) - 2026-12-19

### Fixed

- Restore the four imports used by the [OTGPD](https://github.com/TheochemUI/otgpd_repro) and [GPR and Sella](https://github.com/TheochemUI/gpr_sella_repro) calculations. The wrappers call the current rgpycrumbs routines for fragment analysis, IRA matching and spline interpolation. They preserve all five fragment results, the strict Hausdorff cutoff and the 100-point spline default.
- The `compute` extra installs ASE, SciPy and a version of rgpycrumbs that applies the IRA rotation to row vectors. The analysis modules load these dependencies on the first calculation. For the spline in a plotting script, use `chemparseplot[plot,compute]`. The [installation guide](https://chemparseplot.rgoswami.me/howto/install.html) maps each archived import to its current equivalent.
- Keep one permalink for each table and equation. The manual includes a searchable bibliography, reader controls and the five-site viewer. Citation links and tables also survive export to plain text.

## [1.18.0](https://github.com/HaoZeke/chemparseplot/tree/v1.18.0) - 2026-12-19

### Added

- Compare three geometries from one readcon-db band on the [NEB profile](https://chemparseplot.rgoswami.me/howto/create_neb_figures.html). The manual links to the searchable bibliography, usage counts and reading controls.
- Structure strips can share one length scale across structures (`uniform_scale`), take one face-on view for the whole strip (`rotation="principal"`, from `principal_view_rotation`), colour each label, and set the first line of a label in a different weight from the rest.
- Use [rgsafemath](https://rgsafemath.rgoswami.me/) for path lengths, per-atom distances, normalised basin coordinates and HDF5 cell angles. The norms remain usable when squaring a coordinate would overflow or underflow.

### Changed

- Read eOn saddle-search settings through rgconf and handle each supported estimator. Validate non-saddle records and unit conversions at the parser boundary.

### Fixed

- ChemGP comparisons expose `trace.force_steps` alongside `trace.forces`. Sparse records keep their optimizer step, including a measured zero. Energy traces retain gaps where a measurement is missing.
- Install rgconf with the NEB extra so the ethane saddle tutorial can run from its declared dependencies.
- Keep force directions and path projections consistent between GPRidge and ML-NEB. Use the same distance convention for a stitched eOn path and the band read from a trajectory.
- Read a free molecule from a GPRidge HDF5 band and its CON sidecar even when the three box lengths are zero. Preserve atom order and mark the exported frames as nonperiodic.
- Read the movie output settings in archived eOn saddle searches with older rgconf schemas. A misspelt setting or invalid estimator still raises a configuration error.


## [1.17.2](https://github.com/HaoZeke/chemparseplot/tree/v1.17.2) - 2026-12-17

### Added

- Support all seven `rgmin` relaxation solvers (including `rlbfgs_morse_manifold`, `lbfgs_morse_precon`, and `rlbfgs_rigid`) with `.1f` median labels for half-integer medians and paired dual Morse/SOAP manifold scatter overlays in `plot_relaxation_comparison`.

## [1.17.1](https://github.com/HaoZeke/chemparseplot/tree/v1.17.1) - 2026-12-17

### Fixed

- Derive the spectral pullback SE effective-rank legend label, dynamic dd64 y-axis lower bound, and zero-jitter `rgsafemath::dd64` residual annotation directly from benchmark CSV tables in `plot_spectral_kernel_bench` rather than hardcoding Claisen numbers.

## [1.17.0](https://github.com/HaoZeke/chemparseplot/tree/v1.17.0) - 2026-12-16

### Added

- Add the `NATURE` (`nature`) journal figure preset and aliases (`natcompsci`, `natchem`, `natphys`, `natcomm`) with Nature Portfolio column widths, typography sizes, and unparenthesized panel labels.
- Add `chemparseplot.parse.descriptor` for native `readcon` and `readcon-db` reaction band loading (`BandRecord`, `load_band_frames`, `load_band_record`, `iter_corpus_bands`, `pack_con_directory_to_corpus`, `resolve_corpus_or_con`) and benchmark table loading (`read_benchmark_table`).
- Add `chemparseplot.plot.descriptor` with publication-ready figure functions for descriptor scaling, pullback Tikhonov conditioning, paired NEB costs, Hermite MEP grids, reaction bonding atlases, Dolan-More performance profiles, dual gradient-Matern reaction landscapes, band ablations, sparse Jacobian scaling, multi-tier search cost ladders, manifold relaxation comparisons, multi-saddle discovery, and spectral pullback kernel benchmarks.

## [1.16.0](https://github.com/HaoZeke/chemparseplot/tree/v1.16.0) - 2026-12-13

[Follow a five-site rearrangement](https://chemparseplot.rgoswami.me/tutorials/neb-corpus)
from the calculation to a printable map, or [explore a Grignard addition](https://chemparseplot.rgoswami.me/grignard.html)
and compare the 20 measured energies with the field fitted to 4,120 observations.
[Generate both views from one fit](https://chemparseplot.rgoswami.me/tutorials/neb-corpus#keep-the-data-behind-the-figure)
to keep the underlying data with the published figures.

### Added

- Export a plan, relief, interactive viewer, arrays and bibliography with `write_neb_atlas`. Check file hashes in `manifest.json`.
- Copy the software citation and export method records through OokCite on the [features page](https://chemparseplot.rgoswami.me/features#cite-the-figure-and-the-method).
- Track contacts by atom identifier and count primitive rings at each image using the d-SEAMS band interface.
- Figures and analyses report the methods used, including the MethodsX paper for RMSD maps. Export the references with `chemparseplot.citation_bibtex()`.
- Export a portable HTML explorer for a 2D NEB map. Select a measured image from its profile, rotate its structure and inspect contacts and primitive rings. The optional height view shares the same energy reference.
- Read stamped NEB paths from memory or a readcon-db job corpus. The band and bead indices order the records. Atom identifiers keep coordinates and forces together across species order changes. The same frames can be stored in a new corpus.
- Discover the eOn job corpus with `find_job_corpus` and select trajectories by their numeric IDs.
- Recover the numbered paths in the MethodsX archive with `read_legacy_neb_history`. Verify bead numbers and preserve the matching energy reference for each run.
- Check the loss of information when a plateau is clipped, and the distinction between clipping and excluding high observations, with the Lean examples in `proofs/lean`.
- Compare molecular structures and bonds in vector figures. Draw paired solver costs, energy profiles and force counts on the same set of reactions.
- Draw Landfold bins with their original masks and area-weighted marginal probabilities using the plotting extra. Save as PNG, SVG or PDF without a surface fit.
- Inspect inverse multiquadric fits with `imq_gram`, `solve_representer` and `training_residual`. Select representative sites with `farthest_indices`.
- Inspect the fitted grid, distance to data and residuals with `plot_energy(..., return_surface=True)` or `plot_fes(..., return_surface=True)`. Fix kernel parameters through `SurfaceFitConfig`. The Diels-Alder example compares four interpolation methods on held-out energies.
- Install `chemparseplot[compute]` to use the rgpycrumbs integration.
Optional structure renderers and IRA alignment use the public dependency resolver and respect the caller's installation settings.
- Load measured energies with `load_energy_table` or construct an energy representation with `from_path_forces`. Provide cumulative distances to preserve signed work when projecting a path into two coordinates.
- Map an order parameter from coordination descriptors to a Landfold projection with `basin_coordinate` and `from_descriptor_cloud`. This field distinguishes the two reference basins.
- Read `landfold.fes.v1` and `landfold fes --csv` output. `plot_fes` can display the grid or fit a surface to observations using the same kernels as the NEB plotter.
- Read indexed spectral-instanton oracle batches with readcon and plot energies on the imaginary-time orbit grid.
- Read native gprn bands and select optimizer snapshots by numeric outer iteration. Validate energies, Cartesian dimensions and gradients without assigning missing elements.
- Read the activation energy and timing from eOn saddle result tables that contain both endpoint energies.
An unavailable force is NaN.
- Render unbonded clusters from Cartesian positions with an orthographic sphere renderer. A fixed view width keeps frames at the same scale without a display server.
- Reproduce a gold diffusion barrier, a seven-image ORCA profile and a leave-one-out comparison on a Diels–Alder path. The manual fetches each figure by dataset revision and verifies its SHA-256 digest. The film includes chapter links and individual plates.

### Changed

- Extend Gaussian process maps over the whole grid and draw relative variance contours. Fading is opt-in. The planar and height views share the same fitted field and energy zero.
- Density fits use the occupied bins of the original histogram. `fmax` excludes high values from a fit and leaves the observations below the cutoff unchanged.
- Missing trajectory energies raise an error. Missing interior forces stay unknown and a profile without slopes uses shape-preserving cubic interpolation. Request `missing_energy="zero"` or `missing_forces="zero"` for explicit zero imputation. Energy axes also accept Hartree.

### Fixed

- Estimate parallel forces at uneven path samples with a local quadratic in arc length. Projected tangents use the same segment lengths. Endpoints use one-sided slopes.
- Keep the same periodic image for each atom when removing the mean displacement and differentiating the endpoint distances. Rigid translation has zero derivative even when displacements straddle half the cell.
- Keep the same viewing direction across a diatomic strip so the image records which end moves.
- Map indexed bands from the published NEB dependencies. The optional readcon-ops backend and the NumPy and ASE path both preserve handedness and open slab axes.
- Share one display across headless molecular renders. Xvfb selects an available display atomically and exits with the Python process.
- Keep relative variance contours finite where they intersect the edge of the interpolation grid. Viewers retain both endpoints of each curve.
- Project observation gradients in their own Cartesian frames. Periodic overlays use the cell of the band when the XYZ reference has no periodic metadata.
- CON trajectories retain atom order and typed image indices.
Reading selected corpus frames preserves their energy, units, forces and atom IDs.
Translating a frame copies its per-atom sections without mutating the source.
- Carry the fitted Matérn or inverse multiquadric length into grid prediction.
IDW requests check that the installed surface library exposes the interpolator.
- Choose a corpus reader with a compatible CON writer so version-four records
retain their atom IDs, forces and units through a database round trip.
- Direct line labels, atom labels and separate structure captions use rendered text bounds to clear nearby marks across fonts and output resolutions.
- Estimate slopes per unit path length for single-ended searches with uneven steps.
With incomplete gradient observations the landscape fits the measured energies.
- Keep tangent estimates within each optimisation step. Supply measured path
lengths to `from_path_forces` to preserve the derivative along a compressed path.
- Landfold grids use coordinate pairs to align free energy and density even when rows are shuffled.
The loader rejects duplicate bins and headers and records the original thermal scale when overridden.
The potential energy reader identifies occupancy grids and points readers to `load_fes_csv`.
- ORCA `.interp` profiles convert measured energies from Hartree to eV exactly once. The last image table sets both barriers. Truncated and non-finite measurements raise an error and convergence stays unknown when the file gives no evidence.
- QMCPACK plots restore the caller's Matplotlib style and leave numerical command output free of theme setup messages.
Use `with publication_style():` to apply the same isolation to custom plots.
- Read bond scans in angstrom and angular scans in degrees when the ORCA table identifies the coordinate. Headerless bond tables default to Bohr and accept a coordinate unit override.
- Reconstruct PLUMED hills in bounded blocks, preserving the axis order and periodic images for non-square coordinate domains.
- Ring reports and tracked trajectories accept the public pydseams primitive ring interface and retain incremental updates on versions that expose a ring updater.
- The ORCA interface reads the property table independently of orbital files, converts Cartesian gradients into forces in eV/Å and preserves the sign of the work along a path. Missing gradients remain absent.
- Use a common colour scale for fitted landscapes, path markers and their colour bar.
Label contours by the same relative variance used for fading.
Find nearby observations without a grid-by-sample distance tensor.
- ``plot_landscape_surface`` keeps the length-scale hint when hyperparameter
optimization returns a missing or non-finite ``ls`` (sketch-map FES planes
were predicting all-NaN grids).


## [1.15.0](https://github.com/HaoZeke/chemparseplot/tree/v1.15.0) - 2026-12-03

### Added

- Read ORCA formatted Hessians with `read_orca_hessian`, including isotope masses and Cartesian normal modes.
- Plot search and rate evaluation costs with `plot_evaluation_costs`. Use `render_path_ensemble` and `add_image_inset` to overlay molecular paths on the rate figure.
- Plot logarithmic rate measurements and calculated curves on an inverse-temperature axis.
- `chemparseplot.parse.qmcpack` reads QMCPACK output. `read_timers` takes the stack timer profile of standard output or the `<timing>` section of `info.xml` and returns a tree with inclusive seconds, exclusive seconds and calls per node; `diff_timers` matches two trees by path and compares inclusive time. `parse_scalar_dat` and `parse_dmc_dat` return the columns of `scalar.dat` and `dmc.dat` as arrays, with pint quantities in hartree on request. `reblock` gives the mean of a correlated series, its error by Flyvbjerg-Petersen blocking and the autocorrelation time. `read_run_records` reads JSON-lines run records, and `scaling_series` and `timer_series` reduce their repeats to strong or weak scaling and to timer seconds against walker count.
- `chemparseplot.parse.trajectory.band_h5` reads gpridge NEB bands. `read_band` takes `band.con`, its corpus `band.con.corpus`, ChemGP HDF5 files, gpridge `--full-h5` output (schema `neb-band/1`) and `band.h5` files of older gpridge runs, and returns positions, energies, forces, atomic numbers, cell, the fixed-atom mask and the run summary (`neb_summary` on the first frame). `read_observations` takes an observation archive (`obs-archive`) or an HDF5 `/training`. `band_frames`, `observation_frames`, `write_band_con` and `write_observation_archive` write readcon frames, CON files and archives, and `convert_layout` writes one HDF5 layout from another. `band.con` files of older gprn runs, which hold gradients in the forces section, read back as forces.
`chemparseplot.parse.eon.con_io` gains `read_corpus_trajectory`, `read_observation_rows`, `observation_archive_writer` and `read_observation_frame`.
`load_trajectory` reads a CON file or a readcon-db corpus through readcon, with energies and forces.
- `chemparseplot.plot.palette.assign_element_colors` gives each element one colour of a small palette.
The anchors are hydrogen, carbon, nitrogen and oxygen, the atoms of the Corey and Pauling models.
They take the colours one to one, by the pairing closest in CIEDE2000 to their usual colours.
Every other element takes the colour of the anchor nearest it in usual colour.
`render_structure` colours atoms this way by default.
`chemparseplot.plot.render.ELEMENT_COLORS` maps the 109 elements of the Jmol table in ASE to the four Ruhi colours other than coral.
- `chemparseplot.plot.qmcpack` draws QMCPACK runs: `plot_timer_icicle` (one timer tree), `plot_timer_diff` (two runs matched by path on inclusive time), `plot_energy_trace` (trace, equilibration cut, block means and the blocking plateau), `plot_population` (walkers and trial energy against step), `plot_scaling_panels` (speedup and efficiency with bars from repeats), `plot_timestep_extrapolation` (energy against time step with a caller's fit band and proposed points) and `plot_timers_by_walkers` (one panel per timer against walker count).
- `plot_landscape_surface` can hide the dashed variance contours and fade cells far from the observations.
`show_variance_contours` defaults to true, and `fade_distance_above` defaults to no distance fade.
`plot_reduced_landscape` takes the same contour switch, plus `fade_distance` and `show_legend`.
`show_legend` defaults to true.
`plot_structure_strip` takes `label_fontsize` and `label_padding_px`.
`label_padding_px` is the caption inset from the bottom of the row, and a separate caption axis ignores it.
- `render_structure` draws a Lennard-Jones cluster with solvis.
A cell, an instanton, or a nudged elastic band uses xyzrender.
A caption is set from 7 pt down to 5 pt, the range Nature gives for figure text.
A label that does not fit at 5 pt ends in an ellipsis.
An xyzrender panel must be wider than twice the xyzrender padding, 40 px.
Element body colours come from the Ruhi palette, or from an explicit map.
Every atom is outlined in the theme ink.
The solvis extra installs solvis-tools.
The test extra installs that stack, including pyvista and vtk.

### Changed

- The readers in `chemparseplot.parse.trajectory.hdf5` take gpridge `--full-h5` output and `band.h5` files of older gpridge runs, and name the readcon files for a `band.h5` that holds only the GP trace. `load_neb_result`, `result_to_atoms_list` and `history_to_landscape_df` take `atomic_numbers` and `cell`. `observations_to_landscape_df` and `history_to_landscape_df(..., observations=True)` add oracle evaluations to a landscape surface.
The gpr_optim campaign reader takes a cell's band from `band.con` and its training set from `obs-archive/training`, and falls back to `band.h5` for older runs.
- `PlotTheme.caption_font` sets the structure caption face.
The default is Atkinson Hyperlegible, the ruhi face.
A theme built without the field keeps that default.
A face that is not installed logs a warning, and the caption uses sans-serif.

### Fixed

- A cluster render starts Xvfb when the process has no display.
The VTK wheel draws through GLX.
Without a display, EGL, or OSMesa, the screenshot segfaulted.
- The version file now lives at `chemparseplot/_version.py`, so the wheel no longer installs a top-level `_version.py`.
rgpycrumbs installs one there too, and uninstalling either package deleted the file of the other.
`chemparseplot.__version__` now reports the installed version.

### Miscellaneous

- CI fails when `pixi.toml` sets a version field.
CI also fails when the newest `CHANGELOG.md` heading differs from the git tag that hatch-vcs reads.
A heading that does not parse, such as one with an empty version, fails as well.
Each linked heading must point at its own `vX.Y.Z` tag, and that tag must exist.
The new `scripts/check_version.py` script runs these checks.
The stale `tbump.toml` no longer exists, and the release headings link to the `v`-prefixed tags.
The 1.4.0 heading has no link, since no `v1.4.0` tag exists.
A `release: vX.Y.Z` commit passes only when that version is above the latest tag.
The release recipe takes that version from `cog bump --dry-run --auto` instead of a fixed 1.7.1.
The recipe stops before towncrier when cog fails or prints anything other than `vX.Y.Z`.
It passes `--frozen` to `uv sync` and `uv run`, so `uv.lock` stays as committed.
- The release recipe stages `CHANGELOG.md` and the fragments that towncrier removed.
It no longer runs `git add` on the fragment folder after towncrier deletes it, which failed with `fatal: pathspec`.


## [1.14.1](https://github.com/HaoZeke/chemparseplot/tree/v1.14.1) - 2026-11-08

### Added

- `llms-full.txt` at the repository root has the manual in one Markdown file, the pages in the order of the site's navigation, converted from the Org and MyST sources by `python scripts/llms/build_llms.py` (settings in `scripts/llms/llms.toml`).
Its header names what it leaves out: the API reference, and any page listed under `full_exclude`.
`--check` exits 1 while the file is stale, and 2 when the site map `doc/source/llms.txt` links a page that does not exist.
- `skills/` has three task guides, each a `SKILL.md` with scripts that check what it says against the code.
`chemparseplot-orca-scan` reads a relaxed surface scan from the quantum chemistry program (ORCA) and plots it.
It shows that the distances `extract_energy_data` labels bohr are in ångström.
`chemparseplot-add-parser` covers adding a parser with its tests, fragment and docs pages.
`chemparseplot-docs` finds the source of a page of the manual and covers the docs build.
`python scripts/skills/run_skills.py` checks every guide and runs its examples.

### Fixed

- Journal figures set `image.cmap` to `ruhi_diverging`.
`plot_landscape_surface`, `plot_optimization_landscape`, `render_single_ended_landscape`, `plot_mmf_peaks_overlay` and `plot_surface_contour` default to that map, and the ChemGP energy surfaces use it.
`ruhi_seq` stays registered for the light-to-dark series.
- The Ruhi theme's profile and landscape colour maps are `ruhi_diverging` again: teal `#004D40`, sky `#1E88E5`, magenta `#D81B60`, coral `#FF655D`, sunshine `#F1DB4B`.
`ruhi_seq` stays registered.
- The manual index lists the how-to that draws surrogate-assisted searches.

### Miscellaneous

- The `Skills` workflow (`.github/workflows/ci_skills.yml`) fails when `llms-full.txt` is stale or `doc/source/llms.txt` links a page that does not exist, runs the generator's tests, and runs the examples and scripts of every guide under `skills/`.
- `AGENTS.md` lists the install, test, lint and documentation commands, and the common tasks with the guide for each.
It also lists the pitfalls.
Among them, `extract_energy_data` labels scan distances bohr that the quantum chemistry program (ORCA) printed in ångström.
`uv.lock` is out of date, and the docs export needs Emacs 30 and an ox-rst that the same Emacs compiled.
One pitfall lists the documentation pages that disagree with the code.
- The release extra checks packages with twine 7, which accepts Metadata-Version 2.5.
- The release steps run the Emacs 30 export that writes `doc/source/index.rst` before Sphinx.


## [1.14.0](https://github.com/HaoZeke/chemparseplot/tree/v1.14.0) - 2026-11-04

### Added

- A tutorial runs a small nudged elastic band with ASE and draws its energy profile for two journals.
A how-to covers journal figures, and the FAQ says how to keep a figure one column wide.
An explanation traces each size, line width and colour of the journal style to its source.
The reference gains entries for the journal, palette and ChemGP surface modules.
- `chemparseplot.plot.journal` sizes and styles figures for five journals.
The `acs` preset covers the Journal of Chemical Theory and Computation and the Journal of Chemical Information and Modeling.
`elsevier` covers Computer Physics Communications and `rsc` Physical Chemistry Chemical Physics.
`aip` covers The Journal of Chemical Physics.
`journal_figure` makes a figure of the exact single- or double-column width.
Its panels are half again as wide as they are tall unless the data give them a shape.
Text is set at the body, `\small` and `\footnotesize` sizes of each journal's two-column page, in the theme's face.
For `ruhi` that face is Atkinson Hyperlegible, and the faces the journal names stand in where it is not installed.
Line widths, tick lengths, gaps and marker sizes follow from the text size.
They follow the lettering standard ISO 3098-1 and the line standard ISO 128-2 of the International Organization for Standardization (ISO).
`series_style` pairs each series' Ruhi colour with a line type from `LINE_TYPES`, where the ISO 128-2 types with one kind of mark come before those with two.
`label_panels` letters the panels, and `label_lines` and `label_hline` label lines at their ends.
`smart_legend` places a legend where it covers no data.
`sci_axis` writes numbers from 0.1 to 1000 plain.
`relative_error` and `log_error_axis` put relative errors on log scales.
`save_figure` writes PDF, SVG and raster files at the exact figure size, with TrueType fonts embedded and no timestamps.
`setup_publication_theme` takes `journal` to apply the same style.
- `chemparseplot.plot.palette` defines the Ruhi colours and the checks behind their use.
`palette_report` gives each colour's contrast on the background by the Web Content Accessibility Guidelines 2.1.
It gives the smallest CIEDE2000 difference between any two colours for normal vision and three simulated deficiencies.
The simulation follows Machado and co-workers, and the Okabe-Ito palette is the reference.
`colormap_report` gives the CIELAB lightness profile of a colour map.
`ruhi_seq` is a perceptually ordered map whose lightness is monotone for every vision type.
`ruhi_div` is monotone on each side of its light grey centre.
- `plot_neb_profile` draws the energy profile of a nudged elastic band in the journal style.
The curve is a cubic Hermite interpolant whose slopes are minus the forces along the path.
It is sampled once per output pixel.
The barrier is written above the peak.
Earlier bands run from light to dark, with an iteration colour bar.
A reference energy is drawn as a dashed, labelled line.
- `plot_relative_error` plots the relative error of a series against a reference value on a log scale.
Decades are labelled as powers of ten, and exact results are drawn at machine epsilon.

### Changed

- The default colour maps are Ruhi maps.
`ruhi_seq` replaces viridis in the nudged elastic band and optimization landscapes and their path overlays.
It also replaces coolwarm in `plot_mmf_peaks_overlay`, which takes `cmap`.
It replaces the `ruhi_diverging` blend, whose lightness is not monotone, in the theme and the ChemGP surfaces.
`chemparseplot.plot.landscape.plot_landscape_surface` uses `ruhi_seq` in place of that blend too.
Earlier bands in `plot_neb_evolution` and Wiberg bond orders use only the part of `ruhi_seq` with a 3:1 contrast on the background.
`mark_saddle_point` draws its marker in a Ruhi colour.
`plot_orca_neb_profile` and `plot_orca_neb_energy_profile` mark their key points in Ruhi colours.
`plot_orca_neb_energy_profile` also draws its line in the first Ruhi line colour by default.
`setup_global_theme` sets the Ruhi line colours as the colour cycle and the theme's map as `image.cmap`.
- `plot_energy_path` takes the image marker size and edge width from the `lines.markersize` and `lines.markeredgewidth` rcParams.
The journal style sets both; they were fixed at 6 pt and 0.5 pt before.
With matplotlib's defaults the edge is 1 pt.
It takes `markersize`, `markeredgewidth`, `markeredgecolor` and `samples`.
Without `samples` the curve has a point for every pixel column at `savefig.dpi`, where it had 300 points.
- `plot_single_ended_convergence` draws in the journal style, with panel letters.
The convergence measure and the step size are on log scales.
Lines are labelled at their ends or in a legend off the data, and `threshold` draws a dashed, labelled threshold.
`plot_convergence_panel` puts the step size on a log scale too and marks only the last iteration.
`plot_single_ended_profile` gives each trajectory a Ruhi colour and its own line type.
It takes line width and marker size from the rcParams, where they were fixed numbers.
Like `plot_convergence_panel`, it marks only the last iteration, so markers no longer hide the line types.
The line types are those of the drawing standard ISO 128-2 of the International Organization for Standardization (ISO).
`save_standard_figure` saves constrained-layout figures at their exact size.
- `plot_surface_contour` draws the energy landscape in the journal style at the column width, with the `ruhi_seq` map.
The bands, contour lines and colour-bar ticks share one set of levels.
Each contour line is black or white, whichever contrasts more with the bands beside it.
Minima are lettered from A and saddles numbered from S1.
It takes `journal`, `columns`, `cmap`, `xlabel`, `ylabel` and `zlabel`.

### Fixed

- `chemparseplot.plot.chemgp` imports plotnine and pandas only when a line chart is first drawn.
The surface plots import and draw with matplotlib alone, and the ChemGP surfaces tutorial runs to the end.

### Miscellaneous

- Image comparisons check the nudged elastic band profile, the energy landscape and the convergence figures.
The baseline images come from effective medium theory runs of Au on Al(100).
`tests/plot/data/au_al100.py` records the runs.


## [1.13.2](https://github.com/HaoZeke/chemparseplot/tree/v1.13.2) - 2026-10-31

### Fixed

- The Wiberg edge reach is two and a half covalent-radius sums, so forming H-H contacts of dissociation saddles (1.3 to 1.6 A) keep their edge while separated radical centres stay unbonded.


## [1.13.1](https://github.com/HaoZeke/chemparseplot/tree/v1.13.1) - 2026-10-31

### Fixed

- Reaction panels draw no Wiberg edge between atoms farther apart than twice their covalent-radius sum (`max_contact`), so a closed-shell density at a diradical-like geometry no longer shows separated radical centres as bonded; reaction atlas rows grow with their bond annotations and the colour bar keeps its own margin.


## [1.13.0](https://github.com/HaoZeke/chemparseplot/tree/v1.13.0) - 2026-10-31

### Added

- `plot_reaction_gallery` lays out one structure per reaction in a grid of tiles, each titled with the reaction's name, an optional chemistry line and its measured bond-order annotations.


## [1.12.0](https://github.com/HaoZeke/chemparseplot/tree/v1.12.0) - 2026-10-30

### Added

- Added `chemparseplot.parse.surrogate.mlneb.parse_mlneb_run`, which reads ASE/CatLearn ML-NEB output (`predicted.traj`, `evaluated.traj`, `ml_summary.txt`) into the same records as the gpr_optim parser, and `read_search` to pick a parser by producer.
- Added `chemparseplot.parse.surrogate`: producer-independent records of surrogate-assisted saddle searches (band, search and single-ended histories, campaign tables) and a parser for gpr_optim campaign records.
- Added `chemparseplot.plot.surrogate`: band profile with posterior mean and true evaluations, band evolution, convergence against oracle calls, model diagnostics, single-ended curvature and force, and campaign dumbbell, matrix, wall-time, scaling and efficiency figures. They take only the records of `chemparseplot.parse.surrogate`.
- Added a how-to and a features entry for the surrogate-search records and figures.
- The campaign wall figure (`plot_cases_wall`) reads an optional `pipeline_wall_sd` column. It draws that sample standard deviation as a horizontal bar and writes it beside the release time.
- The surrogate profile and landscape draw the strip of structures `rgpycrumbs eon plt-neb` draws (reactant, saddle or climbing image, product, or every image, or N evenly spaced ones), through `plot_structure_strip`. Atom types come from `band.numbers`, read from the cell (`band/band.con`, `saddle/pos.con`) or `read_atom_types(FILE)`; without any the call raises a `ValueError` naming what was looked for.
- `chemparseplot.plot.rings` draws the faces `ringNetwork` returns and the bridges between them with xyzrender. The command is `rgpycrumbs geom plt-rings`.
- `chemparseplot.plot.rings` tracks a query across frames. A block hop is a change of the terminal ring's atoms. A junction frame keeps that ring. The command is `rgpycrumbs geom plt-rings-track`.

### Changed

- CON I/O requires readcon 0.17.1.
`chemparseplot.api` now provides `load_trajectory`, `plot_con_overview`, and `plot_con_overlay`.
`.con` reads go through `parse.eon.con_io`, with precision omitted and canonical left off.
- Documentation is authored in org-mode and exported to RST at build.
Shibuya Ecosystem nav and intersphinx point at the rgpycrumbs and pychum docs
sites.
- The surrogate landscape (`chemparseplot.plot.surrogate.plot_reduced_landscape`) is drawn with the NEB landscape functions: the progress/deviation plane, the GP energy surface fitted to the oracle evaluations, the evaluations, the final path, the climbing image and the reported saddle, each in the legend. `plot_landscape_surface` takes `variance_label` to set the variance contour text.
The surrogate landscape fades the GP surface where the relative variance exceeds a threshold (default 0.95), and `plot_landscape_surface` takes `fade_variance_above` for the same purpose.

### Fixed

- Cost-frontier panels label their log axes with plain major ticks, so minor-tick labels no longer overprint; axes narrower than one decade get unit subdivisions.


## [1.11.0](https://github.com/HaoZeke/chemparseplot/tree/v1.11.0) - 2026-08-10

### Added

- ``plot_structure_strip`` accepts a separate caption axis so multiline gallery
labels cannot overlap rendered structures.


## [1.10.2](https://github.com/HaoZeke/chemparseplot/tree/v1.10.2) - 2026-08-09

### Fixed

- Sketch-map landmark pinning is now guaranteed: pinned rows are unioned into the landmark set after farthest-point selection, which otherwise skips points near an already-kept reference.


## [1.10.1](https://github.com/HaoZeke/chemparseplot/tree/v1.10.1) - 2026-08-09

### Fixed

- Structure-strip label bands size to the tallest multiline label, so two-line gallery captions no longer overlap the rendered structures.


## [1.10.0](https://github.com/HaoZeke/chemparseplot/tree/v1.10.0) - 2026-08-08

### Added

- Sketch-map landscape figures (``chemparseplot.plot.landscape``: coordination-number and SOAP descriptors, the published dimlandmark/dimred schedule, ruhi contour surfaces, margin structure insets) and approximate disconnectivity graphs (``chemparseplot.plot.disconnectivity``: superbasin merge trees over descriptor k-NN graphs with spectral basin colouring) for global-optimization minima databases.


## 1.9.17

### Fixed

- Lazy ``parse.eon.frame_series`` so bare ``import chemparseplot.parse`` no
  longer requires the ``neb`` / ``readcon`` extra (tutorial + pure imports).
- Tests: xyzrender missing-package checks use import blocking (Python API),
  not ``shutil.which``; landscape save / strip height expectations match
  current tight-crop layout.

## 1.9.16

### Fixed

- Test: CLI vs Python API xyzrender strip images must be pixel-identical
  (same package version).

## 1.9.15

### Fixed

- Structure strips: use xyzrender **Python API** via ``ensure_import`` /
  ``RGPYCRUMBS_AUTO_DEPS`` (no PATH binary / hard env pin).

## 1.9.14

### Added

- ``parse.eon.frame_series``: ConFrame sequence → energies / NEB path arrays /
  ``MinTrajectoryData`` / ``DimerTrajectoryData`` for object-plot adapters.

## 1.9.13

### Fixed

- `plot/neb.py`: add `from __future__ import annotations` so `SurfaceFitConfig`
  return annotations do not raise `NameError` on Python 3.11+ (broke 1.9.10–1.9.12).

## [1.9.12](https://github.com/HaoZeke/chemparseplot/tree/v1.9.12) - 2026-07-15

### Documentation

- Switch Sphinx theme from library to **Shibuya** with ``sphinx-design``
  (grids, cards) and ``sphinxcontrib-mermaid`` diagrams.
- Index / features / quickstart: ecosystem mermaid, card grids, auto_thin tip.
- Org howto/architecture: mermaid data-flow for landscape fits and suite stack.


## [1.9.11](https://github.com/HaoZeke/chemparseplot/tree/v1.9.11) - 2026-07-15

### Documentation

- Full orgmode pass for dense landscape fits: ``SurfaceFitConfig`` /
  ``auto_thin`` (default off) in reference plotting API, create-NEB-figures
  howto, FAQ, troubleshooting, and glossary.


## [1.9.10](https://github.com/HaoZeke/chemparseplot/tree/v1.9.10) - 2026-07-15

### Added

- ``SurfaceFitConfig`` dataclass (``from_mapping`` for TOML tables) and
``surface_fit=`` on ``plot_landscape_surface`` /
``render_single_ended_landscape``. Prefer this over growing keyword lists;
``auto_thin`` still defaults to off. ([#surface_fit_config](https://github.com/HaoZeke/chemparseplot/issues/surface_fit_config))


## [1.9.9](https://github.com/HaoZeke/chemparseplot/tree/v1.9.9) - 2026-07-15

### Added

- Optional ``auto_thin`` / ``max_surface_points`` on
``plot_landscape_surface`` and ``render_single_ended_landscape`` (default
off). When enabled, dense observation clouds are evenly subsampled for the
GP surface fit only (endpoints kept; viewport and scatter stay full). ([#auto_thin_surface](https://github.com/HaoZeke/chemparseplot/issues/auto_thin_surface))
- Grammar/AST track for text-heavy formats via optional ``parsimonious``
(``chemparseplot[grammar]``): XYZ frames and ORCA final-energy / Cartesian
coordinate extractors under ``chemparseplot.parse.grammar``, with stable
shims ``chemparseplot.api.parse_xyz`` and ``parse_orca_final_energy``. ([#grammar_track](https://github.com/HaoZeke/chemparseplot/issues/grammar_track))


## [1.9.8](https://github.com/HaoZeke/chemparseplot/tree/v1.9.8) - 2026-07-09

### Added

- ``chemparseplot.api`` stable surface: ``extract_orca_geomscan_energy`` (ORCA
  geomscan text → typed pint Quantities), energy helpers, and ``suite_pins()``
  via the rgpkgs hub config.
- Docs: suite ``rgpkgs.toml`` / ``~/.config/rgpkgs`` shared config; feature
  extras documented as transitional toward the hub uv design.

## [1.9.7](https://github.com/HaoZeke/chemparseplot/tree/v1.9.7) - 2026-07-07

### Fixed

- Single-ended landscapes: bold axis labels, tight save with pad, relative-energy
  colorbars (readable ticks), optional title, and 1:1 (s, d) panel limits.
- Endpoint annotations use a high-contrast white box with black edge.

## [1.9.6](https://github.com/HaoZeke/chemparseplot/tree/v1.9.6) - 2026-07-07

### Added

- ``plot_structure_strip(..., prefer_single_row=False)`` honours ``max_cols`` for
  multi-row galleries (e.g. 12 structures → two rows of six larger molecules).

## [1.9.5](https://github.com/HaoZeke/chemparseplot/tree/v1.9.5) - 2026-07-07

### Fixed

- ``landscape_half_span(..., equal_metric=True)`` sets ``|d|`` half-span to at least
  half the *s* window so equal-aspect panels are true 1:1 Å (``Δs = Δd``).

## [1.9.4](https://github.com/HaoZeke/chemparseplot/tree/v1.9.4) - 2026-07-07

### Fixed

- Colorbar label uses explicit ``labelpad`` so equal-aspect (s, d) maps keep a full energy label.
- Strip ``savefig`` pad increased slightly so axis labels are not clipped on wide equal-aspect figures.

## [1.9.3](https://github.com/HaoZeke/chemparseplot/tree/v1.9.3) - 2026-07-07

### Added

- ``mark_saddle_point`` draws a high-contrast gold star (optional vertical guide) for SP markers.

### Fixed

- Landscape half-span is path-driven (``d`` extent), not ``s/2``, so 2D frames no longer pad with empty bands.
- Strip figure saves use a smaller ``pad_inches`` to crop unused canvas.

## [1.9.0](https://github.com/HaoZeke/chemparseplot/tree/v1.9.0) - 2026-07-07

### Added

- Public ``chemparseplot.parse.eon.con_io`` helpers route all CON I/O through readcon (metadata-native energies).

### Changed

- ``neb`` / test extras require ``readcon>=0.13.1`` for eOn 2.16 ``con_spec_version=2`` frame metadata.
- Energy unit conversions route through pint quantities; single-ended landscape pipeline centralized.

### Fixed

- Avoid recursion when lazy-loading ``chemparseplot.parse``; vectorize stitch RMSD path.


## [1.8.0](https://github.com/HaoZeke/chemparseplot/tree/v1.8.0) - 2026-06-27

### Added

- NEB and optimization plot APIs accept energy unit conversions for unit-aware profile and landscape plots. ([#energy-units](https://github.com/HaoZeke/chemparseplot/issues/energy-units))
- Metadata-native eOn trajectory support prefers CON metadata over ``.dat`` tables, with typed parser results for trajectories, ChemGP, PLUMED, Sella, and ORCA NEB overlays. ([#metadata-native-eon](https://github.com/HaoZeke/chemparseplot/issues/metadata-native-eon))
- ``stitch_neb_segments`` combines multiple NEB segments into one full path for end-to-end visualization and analysis. ([#stitch-neb](https://github.com/HaoZeke/chemparseplot/issues/stitch-neb))

### Changed

- Parser and plot modules return shared typed, unit-aware result records; NEB plotting helpers and single-ended APIs are centralized. ([#typed-parsers](https://github.com/HaoZeke/chemparseplot/issues/typed-parsers))

### Fixed

- RMSD landscape coordinates require IRA; projected path visibility and minimization prefix defaults improved for eOn outputs. ([#ira-landscape](https://github.com/HaoZeke/chemparseplot/issues/ira-landscape))
- xyzrender structure strips size and clear axes correctly for single-ended and NEB plots (measured budgets, matte cropping, label clearance). ([#strip-layout](https://github.com/HaoZeke/chemparseplot/issues/strip-layout))

### Miscellaneous

- Migrated documentation deployment from GitHub Pages to Cloudflare Pages.
- Added OIDC trusted publishing workflow for PyPI releases, gated on tests, lints, and docs.



## [1.7.0](https://github.com/HaoZeke/chemparseplot/tree/v1.7.0) - 2026-04-07

### Changed

- Replace ``ase.io.read(format="eon")`` with ``readcon.read_con_as_ase()`` for
all ``.con`` file parsing in eOn trajectory modules. Adds ``readcon>=0.7.0``
to the ``neb`` extra. ([#readcon-v2](https://github.com/HaoZeke/chemparseplot/issues/readcon-v2))

### Fixed

- Lazified all top-level rgpycrumbs imports to resolve circular dependency in CI environments.
- Resolved all ruff lint errors: added ``__all__`` for re-exports, fixed import ordering, removed unused imports.


## [1.5.3](https://github.com/HaoZeke/chemparseplot/tree/v1.5.3) - 2026-03-26

### Fixed

- `plot_landscape_surface`: accept external `basis` parameter so callers can
  pass a global projection basis from the full dataset, preventing coordinate
  mismatches when surface data is filtered to a subset (e.g. last NEB step).
- `plot_landscape_path_overlay`: same `basis` parameter for consistent
  projection across surface, path overlay, and additional-con markers.
- Y-grid for optimization landscapes now covers the full data d-range
  (`max(x_span/2, |d_max|, |d_min|) * 1.1`) instead of forcing symmetric
  `x_span/2`, which truncated contours for trajectories with large lateral
  deviation.
- Cap GP noise at user-provided smoothing value in `GradientIMQ._fit()`.
  The gradient-enhanced IMQ MLL systematically overestimates noise, destroying
  basin accuracy in NEB landscapes.

### Added

- Heteroscedastic noise support in `_grad_imq_solve` via `noise_per_obs`
  parameter. Enables convergence-based step reweighting where early
  (unconverged) NEB steps get higher noise than the converged path.
- Configurable xyzrender preset via `config` parameter in `_render_xyzrender`,
  `_render_atoms`, `plot_structure_strip`, and `plot_structure_inset`. Presets:
  `paton` (ball-and-stick, default), `bubble` (space-filling, good for
  surfaces), `flat`, `tube`, `wire`, `skeletal`.
- `BaseGradientSurface` accepts `noise_per_obs` kwarg for heteroscedastic GP.

## [1.5.0](https://github.com/HaoZeke/chemparseplot/tree/v1.5.0) - 2026-03-23

### Added

- Generalized (s, d) reaction valley projection for single-ended methods (dimer,
  minimization). New `chemparseplot.parse.projection` module extracts the shared
  projection math (`ProjectionBasis`, `compute_projection_basis`, `project_to_sd`,
  `inverse_sd_to_ab`).
- Dimer/saddle search trajectory parser (`chemparseplot.parse.eon.dimer_trajectory`)
  reading eOn `climb.dat` TSV and `climb` movie files.
- Minimization trajectory parser (`chemparseplot.parse.eon.min_trajectory`) reading
  eOn minimization `.dat` and movie files.
- Single-ended visualization module (`chemparseplot.plot.optimization`) with
  `plot_optimization_landscape`, `plot_optimization_profile`,
  `plot_convergence_panel`, and `plot_dimer_mode_evolution`.
- OCI-NEB/RONEB overlay functions: `plot_mmf_peaks_overlay` for MMF peak markers,
  `plot_neb_evolution` for band evolution across iterations.
- Four rendering backends for `plot_structure_strip` and `plot_structure_inset`:
  `xyzrender` (default, ball-and-stick with paton preset), `solvis` (PyVista,
  transparent background), `ovito` (OVITO off-screen), and `ase` (space-filling).
  Unified dispatch via `_render_atoms()`.
- `perspective_tilt` parameter for Rodrigues off-axis rotation to reveal atoms
  hidden by orthographic projection overlap.
- Unified `rotation` parameter across all backends (xyzrender uses `--no-orient`
  + pre-rotated atoms, solvis/ovito pre-rotate positions).
- `col_spacing`, `show_dividers`, `divider_color`, `divider_style` parameters
  for `plot_structure_strip`.
- `calculate_landscape_coords()` in `neb_utils` now accepts explicit `ref_a`/`ref_b`
  reference structures (defaults to first/last for backward compatibility).

### Changed

- Default rendering backend changed from `ase` to `xyzrender` for ball-and-stick
  visualization with bonds visible.

### Fixed

- Fixed infinite recursion in `plot/__init__.py` lazy imports (replaced
  `from chemparseplot.plot import X` with `importlib.import_module`).
- Fixed `plot/structs.py` isinstance typo (`|` vs `,` operator).
- Fixed flat variance contour crash (`v_range < 1e-10` now skips contours).
- Fixed solvis renderer API (hex colors, actor_name, transparent background).

## 1.4.0 - 2026-03-15

No v1.4.0 tag was cut, and v1.4.1 is the first tag that carries these notes.

### Added

- Diataxis documentation structure: tutorials (ORCA NEB, eOn saddle), how-to guides
(parsing, figure creation, install, troubleshooting), explanations (architecture,
NEB design, lazy imports), and reference (API docs, glossary). ([#docs_tutorials](https://github.com/HaoZeke/chemparseplot/issues/docs_tutorials))
- Migrated ChemGP and PLUMED modules from rgpycrumbs: ``parse/chemgp_hdf5`` (HDF5 I/O),
``parse/chemgp_jsonl`` (JSONL parsers), ``parse/plumed`` (HILLS parsing, FES reconstruction,
minima finding), ``plot/plumed`` (FES visualization), ``scripts/plot_gp`` (ChemGP CLI),
``scripts/plt_neb`` (NEB landscape CLI). ([#scope_migration](https://github.com/HaoZeke/chemparseplot/issues/scope_migration))


## [v1.3.0](https://github.com/HaoZeke/chemparseplot/tree/v1.3.0) - 2026-03-09

### Added

- ChemGP plotnine visualization module with convergence curves, RFF quality, hyperparameter sensitivity, trust region, FPS projection, and energy profile plots. ([#chemgp-plotnine](https://github.com/HaoZeke/chemparseplot/issues/chemgp-plotnine))
- Log-scale NLL landscape plot for revealing basin structure in hyperparameter optimization. ([#nll-logscale](https://github.com/HaoZeke/chemparseplot/issues/nll-logscale))
- Re-export RUHI theme from ``chemparseplot.plot`` package with ``setup_publication_theme`` helper. ([#ruhi-reexport](https://github.com/HaoZeke/chemparseplot/issues/ruhi-reexport))
- Matplotlib contourf surface plots (GP progression, NLL landscape, variance overlay) with RUHI colormap matching Julia CairoMakie originals. ([#surface-contourf](https://github.com/HaoZeke/chemparseplot/issues/surface-contourf))

### Changed

- CI-generated README pushed to orphan ``readme`` branch instead of main. ([#ci-readme](https://github.com/HaoZeke/chemparseplot/issues/ci-readme))
- Lazy-import geomscan/structs submodules to avoid mandatory cmcrameri dependency at import time. ([#lazy-imports](https://github.com/HaoZeke/chemparseplot/issues/lazy-imports))

### Miscellaneous

- Taplo TOML formatting, stop tracking autodoc2 generated files. ([#taplo-autodoc](https://github.com/HaoZeke/chemparseplot/issues/taplo-autodoc))


## [v1.2.0](https://github.com/HaoZeke/chemparseplot/tree/v1.2.0) - 2026-02-24

### Added

- Add HDF5 NEB reader for ChemGP output (`chemparseplot.parse.trajectory.hdf5`).
Reads `neb_result.h5` and `neb_history.h5` files with pre-computed parallel
forces and reaction coordinates. Also declares `h5py` as a dependency in the
`neb` optional extra. ([#9](https://github.com/HaoZeke/chemparseplot/issues/9))
- Added optional xyzrender backend for structure strip rendering via renderer parameter. ([#10](https://github.com/HaoZeke/chemparseplot/issues/10))
- Add generic trajectory NEB parser for ASE-readable formats (extxyz, .traj) via `chemparseplot.parse.trajectory.neb`.

### Changed

- Import `NYSTROM_THRESHOLD` from `rgpycrumbs.surfaces` instead of defining a local constant. The public API is unchanged; the threshold value (1000) is now maintained in one place. ([#11](https://github.com/HaoZeke/chemparseplot/issues/11))
- RMSD-R and RMSD-P landscape calculations now run concurrently for improved performance.
- Uniform structure strip sizing via common bounding box across all rendered images.

### Miscellaneous

- Added versionadded directives to all public API docstrings and Zenodo DOI badge.
- Applied ruff linting fixes across the codebase: replaced print with logging, fixed boolean positional args, exception formatting, and timezone awareness.


## [v1.1.0](https://github.com/HaoZeke/chemparseplot/tree/v1.1.0) - 2026-02-21

### Added

- Support for Nystrom-approximated gradient kernels in surface models.
- Uncertainty visualization with variance contours for NEB paths.
- Orthogonal projection to RMSD(R) for path plots.
- Symmetric projection handling.

### Changed

- Smoothed variance calculations and relative windowing for uncertainty plots.
- Expanded grid coverage in path plots to include extra points.
- Consistent scaling across zoomed plots.

### Fixed

- Documentation footer layout and link improvements.
- Added Plausible analytics and TurtleTech footer badges to documentation.


## [v1.0.1](https://github.com/HaoZeke/chemparseplot/tree/v1.0.1) - 2026-02-17

### Added

- CI workflow to auto-generate ``readme.md`` from ``readme_src.org`` on push to main.
- Downstream users page (``used_by.md``) listing public projects that depend on ``chemparseplot``.


## [v1.0.0](https://github.com/HaoZeke/chemparseplot/tree/v1.0.0) - 2026-02-17

### Removed

- ``chemparseplot.basetypes`` module (moved to ``rgpycrumbs.basetypes``). ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- ``chemparseplot.analyze.dist`` and ``chemparseplot.analyze.use_ira`` modules (moved to ``rgpycrumbs``). ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- ``chemparseplot.plot._surfaces`` and ``chemparseplot.plot._aids`` modules (moved to ``rgpycrumbs.surfaces``). ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- PDM configuration and lock file. ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))

### Added

- ``rgpycrumbs>=1.0.0`` as a core dependency for shared data types, interpolation, and surface fitting. ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- Add the ruhi and batlow themes
- Added a general regex handling mechanism for columns of numbers
- Augmenting NEB coverage
- Can parse the output of an ORCA geometry scan over a single dimension
- NEB visualization helpers
- Parses the result of ORCA NEB calculations via the `interp` file

### Changed

- Imports now use ``rgpycrumbs`` for base types (``nebiter``, ``nebpath``, ``DimerOpt``, ``MolGeom``, ``SaddleMeasure``, ``SpinID``), interpolation (``spline_interp``), surface fitting (``get_surface_model``), and parsers (``BLESS_LOG``, ``_NUM``, ``tail``). ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- ``uv``-first development workflow with ``[tool.uv.sources]`` for ``rgpycrumbs`` git resolution. ``pixi`` retained as minimal config for conda-gated features. ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- CI simplified: ``uv sync`` handles all dependencies including ``rgpycrumbs`` via source override; removed manual ``pip install`` step. ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
- Migrated build tooling from PDM to ``uv`` with ``hatchling``+``hatch-vcs``. ([#7](https://github.com/HaoZeke/chemparseplot/issues/7))
