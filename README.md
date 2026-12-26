# CVXPY examples in GAMSPy

GAMSPy translations of the optimization models in the [CVXPY examples](https://github.com/cvxpy/examples): the scripts,
the notebooks including those from Boyd and Vandenberghe's *Convex Optimization*, and the geometric, quasiconvex and
nonlinear examples.

Translated from `cvxpy/examples` at commit `79f19a9c0f6c9843632e0816a248d19b0aa0fb94`.
This is an independent adaptation, not affiliated with the CVXPY project. The explanations are not repeated here; read
them in the original notebooks.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt --use-uv
uv run python models/chebyshev.py   # run one model
uv run pytest -n 4                  # compare every model with its reference value
```

Several models exceed the size limits of the free GAMSPy license and need a full or academic one.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares them with the files
`oracle/expected_*.json`:

- `executed`: the upstream code was run with CVXPY, with small edits where it needs an old version of Python or CVXPY.
- `derived`: the reference is an independent computation, such as another CVXPY or Pyomo model or a closed form.

```sh
cd oracle
uv run --group oracle python scripts.py <checkout of cvxpy/examples>   # also scripts2.py, www.py, notebooks.py, nlp.py
```

`nlp.py` also needs the IPOPT executable and the folder `nlp_examples` of the checkout on the `PYTHONPATH`. The scripts
store the data in `data/`, so both sides use the same instance.

Some instances are smaller than upstream or use synthetic data in place of photographs, share prices and MNIST. The
model or the note in the reference file says so. Norms, `huber`, `logistic` and similar functions are written with
extra variables and constraints or as smooth NLP expressions. Geometric programs are solved in logarithms, quasiconvex
problems directly or by bisection, and small semidefinite programs as NLPs over a Cholesky factor. Solutions of
nonconvex problems are local; where several starts are used, the best result is compared.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [admm_example](models/admm_example.py) | Consensus averaging of ten vectors with ADMM (admm_example.py). | `admm_example.py` | executed |
| [admm_svm_pool](models/admm_svm_pool.py) | Support vector machine trained by consensus ADMM, 1000 samples and ten rounds (admm_svm_pool.py). | `admm_svm_pool.py` | executed |
| [admm_svm_procs](models/admm_svm_procs.py) | Support vector machine trained by consensus ADMM (admm_svm_procs.py). | `admm_svm_procs.py` | executed |
| [advanced/acent](models/advanced/acent.py) | Analytic center of an affine set in the positive orthant (advanced/acent.py). | `advanced/acent.py` | executed |
| [advanced/circuits](models/advanced/circuits.py) | Voltages and currents of a small circuit as a feasibility problem (advanced/circuits.py). | `advanced/circuits.py` | executed |
| [advanced/discrete_tomography](models/advanced/discrete_tomography.py) | Discrete tomography: another binary image with the same line sums (advanced/cheshire_tomography.py). | `advanced/cheshire_tomography.py` | derived |
| [advanced/image_processing](models/advanced/image_processing.py) | Image reconstruction from thresholded gradients with a black border (advanced/image_processing.py). | `advanced/image_processing.py` | executed |
| [advanced/optimal_control](models/advanced/optimal_control.py) | Control of a linear system with quadratic input and L1 state cost (advanced/optimal_control.py). | `advanced/optimal_control.py` | executed |
| [advanced/stock_tradeoff](models/advanced/stock_tradeoff.py) | Risk-return trade-off with a factor covariance (advanced/stock_tradeoff.py). | `advanced/stock_tradeoff.py` | executed |
| [branch_and_bound](models/branch_and_bound.py) | Least squares over the points of {-1, 1}^20 with a hand-written branch and bound (branch_and_bound.py). | `branch_and_bound.py` | executed |
| [chebyshev](models/chebyshev.py) | Largest circle inside a polygon, the Chebyshev center (chebyshev.py). | `chebyshev.py` | executed |
| [consensus_admm](models/consensus_admm.py) | Lasso split into two terms and solved by consensus ADMM (consensus_admm.py, identical to admm_lasso.py). | `consensus_admm.py` | executed |
| [deadzone](models/deadzone.py) | Regression with a deadzone penalty, ignoring residuals up to 1 (deadzone.py). | `deadzone.py` | executed |
| [engineering_design/truss_topology_design](models/engineering_design/truss_topology_design.py) | Lightest truss with bounded compliance (engineering_design/truss_topology_design.py). | `engineering_design/truss_topology_design.py` | executed |
| [ex_4_3](models/ex_4_3.py) | Quadratic program in a box, exercise 4.3 of Boyd and Vandenberghe (ex_4_3.py). | `ex_4_3.py` | executed |
| [ex_5_1](models/ex_5_1.py) | Optimal value as a function of the constraint level, exercise 5.1 of Boyd and Vandenberghe (ex_5_1.py). | `ex_5_1.py` | executed |
| [ex_5_33](models/ex_5_33.py) | L1 norm of a perturbed affine function, exercise 5.33 of Boyd and Vandenberghe (ex_5_33.py). | `ex_5_33.py` | executed |
| [ex_tr_inv](models/ex_tr_inv.py) | Trace of the inverse of a positive semidefinite matrix with unit trace (ex_tr_inv.py). | `ex_tr_inv.py` | executed |
| [expr_trees/convolution_1d](models/expr_trees/convolution_1d.py) | Nonnegative deconvolution with a wide kernel (expr_trees/1D_convolution.py). | `expr_trees/1D_convolution.py` | executed |
| [expr_trees/helloworld](models/expr_trees/helloworld.py) | Nonnegative deconvolution of a blurred signal (expr_trees/helloworld.py). | `expr_trees/helloworld.py` | executed |
| [expr_trees/inpainting](models/expr_trees/inpainting.py) | Total variation inpainting of an image damaged by lines (expr_trees/inpainting.py). | `expr_trees/inpainting.py` | derived |
| [expr_trees/portfolio](models/expr_trees/portfolio.py) | Long-only portfolio with a dense covariance matrix (expr_trees/portfolio.py). 200 assets instead of 8000. | `expr_trees/portfolio.py` | executed |
| [expr_trees/portfolio_profiler](models/expr_trees/portfolio_profiler.py) | Long-only portfolio with a sparse factor model (expr_trees/portfolio_profiler.py). | `expr_trees/portfolio_profiler.py` | executed |
| [extensions/feature_selection](models/extensions/feature_selection.py) | Support vector machine with at most six features (extensions/feature_selection.py). | `extensions/feature_selection.py` | derived |
| [extensions/integer_ls](models/extensions/integer_ls.py) | Least squares over binary vectors (extensions/integer_ls.py). | `extensions/integer_ls.py` | derived |
| [extensions/sudoku](models/extensions/sudoku.py) | Sudoku with the digits 0 to 8 (extensions/sudoku.py and sudoku_admm.py). | `extensions/sudoku.py` | derived |
| [extensions/three_sat](models/extensions/three_sat.py) | Random 3-SAT instance with 250 variables and 750 clauses (extensions/three_sat.py). | `extensions/three_sat.py` | derived |
| [extensions/tsp](models/extensions/tsp.py) | Shortest open path through ten random points (extensions/tsp.py). | `extensions/tsp.py` | derived |
| [feasibility](models/feasibility.py) | Feasibility check of a system of linear inequalities (feasibility.py). | `feasibility.py` | executed |
| [fig6_9](models/fig6_9.py) | Trade-off between fidelity and smoothness of a signal, both as Euclidean norms (fig6_9.py). | `fig6_9.py` | executed |
| [floor_packing](models/floor_packing.py) | Minimum perimeter floor plan for five boxes with given relative positions (floor_packing.py). | `floor_packing.py` | executed |
| [flows/commodity_flow](models/flows/commodity_flow.py) | Multi-commodity flow with shared edge capacities (flows/commodity_flow.py). | `flows/commodity_flow.py` | executed |
| [flows/incidence_matrix](models/flows/incidence_matrix.py) | Maximum flow with an arc in each direction and an arc-node matrix (flows/incidence_matrix.py). | `flows/incidence_matrix.py` | executed |
| [flows/leaky_edges](models/flows/leaky_edges.py) | Maximum flow when every arc loses five percent of its flow (flows/leaky_edges.py). | `flows/leaky_edges.py` | executed |
| [flows/max_flow](models/flows/max_flow.py) | Maximum flow on an undirected graph (flows/max_flow.py). | `flows/max_flow.py` | executed |
| [fmmc](models/fmmc.py) | Fastest mixing Markov chain on four small graphs (fmmc.py). | `fmmc.py` | executed |
| [lasso](models/lasso.py) | Lasso along a grid of weights (lasso.py). Every ninth of the 100 upstream weights is solved. | `lasso.py` | executed |
| [machine_learning/lasso_regression](models/machine_learning/lasso_regression.py) | Lasso regression along a grid of weights (machine_learning/lasso_regression.ipynb and .py). | `machine_learning/lasso_regression.ipynb` | executed |
| [machine_learning/logistic_regression](models/machine_learning/logistic_regression.py) | Logistic regression with L1 regularization (machine_learning/logistic_regression.ipynb). | `machine_learning/logistic_regression.ipynb` | executed |
| [machine_learning/ridge_regression](models/machine_learning/ridge_regression.py) | Ridge regression along a grid of weights (machine_learning/ridge_regression.ipynb and .py). | `machine_learning/ridge_regression.ipynb` | executed |
| [machine_learning/svm](models/machine_learning/svm.py) | Support vector classifier with L1 regularization along a grid of weights (machine_learning/svm.ipynb). | `machine_learning/svm.ipynb` | executed |
| [matrix_games_lp](models/matrix_games_lp.py) | Both sides of a matrix game as linear programs (matrix_games_LP.py). | `matrix_games_LP.py` | executed |
| [mmcf](models/mmcf.py) | Minimum cost multi-commodity flow (MMCF.ipynb). | `MMCF.ipynb` | executed |
| [mpi_consensus_admm](models/mpi_consensus_admm.py) | Sum of four norms and an L1 term minimized by consensus ADMM (mpi_consensus_admm.py). | `mpi_consensus_admm.py` | derived |
| [nlp_examples/chemical_equilibrium](models/nlp_examples/chemical_equilibrium.py) | Chemical equilibrium of a hydrazine and oxygen mixture (nlp_examples/chemical_equilibrium.ipynb). | `nlp_examples/chemical_equilibrium.ipynb` | derived |
| [nlp_examples/circle_packing](models/nlp_examples/circle_packing.py) | Packing of five circles into the smallest square around the origin (nlp_examples/circle_packing.ipynb). | `nlp_examples/circle_packing.ipynb` | derived |
| [nlp_examples/control_of_car](models/nlp_examples/control_of_car.py) | Parking maneuver of a car with bounded controls (nlp_examples/control_of_car.py). | `nlp_examples/control_of_car.py` | derived |
| [nlp_examples/localization](models/nlp_examples/localization.py) | Source location from noisy distances to anchors (nlp_examples/localization.ipynb). Local solution. | `nlp_examples/localization.ipynb` | derived |
| [nlp_examples/nmf](models/nlp_examples/nmf.py) | Nonnegative factorization of images as one NLP (nlp_examples/NMF.ipynb). | `nlp_examples/NMF.ipynb` | derived |
| [nlp_examples/path_planning](models/nlp_examples/path_planning.py) | Shortest path around five circular obstacles (nlp_examples/path_planning.ipynb). | `nlp_examples/path_planning.ipynb` | derived |
| [nlp_examples/phase_retrieval](models/nlp_examples/phase_retrieval.py) | Phase retrieval from magnitudes (nlp_examples/phase_retrieval.ipynb). | `nlp_examples/phase_retrieval.ipynb` | derived |
| [nlp_examples/portfolio_construction](models/nlp_examples/portfolio_construction.py) | Portfolio with target risk contributions per sector (nlp_examples/portfolio_construction.ipynb). | `nlp_examples/portfolio_construction.ipynb` | derived |
| [nlp_examples/power_flow](models/nlp_examples/power_flow.py) | Optimal power flow in a network with nine buses (nlp_examples/power_flow.ipynb). | `nlp_examples/power_flow.ipynb` | derived |
| [nlp_examples/sparse_recovery](models/nlp_examples/sparse_recovery.py) | Sparse recovery with the L1 norm and with a sum of square roots (nlp_examples/sparse_recovery.ipynb). | `nlp_examples/sparse_recovery.ipynb` | derived |
| [nlp_examples/trimmed_log_reg](models/nlp_examples/trimmed_log_reg.py) | Logistic regression with flipped labels and a trimmed loss (nlp_examples/trimmed_log_reg.py). | `nlp_examples/trimmed_log_reg.py` | derived |
| [norm_approx](models/norm_approx.py) | Norm approximation, an equivalent problem and three duals (norm_approx.py). | `norm_approx.py` | executed |
| [notebooks/advanced](models/notebooks/advanced.py) | Dual value of a constraint, and a sum of two norms (notebooks/advanced.ipynb). | `notebooks/advanced.ipynb` | executed |
| [notebooks/derivatives/fundamentals](models/notebooks/derivatives/fundamentals.py) | Sensitivity of the solution of a geometric program (notebooks/derivatives/fundamentals.ipynb). | `notebooks/derivatives/fundamentals.ipynb` | executed |
| [notebooks/derivatives/queuing_design](models/notebooks/derivatives/queuing_design.py) | Service and arrival rates of two queues (notebooks/derivatives/queuing_design.ipynb). | `notebooks/derivatives/queuing_design.ipynb` | executed |
| [notebooks/derivatives/structured_prediction](models/notebooks/derivatives/structured_prediction.py) | Monotone outputs of a log-linear model and a least squares fit (notebooks/derivatives/structured_prediction.ipynb). | `notebooks/derivatives/structured_prediction.ipynb` | derived |
| [notebooks/dgp/dgp_fundamentals](models/notebooks/dgp/dgp_fundamentals.py) | A small geometric program (notebooks/dgp/dgp_fundamentals.ipynb), solved in the logarithms of the variables. | `notebooks/dgp/dgp_fundamentals.ipynb` | executed |
| [notebooks/dgp/max_volume_box](models/notebooks/dgp/max_volume_box.py) | Box of largest volume with limited wall and floor area (notebooks/dgp/max_volume_box.ipynb). | `notebooks/dgp/max_volume_box.ipynb` | executed |
| [notebooks/dgp/pf_matrix_completion](models/notebooks/dgp/pf_matrix_completion.py) | Matrix completion with the least Perron-Frobenius eigenvalue (notebooks/dgp/pf_matrix_completion.ipynb). | `notebooks/dgp/pf_matrix_completion.ipynb` | executed |
| [notebooks/dgp/power_control](models/notebooks/dgp/power_control.py) | Least total power of transmitters with a limit on interference (notebooks/dgp/power_control.ipynb). | `notebooks/dgp/power_control.ipynb` | executed |
| [notebooks/dgp/rank_one_nmf](models/notebooks/dgp/rank_one_nmf.py) | Rank-one factorization of a matrix with missing entries (notebooks/dgp/rank_one_nmf.ipynb). | `notebooks/dgp/rank_one_nmf.ipynb` | executed |
| [notebooks/dqcp/concave_fractional_function](models/notebooks/dqcp/concave_fractional_function.py) | Maximum of a concave fractional function (notebooks/dqcp/concave_fractional_function.ipynb). | `notebooks/dqcp/concave_fractional_function.ipynb` | executed |
| [notebooks/dqcp/hypersonic_shape_design](models/notebooks/dqcp/hypersonic_shape_design.py) | Wedge angle of least drag for a vehicle around a rectangle (notebooks/dqcp/hypersonic_shape_design.ipynb). | `notebooks/dqcp/hypersonic_shape_design.ipynb` | executed |
| [notebooks/dqcp/minimum_length_least_squares](models/notebooks/dqcp/minimum_length_least_squares.py) | Shortest vector with a small least squares error (notebooks/dqcp/minimum_length_least_squares.ipynb). | `notebooks/dqcp/minimum_length_least_squares.ipynb` | executed |
| [notebooks/pa13p3](models/notebooks/pa13p3.py) | Portfolios of least risk with limits on short positions, and their frontiers (notebooks/pa13p3.ipynb). | `notebooks/pa13p3.ipynb` | executed |
| [notebooks/pa3p18](models/notebooks/pa3p18.py) | LP relaxation of a Boolean linear program and rounding with a threshold (notebooks/pa3p18.ipynb). | `notebooks/pa3p18.ipynb` | executed |
| [notebooks/soc](models/notebooks/soc.py) | Smallest circle around 500 points in the plane (notebooks/soc.ipynb). | `notebooks/soc.ipynb` | executed |
| [notebooks/tutorial](models/notebooks/tutorial.py) | First steps: small problems, statuses, bounded least squares and a trade-off curve (notebooks/tutorial.ipynb). | `notebooks/tutorial.ipynb` | executed |
| [notebooks/www/ant_array_min_beamwidth](models/notebooks/www/ant_array_min_beamwidth.py) | Narrowest beam of an antenna array with bounded side lobes (notebooks/WWW/ant_array_min_beamwidth.ipynb). | `notebooks/WWW/ant_array_min_beamwidth.ipynb` | executed |
| [notebooks/www/approximate_kurtosis_portfolio](models/notebooks/www/approximate_kurtosis_portfolio.py) | Portfolio with an approximation of the kurtosis (notebooks/WWW/Approximate Kurtosis Portfolio.ipynb). | `notebooks/WWW/Approximate Kurtosis Portfolio.ipynb` | executed |
| [notebooks/www/censored_data](models/notebooks/www/censored_data.py) | Regression with censored observations (notebooks/WWW/censored_data.ipynb). | `notebooks/WWW/censored_data.ipynb` | executed |
| [notebooks/www/channel_capacity](models/notebooks/www/channel_capacity.py) | Capacity of a discrete memoryless channel, exercise 4.57 (notebooks/WWW/Channel_capacity_BV4.57.ipynb). | `notebooks/WWW/Channel_capacity_BV4.57.ipynb` | executed |
| [notebooks/www/clock_mesh](models/notebooks/www/clock_mesh.py) | Sizing of a clock mesh with a bound on the dominant time constant (notebooks/WWW/clock_mesh.ipynb). | `notebooks/WWW/clock_mesh.ipynb` | executed |
| [notebooks/www/entropic_portfolio](models/notebooks/www/entropic_portfolio.py) | Portfolios with the entropic value and drawdown at risk (notebooks/WWW/Entropic Portfolio.ipynb). | `notebooks/WWW/Entropic Portfolio.ipynb` | executed |
| [notebooks/www/equitable_allocation](models/notebooks/www/equitable_allocation.py) | Fair division of a budget with several welfare functions (notebooks/WWW/equitable_allocation.ipynb). | `notebooks/WWW/equitable_allocation.ipynb` | executed |
| [notebooks/www/fault_detection](models/notebooks/www/fault_detection.py) | Detection of faults from noisy sensors by a relaxed maximum likelihood problem (notebooks/WWW/fault_detection.ipynb). | `notebooks/WWW/fault_detection.ipynb` | executed |
| [notebooks/www/fir_chebychev_design](models/notebooks/www/fir_chebychev_design.py) | Chebyshev design of an FIR filter with a given frequency response (notebooks/WWW/fir_chebychev_design.ipynb). | `notebooks/WWW/fir_chebychev_design.ipynb` | executed |
| [notebooks/www/gini_portfolio](models/notebooks/www/gini_portfolio.py) | Gini mean difference portfolio in three linear formulations (notebooks/WWW/Gini Portfolio.ipynb). | `notebooks/WWW/Gini Portfolio.ipynb` | executed |
| [notebooks/www/interdiction](models/notebooks/www/interdiction.py) | Placement of guards against a smuggler in a network (notebooks/WWW/interdiction.ipynb). | `notebooks/WWW/interdiction.ipynb` | executed |
| [notebooks/www/kalman_sparse_input](models/notebooks/www/kalman_sparse_input.py) | Recovery of a trajectory with a piecewise constant input (notebooks/WWW/alt_versions/kalman_sparse_input.ipynb). | `notebooks/WWW/alt_versions/kalman_sparse_input.ipynb` | executed |
| [notebooks/www/kurtosis_portfolio](models/notebooks/www/kurtosis_portfolio.py) | Portfolio with minimum kurtosis (notebooks/WWW/Kurtosis Portfolio.ipynb). | `notebooks/WWW/Kurtosis Portfolio.ipynb` | executed |
| [notebooks/www/l1_trend_filter](models/notebooks/www/l1_trend_filter.py) | L1 trend filtering of a time series (notebooks/WWW/l1_trend_filter.ipynb). | `notebooks/WWW/l1_trend_filter.ipynb` | executed |
| [notebooks/www/least_squares](models/notebooks/www/least_squares.py) | Least squares (notebooks/WWW/least_squares.ipynb). | `notebooks/WWW/least_squares.ipynb` | executed |
| [notebooks/www/linear_program](models/notebooks/www/linear_program.py) | Linear program with inequality constraints (notebooks/WWW/linear_program.ipynb). | `notebooks/WWW/linear_program.ipynb` | executed |
| [notebooks/www/max_entropy](models/notebooks/www/max_entropy.py) | Maximum entropy with linear constraints (notebooks/WWW/max_entropy.ipynb). | `notebooks/WWW/max_entropy.ipynb` | executed |
| [notebooks/www/maximise_minimum_sinr](models/notebooks/www/maximise_minimum_sinr.py) | Largest minimum signal to interference ratio by bisection (notebooks/WWW/maximise_minimum_SINR_BV4.20.ipynb). | `notebooks/WWW/maximise_minimum_SINR_BV4.20.ipynb` | executed |
| [notebooks/www/min_condition_number_by_scaling](models/notebooks/www/min_condition_number_by_scaling.py) | Diagonal scaling with minimum condition number (notebooks/WWW/min_condition_number_by_scaling.ipynb). | `notebooks/WWW/min_condition_number_by_scaling.ipynb` | executed |
| [notebooks/www/mixed_integer_quadratic_program](models/notebooks/www/mixed_integer_quadratic_program.py) | Integer least squares (notebooks/WWW/mixed_integer_quadratic_program.ipynb). | `notebooks/WWW/mixed_integer_quadratic_program.ipynb` | executed |
| [notebooks/www/mm](models/notebooks/www/mm.py) | Method of multipliers for the smallest L1 norm on an affine set (notebooks/WWW/MM.ipynb). | `notebooks/WWW/MM.ipynb` | executed |
| [notebooks/www/mtsp](models/notebooks/www/mtsp.py) | Traveling salesman problem with one and with three salesmen (notebooks/WWW/mTSP_en.ipynb). | `notebooks/WWW/mTSP_en.ipynb` | executed |
| [notebooks/www/nonneg_matrix_fact](models/notebooks/www/nonneg_matrix_fact.py) | Nonnegative matrix factorization by alternating least squares (notebooks/WWW/nonneg_matrix_fact.ipynb). | `notebooks/WWW/nonneg_matrix_fact.ipynb` | executed |
| [notebooks/www/optimal_power_gaussian_channel](models/notebooks/www/optimal_power_gaussian_channel.py) | Power and bandwidth in a Gaussian channel (notebooks/WWW/optimal_power_gaussian_channel_BV4.62.ipynb). | `notebooks/WWW/optimal_power_gaussian_channel_BV4.62.ipynb` | executed |
| [notebooks/www/parade_route](models/notebooks/www/parade_route.py) | Placement of twelve guards along a parade route (notebooks/WWW/parade_route.ipynb). | `notebooks/WWW/parade_route.ipynb` | executed |
| [notebooks/www/quadratic_program](models/notebooks/www/quadratic_program.py) | Quadratic program with equality and inequality constraints (notebooks/WWW/quadratic_program.ipynb). | `notebooks/WWW/quadratic_program.ipynb` | executed |
| [notebooks/www/relativistic_value_at_risk_portfolio](models/notebooks/www/relativistic_value_at_risk_portfolio.py) | Portfolio with the relativistic value at risk (notebooks/WWW/Relativistic Value at Risk Portfolio.ipynb). | `notebooks/WWW/Relativistic Value at Risk Portfolio.ipynb` | executed |
| [notebooks/www/robust_kalman](models/notebooks/www/robust_kalman.py) | Kalman filter with a quadratic and with a robust penalty on the noise (notebooks/WWW/robust_kalman.ipynb). | `notebooks/WWW/robust_kalman.ipynb` | executed |
| [notebooks/www/sdp](models/notebooks/www/sdp.py) | Semidefinite program with three trace constraints (notebooks/WWW/sdp.ipynb). | `notebooks/WWW/sdp.ipynb` | executed |
| [notebooks/www/soc_portfolio](models/notebooks/www/soc_portfolio.py) | Mean-variance portfolios with quadratic and with conic risk constraints (notebooks/WWW/SOC Portfolio.ipynb). | `notebooks/WWW/SOC Portfolio.ipynb` | executed |
| [notebooks/www/socp](models/notebooks/www/socp.py) | Second-order cone program (notebooks/WWW/socp.ipynb). | `notebooks/WWW/socp.ipynb` | executed |
| [notebooks/www/sparse_covariance_est](models/notebooks/www/sparse_covariance_est.py) | Sparse inverse covariance estimation (notebooks/WWW/sparse_covariance_est.ipynb). | `notebooks/WWW/sparse_covariance_est.ipynb` | executed |
| [notebooks/www/sparse_solution](models/notebooks/www/sparse_solution.py) | Sparse points of a polyhedron with L1 and reweighted L1 heuristics (notebooks/WWW/sparse_solution.ipynb). | `notebooks/WWW/sparse_solution.ipynb` | executed |
| [notebooks/www/tv_inpainting](models/notebooks/www/tv_inpainting.py) | Total variation inpainting of a grey and of a color image (notebooks/WWW/tv_inpainting.ipynb). | `notebooks/WWW/tv_inpainting.ipynb` | executed |
| [notebooks/www/water_filling](models/notebooks/www/water_filling.py) | Water-filling, example 5.2 (notebooks/WWW/water_filling_BVex5.2.ipynb). | `notebooks/WWW/water_filling_BVex5.2.ipynb` | executed |
| [penalty_comp_cvx](models/penalty_comp_cvx.py) | Comparison of the L1, L2 and deadzone penalties (penalty_comp_cvx.py). | `penalty_comp_cvx.py` | executed |
| [qcqp](models/qcqp.py) | Convex quadratic program with three quadratic constraints (qcqp.py). | `qcqp.py` | executed |
| [relax_and_round](models/relax_and_round.py) | Least squares with binary variables: relaxation, rounding and the exact optimum (relax_and_round.py). | `relax_and_round.py` | executed |
| [routing](models/routing.py) | Routing of flows between all pairs of nodes with a fair utility (routing.ipynb). | `routing.ipynb` | executed |
| [sdp](models/sdp.py) | Eigenvalue bound over positive semidefinite, nonnegative matrices (sdp.py). | `sdp.py` | executed |
| [tsp_mip](models/tsp_mip.py) | Symmetric traveling salesman problem with position variables (tsp_mip.py). | `tsp_mip.py` | executed |

## Not translated

Same model as another file:

- `communications/*.py`: the notebooks of the same name in `notebooks/WWW`.
- `machine_learning/lasso_regression.py` and `ridge_regression.py`: the notebooks of the same name.
- `admm_lasso.py`: `consensus_admm.py`. `extensions/sudoku_admm.py`: `extensions/sudoku.py`.
- `notebooks/Non-Convex Extensions.ipynb`: `extensions/feature_selection.py`.
- `notebooks/Solver Tolerances.ipynb`: the L1 problem of `sparse_solution.ipynb`.
- `notebooks/WWW/tv_inpainting-Copy1.ipynb` and `alt_versions/inpaint.ipynb`: `tv_inpainting.ipynb`.
- `notebooks/WWW/OOCO.ipynb`: fragments of `flows/max_flow.py`.

No optimization model of their own:

- `notebooks/DCP.ipynb` and `DCPdebugging_*.ipynb`: curvature rules and error messages.
- `notebooks/Functions.ipynb` and `functions.py`: a table of functions.
- `notebooks/Solver Errors.ipynb`: a demonstration of solver failures.
- `notebooks/building_models_with_fast_compile_times.ipynb`: compares compile times of CVXPY.
- `advanced/numpy_test.py`, `advanced/test.py`, `extensions/mixed_integer`, `extensions/ncvx`: tests and library classes.
- `flows/create_graph.py`, `notebooks/simple_portfolio_data.py`, `nlp_examples/util_*.py`: data and helpers.
- `notebooks/WWW/consensus_opt.ipynb`: a template without data.
- `extensions/kmeans.py`: clustering with scikit-learn.

Other reasons:

- `QI_demo.py`: quantum relative entropy, which needs logarithms of matrix variables.
- `expr_trees/performance.py`: its infimum is not attained.
- `structured_prediction.ipynb`: the training by gradient descent; the two optimization models are translated.
- `routing.ipynb`: the second cell draws data for a grid but states no problem.

## Remarks on the originals

- `flows/commodity_flow.py`: both ends of an edge receive the same signed flow, so flow is created. Both this version
  and one that conserves flow are solved.
- `min_condition_number_by_scaling`: `>=` compares the matrices entry by entry where a matrix inequality is meant. The
  objective differs (1.510 and 3.080), the scaling found is the same. Both are recorded.
- `power_control.ipynb`: each interference gain is multiplied by the sum of all powers instead of one power. Both
  versions are solved.
- `sdp.py`: the text asks for the nearest matrix in the Frobenius norm, the code minimizes another expression. The code
  is translated.
- `ant_array_min_beamwidth`: the response is fixed at 1 degree instead of 0. The code is translated.
- `mpi_consensus_admm.py` draws new data in every iteration; here it is drawn once.
- `qcqp.py` has no seed and its random instances are often infeasible; the first feasible seed is used.

## License

Apache License 2.0, as the original; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
