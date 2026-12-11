from .chi2_ot import (
    aggregate_with_local_bn,
    build_common_grad_cost_matrix,
    chi2_ot_aggregate_models,
    compute_common_point_gradient,
    solve_chi2_ot_plan,
    vectorized_aggregate_models,
)
from .head_bv import (
    compute_model_conservation_error,
    get_head_param_keys,
    head_bv_aggregate_models,
    solve_head_bv_row_kkt,
    solve_head_bv_weights,
)
from .head_reot import head_reot_aggregate_models
from .layer_reot import (
    compute_block_relative_cost,
    group_param_keys_by_block,
    layer_reot_aggregate_models,
)
from .pfedccg import (
    build_S_from_1_minus_js,
    build_S_from_head_cosine,
    optimize_W_l2,
    optimize_W_l2_from_S,
    pfedccg_aggregate_models,
    pfedccg_alpha_schedule,
)
from .pfedgraph import (
    compute_pfedgraph_cosine_diff,
    pfedgraph_aggregate_models,
    solve_pfedgraph_matrix,
)
from .rev_entropic_ot import (
    build_centered_model_cosine_cost,
    rev_entropic_ot_aggregate_models,
    solve_reversible_sinkhorn,
)
from .tca import (
    build_cost_matrix,
    build_variance_vector,
    compute_tca_diagnostics,
    estimate_q,
    flatten_model_params,
    lazy_calibrate,
    plan_curvature,
    solve_tca_plan,
    tca_aggregate_models,
)

__all__ = [
    "flatten_model_params",
    "estimate_q",
    "build_variance_vector",
    "build_cost_matrix",
    "compute_tca_diagnostics",
    "solve_tca_plan",
    "plan_curvature",
    "lazy_calibrate",
    "tca_aggregate_models",
    "build_S_from_1_minus_js",
    "build_S_from_head_cosine",
    "optimize_W_l2",
    "optimize_W_l2_from_S",
    "pfedccg_alpha_schedule",
    "pfedccg_aggregate_models",
    "compute_common_point_gradient",
    "build_common_grad_cost_matrix",
    "solve_chi2_ot_plan",
    "aggregate_with_local_bn",
    "chi2_ot_aggregate_models",
    "vectorized_aggregate_models",
    "compute_pfedgraph_cosine_diff",
    "solve_pfedgraph_matrix",
    "pfedgraph_aggregate_models",
    "build_centered_model_cosine_cost",
    "solve_reversible_sinkhorn",
    "rev_entropic_ot_aggregate_models",
    "group_param_keys_by_block",
    "compute_block_relative_cost",
    "layer_reot_aggregate_models",
    "get_head_param_keys",
    "solve_head_bv_row_kkt",
    "solve_head_bv_weights",
    "compute_model_conservation_error",
    "head_bv_aggregate_models",
    "head_reot_aggregate_models",
]




