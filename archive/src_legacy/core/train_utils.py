import copy
import numpy as np
import torch


def flatten_model_params(model: torch.nn.Module) -> np.ndarray:
    """Flatten trainable floating-point parameters of a model into a 1D float64 vector."""
    vecs = []
    for p in model.parameters():
        if p.is_floating_point():
            vecs.append(p.detach().cpu().reshape(-1).to(dtype=torch.float64).numpy())
    if not vecs:
        return np.zeros(1, dtype=np.float64)
    return np.concatenate(vecs, axis=0)



def FedAvg(w):
    """Uniform average over a list of model state_dicts."""
    if len(w) == 0:
        raise ValueError("FedAvg received an empty list of state_dicts.")
    equal_weights = np.ones(len(w), dtype=np.float64)
    return weighted_average(w, equal_weights)


def weighted_average(state_dicts, weights):
    if len(state_dicts) == 0:
        raise ValueError("weighted_average received an empty list of state_dicts.")
    if len(state_dicts) != len(weights):
        raise ValueError(
            f"State dict count ({len(state_dicts)}) does not match weight count ({len(weights)})."
        )

    expected_keys = set(state_dicts[0].keys())
    for idx, state in enumerate(state_dicts[1:], start=1):
        if set(state.keys()) != expected_keys:
            raise ValueError(f"State dict at index {idx} has mismatched parameter/buffer keys.")

    weights_array = np.asarray(weights, dtype=np.float64)
    if np.any(weights_array < 0):
        raise ValueError("Aggregation weights must be non-negative.")

    total_weight = float(np.sum(weights_array))
    if total_weight <= 0.0:
        raise ValueError("Sum of aggregation weights must be strictly positive.")

    normalized_weights = weights_array / total_weight
    avg_state = copy.deepcopy(state_dicts[0])

    for key in avg_state.keys():
        tensor = avg_state[key]
        if torch.is_floating_point(tensor):
            acc = torch.zeros_like(tensor, dtype=torch.float64)
            for state, weight in zip(state_dicts, normalized_weights):
                acc += state[key].to(dtype=torch.float64) * float(weight)
            avg_state[key] = acc.to(dtype=tensor.dtype)
        else:
            avg_state[key] = state_dicts[0][key].clone()

    return avg_state


