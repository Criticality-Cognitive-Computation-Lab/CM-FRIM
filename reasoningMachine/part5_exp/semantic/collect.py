"""
Collection module: runs forward pass on data and collects per-frame extended states.

Delegates to sequence_evaluate_extended (part3_model.train) which returns numpy
arrays of c_k, tau_k, h_t, mu, omega, labels, m_t, kappa_t, s_t, f_t, legal_t.
"""


def collect_extended_states(model, dataloader, device, max_frames=None):
    """Collect per-frame extended states by running forward pass."""
    from part3_model.train import sequence_evaluate_extended
    return sequence_evaluate_extended(model, dataloader, device, max_frames)
