import torch

from src.amplification.amplify import amplify_activation


def test_amplify_activation_identity():
    z = torch.tensor([1.0, -2.0, 0.5])
    v = torch.tensor([0.5, 0.5, 0.5])
    out = amplify_activation(z, v, alpha=0.0, beta=0.01)
    assert torch.allclose(out, z)


def test_amplify_activation_expected():
    z = torch.tensor([3.0, 4.0])  # ||z|| = 5
    v = torch.tensor([0.0, 2.0])  # ||v|| = 2
    alpha = 0.5
    beta = 1.0
    scale = beta * (5.0 / 2.0)
    expected = (1 - alpha) * z + alpha * scale * v
    out = amplify_activation(z, v, alpha=alpha, beta=beta, intervention="convex")
    assert torch.allclose(out, expected)


def test_rescale_only_control_is_beta_zero():
    z = torch.tensor([3.0, 4.0])
    v = torch.tensor([0.0, 2.0])
    out = amplify_activation(z, v, alpha=0.3, beta=0.0, intervention="convex")
    assert torch.allclose(out, 0.7 * z)


def test_additive_is_default_and_ignores_beta():
    z = torch.tensor([3.0, 4.0])  # ||z|| = 5
    v = torch.tensor([0.0, 2.0])  # unit direction (0, 1)
    expected = z + 0.5 * 5.0 * torch.tensor([0.0, 1.0])
    assert torch.allclose(amplify_activation(z, v, alpha=0.5), expected)
    assert torch.allclose(amplify_activation(z, v, alpha=0.5, beta=0.01), expected)
    # Doesn't shrink z: the component orthogonal to v is untouched.
    assert torch.allclose(amplify_activation(z, v, alpha=-0.3)[0], z[0])


def test_additive_uses_per_sample_norm_for_4d():
    z = torch.zeros(2, 1, 2, 2)
    z[0, 0, 0, 0] = 1.0   # ||z_0|| = 1
    z[1, 0, 0, 0] = 10.0  # ||z_1|| = 10
    v = torch.tensor([0.0, 0.0, 0.0, 3.0])
    out = amplify_activation(z, v, alpha=0.2).view(2, -1)
    assert torch.allclose(out[:, 3], torch.tensor([0.2, 2.0]))
    assert torch.allclose(out[:, 0], torch.tensor([1.0, 10.0]))


def test_unknown_intervention_rejected():
    import pytest

    with pytest.raises(ValueError):
        amplify_activation(torch.ones(2), torch.ones(2), alpha=0.1, intervention="multiply")


def test_random_directions_like_matches_norm_and_is_seeded():
    import numpy as np
    from src.amplification.amplify import random_directions_like

    v = np.arange(1, 65, dtype=np.float32)
    a = random_directions_like(v, k=3, seed=7)
    b = random_directions_like(v, k=3, seed=7)
    assert len(a) == 3
    for r, r2 in zip(a, b):
        assert r.shape == v.shape
        assert np.isclose(np.linalg.norm(r), np.linalg.norm(v), rtol=1e-5)
        assert np.array_equal(r, r2)
    assert not np.allclose(a[0], a[1])


def test_summarize_controls_differences():
    from src.amplification.amplify import summarize_controls

    def run(moves, accs):
        return {
            "results": {a: {"move_change_rate": m} for a, m in moves.items()},
            "eval": {"alpha_results": {a: {"accuracy": x} for a, x in accs.items()}},
        }

    concept = run({"0.2": 0.40}, {"0.2": 0.55})
    randoms = [run({"0.2": 0.30}, {"0.2": 0.60}), run({"0.2": 0.50}, {"0.2": 0.50})]
    rescale = run({"0.2": 0.38}, {"0.2": 0.55})
    s = summarize_controls(concept, randoms, rescale)["0.2"]
    assert s["move_change"]["random_mean"] == 0.40
    assert abs(s["move_change"]["concept_minus_random"]) < 1e-12
    assert abs(s["move_change"]["concept_minus_rescale"] - 0.02) < 1e-12
    assert s["accuracy"]["random_n"] == 2
    assert abs(s["accuracy"]["concept_minus_rescale"]) < 1e-12
