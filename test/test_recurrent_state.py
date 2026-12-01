"""Recurrent state API: processing a sequence in pieces must match processing it at once."""

import pytest
import torch

from tirex2.model.component.scaler import Scaler

_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="device requires a GPU")
RECIPE = ["small_mlstm", "small_slstm"]
# the CUDA kernels compute in bfloat16
TOLERANCES = {"cpu": dict(rtol=1e-4, atol=1e-4), "cuda": dict(rtol=3e-2, atol=3e-2)}
SPLITS = [1, 2, 4]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=_needs_gpu)])
def model(request, build_small_model):
    torch.manual_seed(0)
    return build_small_model(request.param, recipe=RECIPE).eval()


def _tolerance(model) -> dict:
    return TOLERANCES[model.device]


def _tokens(model, n_tokens: int = sum(SPLITS)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokens of one target and two covariates in a single group."""
    tokens = torch.randn(3, n_tokens, model.embedding_dim, device=model.device)
    group_vector = torch.ones(3, device=model.device)
    target_mask = torch.tensor([True, False, False], device=model.device)
    return tokens, group_vector, target_mask


def _assert_states_close(states, expected_states, tolerance):
    assert len(states) == len(expected_states)
    for state, expected_state in zip(states, expected_states, strict=True):
        assert isinstance(state, tuple)
        for s, expected_s in zip(state, expected_state, strict=True):
            torch.testing.assert_close(s, expected_s, **tolerance)


@torch.inference_mode()
def test_cell_zero_state_matches_stateless_forward(model):
    x = model.stack[0].time_mixer.norm_lstm(_tokens(model)[0])
    for block in model.stack:
        cell = block.time_mixer.fwd_cell
        expected, no_state = cell(x)
        out, state = cell(x, state=cell._zero_state(x.shape[0], x))

        assert no_state is None and state is not None
        torch.testing.assert_close(out, expected, **_tolerance(model))


@torch.inference_mode()
def test_slstm_steps_match_full_forward(model):
    cell = model.stack[1].time_mixer.fwd_cell
    x = _tokens(model)[0]
    expected, expected_state = cell(x, state=cell._zero_state(x.shape[0], x))

    outputs, state = [], None
    for token in x.split(1, dim=1):
        output, step_state = cell.step(token, slstm_state=state)
        outputs.append(output)
        state = step_state["slstm_state"]

    torch.testing.assert_close(torch.cat(outputs, dim=1), expected, **_tolerance(model))
    torch.testing.assert_close(state, expected_state, **_tolerance(model))


@torch.inference_mode()
def test_stack_forward_with_state_matches_causal_forward(model):
    tokens, group_vector, target_mask = _tokens(model)
    # without known covariates every variate runs forward in time only
    for expected in model._forward_layerwise(tokens, group_vector, target_mask, torch.zeros_like(target_mask)):
        pass

    out, states = model.forward_stack_with_state(tokens, group_vector, target_mask)

    torch.testing.assert_close(out, expected, **_tolerance(model))
    assert len(states) == len(model.stack)


@torch.inference_mode()
def test_stack_forward_with_state_can_be_split(model):
    tokens, group_vector, target_mask = _tokens(model)
    expected, expected_states = model.forward_stack_with_state(tokens, group_vector, target_mask)

    outs, states = [], None
    for piece in tokens.split(SPLITS, dim=1):
        out, states = model.forward_stack_with_state(piece, group_vector, target_mask, states)
        outs.append(out)

    torch.testing.assert_close(torch.cat(outs, dim=1), expected, **_tolerance(model))
    _assert_states_close(states, expected_states, _tolerance(model))


@torch.inference_mode()
def test_stack_forward_with_state_does_not_modify_states(model):
    tokens, group_vector, target_mask = _tokens(model)
    _, states = model.forward_stack_with_state(tokens[:, :2], group_vector, target_mask)
    snapshot = [tuple(s.clone() for s in state) for state in states]

    model.forward_stack_with_state(tokens[:, 2:], group_vector, target_mask, states)

    _assert_states_close(states, snapshot, dict(rtol=0, atol=0))


@torch.inference_mode()
def test_embed_and_decode_shapes(model):
    patches = torch.randn(3, 5, model.input_patch_size, device=model.device)
    patches[0, 0] = torch.nan

    tokens = model._embed(patches)
    pred = model._decode(tokens)

    assert tokens.shape == (3, 5, model.embedding_dim)
    assert pred.shape == (3, model.num_quantiles, 5, model.output_patch_size)
    assert not torch.isnan(pred).any()


@torch.inference_mode()
def test_decode_matches_stack_output(model):
    tokens, group_vector, target_mask = _tokens(model)
    known_covariate_mask = torch.zeros_like(target_mask)
    for hidden in model._forward_layerwise(tokens, group_vector, target_mask, known_covariate_mask):
        pass

    expected = model._split_quantiles(model._build_stack_fn(group_vector, target_mask, known_covariate_mask)(tokens))

    torch.testing.assert_close(model._decode(hidden), expected)


@pytest.mark.parametrize("binaryaware", [True, False])
@pytest.mark.parametrize("use_arcsinh", [True, False])
def test_scale_with_reuses_statistics(binaryaware, use_arcsinh):
    scaler = Scaler(use_arcsinh=use_arcsinh, binaryaware=binaryaware)
    x = torch.stack([torch.linspace(-5.0, 20.0, 12), torch.tensor([0.0, 1.0] * 6), torch.randn(12)])
    x[2, 3] = torch.nan

    scaled, loc_scale = scaler.scale(x)

    torch.testing.assert_close(scaler.scale_with(x[:, 5:], loc_scale), scaled[:, 5:], equal_nan=True)
