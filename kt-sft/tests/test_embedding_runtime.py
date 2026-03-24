import copy

import pytest
import torch

from ktransformers.util.embedding_runtime import (
    embed_input_ids,
    resolve_module_device,
    resolve_requested_device,
)


def test_resolve_requested_device_defaults_auto_to_cpu():
    assert resolve_requested_device("auto") == torch.device("cpu")


def test_resolve_module_device_prefers_module_weight_device():
    embedding = torch.nn.Embedding(8, 4)
    assert resolve_module_device(embedding) == torch.device("cpu")


def test_embed_input_ids_uses_embedding_device_on_cpu():
    embedding = torch.nn.Embedding(8, 4)
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    actual = embed_input_ids(embedding, input_ids, output_device="cpu")
    expected = embedding(input_ids)

    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_embed_input_ids_supports_mps_embedding_lookup():
    cpu_embedding = torch.nn.Embedding(8, 4)
    mps_embedding = copy.deepcopy(cpu_embedding).to("mps")
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    actual = embed_input_ids(mps_embedding, input_ids, output_device="mps")
    expected = cpu_embedding(input_ids)

    assert actual.device.type == "mps"
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_embed_input_ids_can_project_cpu_embedding_output_to_mps():
    embedding = torch.nn.Embedding(8, 4)
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long, device="mps")

    actual = embed_input_ids(embedding, input_ids, output_device="mps")
    expected = embedding(input_ids.cpu())

    assert actual.device.type == "mps"
    torch.testing.assert_close(actual.cpu(), expected)
