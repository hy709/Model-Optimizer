# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU unit tests for GPTQ utilities and scale_algorithm wiring."""

import copy
from unittest.mock import create_autospec

import pytest
import torch
from pydantic import ValidationError

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.model_calib as model_calib_module
from modelopt.torch.quantization.config import (
    GPTQCalibConfig,
    LocalHessianCalibConfig,
    MaxCalibConfig,
    MseCalibConfig,
)
from modelopt.torch.quantization.model_calib import gptq
from modelopt.torch.quantization.utils.calib_utils import update_hessian


def test_update_hessian():
    """Test for update_hessian function with both random and known inputs."""
    # Test 1: Random input - general functionality test
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 3
    features = 4
    input_tensor = torch.randn(batch_size, seq_len, features, dtype=torch.float32)

    hessian = torch.zeros(features, features, dtype=torch.float32)
    n_samples = 0

    updated_hessian, new_n_samples = update_hessian(input_tensor, hessian, n_samples)

    # Verify output shape
    assert updated_hessian.shape == (features, features), (
        f"Expected hessian shape ({features}, {features}), got {updated_hessian.shape}"
    )

    # Verify sample count is updated correctly (incremented by total tokens = batch * seq_len)
    expected_n_samples = batch_size * seq_len
    assert new_n_samples == expected_n_samples, (
        f"Expected n_samples={expected_n_samples}, got {new_n_samples}"
    )

    # Verify hessian is not all zeros after update
    assert not torch.allclose(updated_hessian, torch.zeros_like(updated_hessian)), (
        "Hessian should not be all zeros after update"
    )

    # Verify hessian is symmetric (should be for outer product X @ X.T)
    assert torch.allclose(updated_hessian, updated_hessian.t()), "Hessian should be symmetric"

    # Test 2: Known input - verify correct hessian calculation
    batch_size = 6
    seq_len = 2
    features = 2
    input_tensor = torch.ones(batch_size, seq_len, features, dtype=torch.float32)

    hessian = torch.zeros(features, features, dtype=torch.float32)
    n_samples = 0

    updated_hessian, new_n_samples = update_hessian(input_tensor, hessian, n_samples)

    # Manual calculation:
    # input_flat shape: (features, batch*seq) = (2, 12), all ones
    # n_samples = batch * seq = 12 (token count after flattening)
    # scaled_input = sqrt(2/12) * ones(2, 12)
    # outer_product = (2/12) * ones(2,12) @ ones(12,2) = [[2,2], [2,2]]
    expected_n_samples = batch_size * seq_len  # 12 tokens
    expected_hessian = torch.ones(features, features, dtype=torch.float32) * 2.0

    assert torch.allclose(updated_hessian, expected_hessian, atol=1e-5), (
        f"Expected hessian {expected_hessian}, got {updated_hessian}"
    )
    assert new_n_samples == expected_n_samples

    # Test 3: Accumulated hessians - verify equivalence
    # Processing [6,2,2] in one step should equal processing [2,2,2] three times
    seq_len = 2
    features = 2

    # Process in 3 steps of batch_size=2 (4 tokens each, 12 total)
    hessian_accumulated = torch.zeros(features, features, dtype=torch.float32)
    n_samples_accumulated = 0

    for _ in range(3):
        input_batch = torch.ones(2, seq_len, features, dtype=torch.float32)
        hessian_accumulated, n_samples_accumulated = update_hessian(
            input_batch, hessian_accumulated, n_samples_accumulated
        )

    # Verify that accumulated result matches single-step result from Test 2
    assert torch.allclose(hessian_accumulated, updated_hessian, atol=1e-5), (
        f"Accumulated hessian should match single-step: expected {updated_hessian}, got {hessian_accumulated}"
    )
    assert torch.allclose(hessian_accumulated, expected_hessian, atol=1e-5), (
        f"Accumulated hessian should match expected: expected {expected_hessian}, got {hessian_accumulated}"
    )
    # 3 batches * 2 batch_size * 2 seq_len = 12 tokens
    assert n_samples_accumulated == 12, f"Expected n_samples=12, got {n_samples_accumulated}"


def test_update_hessian_zero_token_input_noops():
    """Empty activations must not mutate the Hessian or sample count."""
    features = 4
    hessian = torch.eye(features, dtype=torch.float32)
    expected_hessian = hessian.clone()
    n_samples = 7

    updated_hessian, new_n_samples = update_hessian(
        torch.empty(0, features, dtype=torch.float32), hessian, n_samples
    )

    assert updated_hessian is hessian
    assert new_n_samples == n_samples
    torch.testing.assert_close(hessian, expected_hessian)


class TestGPTQScaleAlgorithmConfig:
    """Tests for GPTQCalibConfig.scale_algorithm validation and dump shape."""

    def test_default_is_max(self):
        cfg = GPTQCalibConfig()
        assert isinstance(cfg.scale_algorithm, MaxCalibConfig)
        assert cfg.scale_algorithm.method == "max"
        assert cfg.model_dump()["scale_algorithm"] == {"method": "max"}

    @pytest.mark.parametrize(
        ("method", "config_type"),
        [
            ("max", MaxCalibConfig),
            ("mse", MseCalibConfig),
            ("local_hessian", LocalHessianCalibConfig),
        ],
    )
    def test_accepted_scale_algorithms(self, method, config_type):
        cfg = GPTQCalibConfig(scale_algorithm={"method": method})
        assert isinstance(cfg.scale_algorithm, config_type)

    def test_unsupported_scale_algorithm_rejected(self):
        with pytest.raises(ValidationError):
            GPTQCalibConfig(scale_algorithm={"method": "smoothquant"})

    def test_scale_algorithm_preserves_sparse_options(self):
        cfg = GPTQCalibConfig(scale_algorithm={"method": "mse", "fp8_scale_sweep": True})
        assert cfg.model_dump()["scale_algorithm"] == {
            "method": "mse",
            "fp8_scale_sweep": True,
        }


class TestGPTQScaleAlgorithmDispatch:
    """Verify gptq() routes scale setting through _run_weight_scale_calibration."""

    @pytest.mark.parametrize(
        ("scale_algorithm", "expected_calib", "expected_kwargs"),
        [
            (None, "max_calibrate", {}),
            ({"method": "max"}, "max_calibrate", {}),
            (
                {"method": "mse", "fp8_scale_sweep": True},
                "mse_calibrate",
                {"fp8_scale_sweep": True},
            ),
            (
                {"method": "local_hessian", "block_size": 8},
                "local_hessian_calibrate",
                {"block_size": 8},
            ),
        ],
    )
    def test_dispatches_scale_algorithm(
        self, monkeypatch, scale_algorithm, expected_calib, expected_kwargs
    ):
        calibrate = create_autospec(getattr(model_calib_module, expected_calib))
        monkeypatch.setattr(model_calib_module, expected_calib, calibrate)

        # Skip the Hessian / weight-update path; this test only covers scale dispatch.
        monkeypatch.setattr(model_calib_module, "is_quantized_linear", lambda _m: False)

        model = torch.nn.Linear(4, 4)
        gptq(model, forward_loop=lambda m: m(torch.randn(2, 4)), scale_algorithm=scale_algorithm)

        calibrate.assert_called_once()
        _, kwargs = calibrate.call_args
        assert kwargs["forward_loop"] is not None
        for key, value in expected_kwargs.items():
            assert kwargs[key] == value


def test_gptq_mse_scale_algorithm_smoke_cpu():
    """End-to-end GPTQ with mse scale setting on a tiny Linear (no Hub weights)."""
    torch.manual_seed(0)
    dim = 32
    model = torch.nn.Linear(dim, dim)
    x = torch.randn(4, dim)
    original_weight = model.weight.data.clone()

    quant_cfg = copy.deepcopy(mtq.INT8_WEIGHT_ONLY_CFG)
    quant_cfg["algorithm"] = {
        "method": "gptq",
        "block_size": 16,
        "perc_damp": 0.1,
        "scale_algorithm": {"method": "mse"},
    }

    mtq.quantize(model, quant_cfg, forward_loop=lambda m: m(x))

    amax = model.weight_quantizer.amax
    assert amax is not None
    assert torch.all(amax > 0)
    # GPTQ updates weights in place to compensate quantization error.
    assert not torch.allclose(model.weight.data, original_weight)
