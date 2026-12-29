# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trace the prepared dense Trellis plan-handle op on CPU.

The example stubs ``torch.cuda.device`` and
``torch.cuda.is_current_stream_capturing``; no CUDA device is required.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.gemm.trellis_linear import api
from b12x.gemm.trellis_linear import _preparation as preparation
from b12x.gemm.trellis_linear._tuning import TUNING, TrellisQuery
from b12x.preparation import MemoryRequirements, Plan
from b12x.preparation.types import _Prepared

K, N, M = 128, 128, 4


class _NoopCudaDevice:
    """Type-preserving no-op replacement for torch.cuda.device.

    torch.cuda._utils checks isinstance(device, torch.cuda.device); a lambda
    replacement makes that internal probe raise TypeError during Dynamo tracing.
    """

    def __init__(self, _device: object) -> None:
        pass

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


def main() -> None:
    torch.cuda.device = _NoopCudaDevice
    torch.cuda.is_current_stream_capturing = lambda: False
    with FakeTensorMode(allow_non_fake_inputs=True):

        def tensor(*shape: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device="cuda")

        weight = SimpleNamespace(
            trellis=tensor(0, dtype=torch.int32),
            suh=tensor(K),
            svh=tensor(N),
            scale=tensor(4, dtype=torch.uint8),
            global_scale=tensor(1, dtype=torch.float32),
            workspace=tensor(8, dtype=torch.int32),
            in_features=K,
            out_features=N,
            params_dtype=torch.float16,
            trellis_bits=3,
            trellis_codebook="mul1",
            num_experts=1,
            weight_layout="trellis_t256",
            trellis_pair_kind=None,
            trellis_rate_axis=None,
        )
        query = TrellisQuery(
            max_rows=M,
            in_features=K,
            out_features=N,
            input_dtype="float16",
            compute_dtype="float16",
            output_dtype="float16",
            codebook="mul1",
            bits=3,
            weight_layout="native",
            output_mode="provided",
            c_tmp_mode="provided",
            transform_mode="supplied",
        )
        plan = Plan(
            contract=TUNING,
            query=query,
            _compile_jobs=lambda _config, _device: (),
            _memory_requirements=lambda _config, _device: MemoryRequirements(),
            _materialize=lambda _selection, _device: None,
            _device=torch.device("cuda", 0),
        )
        launch = SimpleNamespace(kernel=object(), c_tmp=tensor(64, dtype=torch.float32))
        state_args = dict(
            query=query,
            weight=weight,
            device=torch.device("cuda", 0),
            launch=launch,
            execution_lut=None,
            hadamard_128=lambda *_args: None,
            grid_cap=328,
            c_tmp_owner=None,
            plan_handle=plan.handle,
        )
        state = preparation._TrellisExecutionState(**state_args)
        object.__setattr__(
            plan,
            "_prepared",
            _Prepared(
                state=state,
                selection=None,
                programs=frozenset(),
                retained=None,
                owners=(),
                closers=(),
                device=SimpleNamespace(ordinal=0),
            ),
        )
        x = tensor(M, K)
        output = tensor(M, N)

        def forward(source: torch.Tensor) -> torch.Tensor:
            return api.run(source, plan=plan, output=output)

        exported = torch._dynamo.export(forward)(x)
        result = exported.graph_module(x)

    op = torch.ops.b12x.trellis_dense_run.default
    calls = [
        node
        for node in exported.graph_module.graph.nodes
        if node.op == "call_function" and node.target is op
    ]
    assert len(calls) == 1
    assert "data_ptr" not in str(exported.graph_module.graph)
    assert result.shape == (M, N)
    assert result.dtype == torch.float16
    print("full-graph trace emitted b12x::trellis_dense_run once")
    print(f"fake output: shape={tuple(result.shape)}, dtype={result.dtype}")
    print("compiled kernel stub was not touched")


if __name__ == "__main__":
    main()
