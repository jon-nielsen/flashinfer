"""CPU contracts for the plan-handle dense Trellis op."""

from __future__ import annotations

import multiprocessing as mp
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import FakeTensorMode

import b12x.preparation.types as preparation_types
from b12x.gemm.trellis_linear import api as trellis_api
from b12x.gemm.trellis_linear import _preparation as trellis_preparation
from b12x.gemm.trellis_linear._tuning import TUNING, TrellisQuery
from b12x.moe._shared.kernels.w4a16.kernel import execution
from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch
from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
from b12x.preparation import MemoryRequirements, Plan, PreparationSession
from b12x.preparation.device import DetectedDevice
from b12x.preparation.types import DeviceIdentity, Selection, _Prepared

pytestmark = pytest.mark.cpu_only

K, N, M = 128, 128, 4
GRID_CAP = 328
SCRATCH_NAMES = (
    "gemm_output",
    "input_f16",
    "rotated_f16",
    "rotated_compute",
    "gemm_output_f16",
    "output_f16",
)


class _NoopCudaDevice:
    """Type-preserving no-op replacement for torch.cuda.device.

    torch.cuda._utils uses ``isinstance(device, torch.cuda.device)``; a lambda
    replacement makes that internal probe raise TypeError during Dynamo tracing.
    """

    def __init__(self, _device: object) -> None:
        pass

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _cpu_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device", _NoopCudaDevice)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


class _UnavailableKernel:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"compiled kernel was touched while tracing: {name}")


class _PlanHolder:
    def __init__(self, plan: Plan) -> None:
        self.plan = plan
        self.handle = plan.handle


def _hadamard(inp: torch.Tensor, out: torch.Tensor, *_args: object) -> None:
    out.copy_(inp)


def _weight(device: str = "cuda", dtype: torch.dtype = torch.float16):
    def tensor(*shape: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    return PreparedTrellis256DenseWeight(
        trellis=torch.empty(0, dtype=torch.int32, device=device),
        suh=tensor(K),
        svh=tensor(N),
        scale=tensor(4, dtype=torch.uint8),
        global_scale=tensor(1, dtype=torch.float32),
        workspace=tensor(8, dtype=torch.int32),
        in_features=K,
        out_features=N,
        params_dtype=dtype,
        trellis_bits=3,
        trellis_codebook="mul1",
    )


def _query(
    *,
    output_mode: str = "provided",
    provided: tuple[str, ...] = (),
    dtype: torch.dtype = torch.float16,
) -> TrellisQuery:
    dtype_name = "float16" if dtype == torch.float16 else "bfloat16"
    return TrellisQuery(
        max_rows=M,
        in_features=K,
        out_features=N,
        input_dtype=dtype_name,
        compute_dtype=dtype_name,
        output_dtype=dtype_name,
        codebook="mul1",
        bits=3,
        weight_layout="native",
        output_mode=output_mode,
        c_tmp_mode="provided",
        transform_mode="supplied",
        **{f"{name}_provided": name in provided for name in SCRATCH_NAMES},
    )


def _make_plan(query: TrellisQuery, *, shared: bool = False) -> Plan:
    return Plan(
        contract=TUNING,
        query=query,
        shared=shared,
        _compile_jobs=lambda _config, _device: (),
        _memory_requirements=lambda _config, _device: MemoryRequirements(),
        _materialize=lambda _selection, _device: None,
        _device=torch.device("cuda", 0),
    )


def _install_prepared(plan: Plan, state) -> _Prepared:
    prepared = _Prepared(
        state=state,
        selection=Selection(
            component_id=plan.component_id,
            query=plan.query,
            config=None,
            source="default",
        ),
        programs=frozenset(),
        retained=None,
        owners=(),
        closers=(),
        device=DetectedDevice(
            ordinal=0,
            identity=DeviceIdentity(
                vendor="nvidia",
                compute_capability=(12, 0),
                sm_count=170,
                product_name="cpu-test-sm120",
            ),
        ),
    )
    object.__setattr__(plan, "_prepared", prepared)
    return prepared


def _scratch(
    device: str,
    dtype: torch.dtype,
    names: tuple[str, ...] = SCRATCH_NAMES,
) -> dict[str, torch.Tensor]:
    result = {}
    for name in names:
        if name in ("gemm_output", "gemm_output_f16", "output_f16"):
            shape = (M, N)
        else:
            shape = (M, K)
        tensor_dtype = (
            torch.float16
            if name in ("input_f16", "rotated_f16", "gemm_output_f16", "output_f16")
            else dtype
        )
        result[name] = torch.zeros(shape, dtype=tensor_dtype, device=device)
    return result


def _prepared_case(
    *,
    output_mode: str = "provided",
    provided: tuple[str, ...] = (),
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    shared: bool = False,
):
    query = _query(output_mode=output_mode, provided=provided, dtype=dtype)
    plan = _make_plan(query, shared=shared)
    weight = _weight(device=device, dtype=dtype)
    launch = _W4A16GemmLaunch(
        kernel=_UnavailableKernel(),
        c_tmp=torch.zeros(64, dtype=torch.float32, device=device),
    )
    state_args = dict(
        query=query,
        weight=weight,
        device=torch.device(device, 0) if device == "cuda" else torch.device(device),
        launch=launch,
        execution_lut=None,
        hadamard_128=_hadamard,
        grid_cap=GRID_CAP,
        c_tmp_owner=None,
        plan_handle=plan.handle,
    )
    state = trellis_preparation._TrellisExecutionState(**state_args)
    prepared = _install_prepared(plan, state)
    output = (
        None
        if output_mode == "functional"
        else torch.zeros(M, N, dtype=dtype, device=device)
    )
    return SimpleNamespace(
        plan=plan,
        prepared=prepared,
        state=state,
        weight=weight,
        launch=launch,
        x=torch.zeros(M, K, dtype=dtype, device=device),
        output=output,
        scratch=_scratch(device, dtype, provided),
    )


def test_prepared_plan_trace_emits_one_plan_handle_op() -> None:
    with FakeTensorMode(allow_non_fake_inputs=True):
        case = _prepared_case()

        def forward(source: torch.Tensor) -> torch.Tensor:
            return trellis_api.run(source, plan=case.plan, output=case.output)

        exported = torch._dynamo.export(forward)(case.x)
        result = exported.graph_module(case.x)

    op = torch.ops.b12x.trellis_dense_run.default
    calls = [
        node
        for node in exported.graph_module.graph.nodes
        if node.op == "call_function" and node.target is op
    ]
    assert len(calls) == 1
    assert calls[0].args[-1] == case.plan.handle
    assert "data_ptr" not in str(exported.graph_module.graph)
    assert result.shape == (M, N)
    assert result.dtype == torch.float16


def test_fake_shape_and_dtype_for_functional_out_and_workspace_variants() -> None:
    variants = (
        ("functional", "functional", (), torch.float16, "trellis_dense_run_functional"),
        ("out", "provided", (), torch.float16, "trellis_dense_run"),
        (
            "functional_workspace",
            "functional",
            SCRATCH_NAMES,
            torch.float16,
            "trellis_dense_run_functional_workspace",
        ),
        (
            "partial_workspace",
            "provided",
            ("gemm_output", "rotated_f16"),
            torch.float16,
            "trellis_dense_run_workspace",
        ),
        (
            "out_workspace",
            "provided",
            SCRATCH_NAMES,
            torch.bfloat16,
            "trellis_dense_run_workspace",
        ),
    )
    for name, output_mode, provided, dtype, op_name in variants:
        torch._dynamo.reset()
        with FakeTensorMode(allow_non_fake_inputs=True):
            case = _prepared_case(
                output_mode=output_mode, provided=provided, dtype=dtype
            )

            def forward(source: torch.Tensor) -> torch.Tensor:
                return trellis_api.run(
                    source, plan=case.plan, output=case.output, **case.scratch
                )

            exported = torch._dynamo.export(forward)(case.x)
            result = exported.graph_module(case.x)

        op = getattr(torch.ops.b12x, op_name).default
        calls = [
            node
            for node in exported.graph_module.graph.nodes
            if node.op == "call_function" and node.target is op
        ]
        assert len(calls) == 1, name
        assert result.shape == (M, N), name
        assert result.dtype == dtype, name


def _check_op_body_runs_eager_chain_on_runtime_tensors(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    calls = []

    def recorder(x, prepared_dense, **kwargs):
        calls.append((x, prepared_dense, kwargs))
        if kwargs["rotated_f16"] is not None:
            kwargs["rotated_f16"].copy_(x)
        if kwargs["gemm_output"] is not None:
            kwargs["gemm_output"].copy_(x[:, :N])
        if kwargs["output"] is not None:
            kwargs["output"].copy_(x[:, :N] + 1)
        return kwargs["output"]

    monkeypatch.setattr(execution, "_run_trellis256_dense_current_device", recorder)
    case = _prepared_case(device="cpu", provided=SCRATCH_NAMES)
    lut = torch.zeros(1, dtype=torch.int32)
    object.__setattr__(case.state, "execution_lut", lut)
    monkeypatch.setattr(
        trellis_api,
        "require_prepared",
        lambda plan, _component, _device=None: plan._prepared.state,
    )
    monkeypatch.setattr(
        trellis_preparation,
        "require_prepared",
        lambda plan, _component, _device=None: plan._prepared.state,
    )

    def forward(source: torch.Tensor) -> torch.Tensor:
        return trellis_api.run(
            source, plan=case.plan, output=case.output, **case.scratch
        )

    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=False)
    result = compiled(case.x)

    assert result is case.output
    assert len(calls) == 1
    x, weight, kwargs = calls[0]
    assert x is case.x
    assert weight is not case.weight
    for name in ("trellis", "suh", "svh", "scale", "global_scale", "workspace"):
        assert getattr(weight, name).data_ptr() == getattr(case.weight, name).data_ptr()
    assert kwargs["launch"].c_tmp.data_ptr() == case.launch.c_tmp.data_ptr()
    assert kwargs["launch"].kernel is case.launch.kernel
    assert kwargs["grid_cap"] == GRID_CAP
    assert kwargs["execution_lut"].data_ptr() == lut.data_ptr()
    assert kwargs["hadamard_128"] is _hadamard
    assert kwargs["stream"] is None
    for name, value in case.scratch.items():
        assert kwargs[name].data_ptr() == value.data_ptr()
    assert kwargs["output"].data_ptr() == case.output.data_ptr()


def test_op_body_runs_eager_chain_on_runtime_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _check_op_body_runs_eager_chain_on_runtime_tensors(monkeypatch, "eager")


def test_op_body_runs_inductor_chain_on_runtime_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _check_op_body_runs_eager_chain_on_runtime_tensors(monkeypatch, "inductor")


def test_closed_plan_raises_on_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preparation_types, "_LAZY_PREPARER", None)
    with FakeTensorMode(allow_non_fake_inputs=True):
        case = _prepared_case()

        def forward(source: torch.Tensor) -> torch.Tensor:
            return trellis_api.run(source, plan=case.plan, output=case.output)

        exported = torch._dynamo.export(forward)(case.x)
        assert exported.graph_module(case.x).shape == (M, N)
        session = PreparationSession(
            device=DetectedDevice(ordinal=None, identity=None),
            autotune=False,
            compile_workers=0,
            reclaim_programs=False,
        )
        session._plans[case.plan] = None
        session.release(case.plan)
        assert case.prepared.closed
        assert case.plan._prepared is None
        # The fake validates the handle without requiring a prepared payload.
        assert exported.graph_module(case.x).shape == (M, N)
        with pytest.raises(
            RuntimeError, match="^gemm\\.trellis_linear plan is not prepared$"
        ):
            trellis_preparation._run_dense_op(
                case.plan.handle,
                case.x,
                case.weight.trellis,
                case.weight.suh,
                case.weight.svh,
                case.weight.scale,
                case.weight.global_scale,
                case.weight.workspace,
                case.launch.c_tmp,
                None,
                output=case.output,
            )
        session.close()


def test_shared_payload_uses_caller_plan_handle() -> None:
    with FakeTensorMode(allow_non_fake_inputs=True):
        owner = _prepared_case(shared=True)
        alias = _make_plan(owner.plan.query, shared=True)
        # This is the payload alias installed by PreparationSession._alias_shared.
        object.__setattr__(alias, "_prepared", owner.prepared)
        owner.prepared.users.append(alias)
        assert alias.prepared is owner.prepared

        def forward(source: torch.Tensor) -> torch.Tensor:
            return trellis_api.run(source, plan=alias, output=owner.output)

        exported = torch._dynamo.export(forward)(owner.x)
        op = torch.ops.b12x.trellis_dense_run.default
        calls = [
            node
            for node in exported.graph_module.graph.nodes
            if node.op == "call_function" and node.target is op
        ]
        assert len(calls) == 1
        assert calls[0].args[-1] == alias.handle
        assert calls[0].args[-1] != owner.plan.handle
        assert owner.state.plan_handle == owner.plan.handle

        def direct(source: torch.Tensor) -> torch.Tensor:
            return owner.state.run(source, output=owner.output)

        direct_exported = torch._dynamo.export(direct)(owner.x)
        direct_calls = [
            node
            for node in direct_exported.graph_module.graph.nodes
            if node.op == "call_function" and node.target is op
        ]
        assert len(direct_calls) == 1
        assert direct_calls[0].args[-1] == owner.plan.handle


def test_wrong_component_handle_is_rejected_by_fake() -> None:
    foreign = Plan(
        contract=SimpleNamespace(component_id="gemm.foreign"),
        query=_query(),
        _compile_jobs=lambda _config, _device: (),
        _memory_requirements=lambda _config, _device: MemoryRequirements(),
        _materialize=lambda _selection, _device: None,
    )
    with FakeTensorMode(allow_non_fake_inputs=True):
        case = _prepared_case()

        def forward(source: torch.Tensor) -> torch.Tensor:
            return case.state.run(
                source, output=case.output, plan_handle=foreign.handle
            )

        with pytest.raises(
            (ValueError, RuntimeError), match="requires a gemm.trellis_linear Plan"
        ):
            torch._dynamo.export(forward)(case.x)


def test_eager_arguments_are_unchanged_and_low_level_compile_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def recorder(x, prepared_dense, **kwargs):
        calls.append((x, prepared_dense, kwargs))
        return kwargs["output"]

    monkeypatch.setattr(execution, "_run_trellis256_dense_current_device", recorder)
    with FakeTensorMode(allow_non_fake_inputs=True):
        case = _prepared_case()
        result = trellis_api.run(
            case.x, plan=case.plan, output=case.output, **case.scratch
        )
        assert result is case.output
        assert len(calls) == 1
        x, weight, kwargs = calls[0]
        assert x is case.x
        assert weight is case.weight
        assert kwargs["output"] is case.output
        assert kwargs["gemm_output"] is None
        assert kwargs["rotated_f16"] is None
        assert kwargs["hadamard_128"] is _hadamard

        def direct(source: torch.Tensor) -> torch.Tensor:
            return execution.run_trellis256_dense(
                source,
                case.weight,
                launch=case.launch,
                execution_lut=None,
                grid_cap=GRID_CAP,
                output=case.output,
                hadamard_128=_hadamard,
            )

        with pytest.raises(RuntimeError, match="prepared trellis_linear API"):
            torch._dynamo.export(direct)(case.x)


def test_unbacked_plan_handle_traces() -> None:
    unbacked_sources = (
        r".*\.(?:[A-Za-z0-9_]*handle|launch_order|"
        r"(?:[A-Za-z0-9_]*handles|plans|quantizers)\[\d+\])$"
    )
    captured = []

    def fw_compiler(graph_module, example_inputs):
        del example_inputs
        captured.append(graph_module.code)
        return graph_module

    backend = aot_autograd(fw_compiler=fw_compiler)
    with FakeTensorMode(allow_non_fake_inputs=True):
        case = _prepared_case()
        holder = _PlanHolder(case.plan)

        def forward(
            source: torch.Tensor, plan_holder: _PlanHolder, output: torch.Tensor
        ) -> torch.Tensor:
            return trellis_api.run(source, plan=plan_holder.plan, output=output)

        with torch.compiler.config.patch(unbacked_sources=unbacked_sources):
            compiled = torch.compile(
                forward, backend=backend, fullgraph=True, dynamic=False
            )
            compiled(case.x, holder, case.output)

    assert captured
    graph = captured[0]
    assert "trellis_dense_run" in graph
    assert "u0" in graph


def _spawn_handle_worker(queue) -> None:
    try:
        torch.cuda.device = _NoopCudaDevice
        torch.cuda.is_current_stream_capturing = lambda: False
        with FakeTensorMode(allow_non_fake_inputs=True):
            first = _prepared_case()
            second = _prepared_case()
            handles = (first.plan.handle, second.plan.handle)

            def forward(source: torch.Tensor) -> torch.Tensor:
                return trellis_api.run(source, plan=second.plan, output=second.output)

            exported = torch._dynamo.export(forward)(second.x)
            op = torch.ops.b12x.trellis_dense_run.default
            op_count = sum(
                node.op == "call_function" and node.target is op
                for node in exported.graph_module.graph.nodes
            )
        queue.put(("ok", handles, op_count))
    except Exception as error:
        queue.put(("error", type(error).__name__, str(error)))


def test_spawned_processes_reproduce_plan_handles() -> None:
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_spawn_handle_worker, args=(queue,)) for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
        if process.is_alive():
            process.terminate()
            process.join(10)
    results = [queue.get(timeout=5) for _ in processes]
    assert all(result[0] == "ok" for result in results), results
    assert results[0][1] == results[1][1]
    assert all(result[2] == 1 for result in results)


def test_dense_op_schemas_declare_written_buffers_only() -> None:
    expected = {
        "trellis_dense_run": ("c_tmp", "output"),
        "trellis_dense_run_functional": ("c_tmp",),
        "trellis_dense_run_workspace": (
            "c_tmp",
            "output",
            "gemm_output",
            "rotated_f16",
            "input_f16",
            "rotated_compute",
            "gemm_output_f16",
            "output_f16",
        ),
        "trellis_dense_run_functional_workspace": (
            "c_tmp",
            "gemm_output",
            "rotated_f16",
            "input_f16",
            "rotated_compute",
            "gemm_output_f16",
            "output_f16",
        ),
    }
    for op_name, written in expected.items():
        schema = getattr(torch.ops.b12x, op_name).default._schema
        annotated = {
            argument.name
            for argument in schema.arguments
            if argument.alias_info is not None and argument.alias_info.is_write
        }
        assert annotated == set(written), op_name
        assert "workspace" not in annotated, op_name
