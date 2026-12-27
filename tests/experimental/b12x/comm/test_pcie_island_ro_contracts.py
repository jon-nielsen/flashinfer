"""CPU and SM120 GPU contract tests for TP16 IslandRO, WS, slab layout, and RO=1 primitives."""

from contextlib import nullcontext
from dataclasses import replace
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import (
    _cute_intrinsics,
    _island_copy,
    _island_ro_cute,
    _island_slab_layout,
    _island_ws_cute,
    _kimi_route_cute,
    _owner_preparation,
    _row_reductions,
    _tuning,
    _vocab_argmax_cute,
    island_row,
    pcie_island_rs,
)
from b12x.preparation import FrozenMapping


@pytest.mark.parametrize(
    "max_elements",
    [2, 1024, 64 * 7168, 1024 * 7168, 7 * 1024 * 1024],
)
def test_unified_island_slab_layout_regions_are_disjoint(max_elements: int) -> None:
    """Prove every TP16 island slab region is ordered, aligned, and disjoint.

    Specifically verifies `island_row` cross-island staging `xo` stays strictly
    past `COPY_FLAG_BYTES` (4096) so it never overlaps `_A2A4x4Bulk` persistent
    epoch and per-CTA flags `[256, 3584)` or its 2-bank staging at `a2a_off`.
    """
    layout = _island_slab_layout.island_slab_layout_for_max_elements(max_elements)
    from_qcap = _island_slab_layout.island_slab_layout(layout.quarter_capacity)
    assert from_qcap == layout

    from_final = _island_slab_layout.island_slab_layout_from_final(
        layout.final_offset, layout.quarter_capacity
    )
    assert from_final.copy_base == layout.copy_base
    assert from_final.flag_bytes == layout.flag_bytes == 4096
    assert from_final.copy_scratch_size == layout.copy_scratch_size
    assert from_final.a2a_off_in_copy == layout.a2a_off_in_copy
    assert from_final.ro_offset == layout.ro_offset
    assert from_final.ro_slot_bytes == layout.ro_slot_bytes
    assert from_final.ws_offset == layout.ws_offset
    assert from_final.ws_slot_bytes == layout.ws_slot_bytes
    assert from_final.slab_bytes == layout.slab_bytes

    align = _island_slab_layout.ISLAND_SLAB_ALIGNMENT
    for off in (
        layout.stage_offset,
        layout.part_offset,
        layout.final_offset,
        layout.copy_base,
        layout.a2a_off_in_copy,
        layout.ro_offset,
        layout.ws_offset,
    ):
        assert off % align == 0

    assert _island_slab_layout.HEADER_BYTES <= layout.stage_offset
    assert layout.stage_offset + 2 * layout.vector_bytes <= layout.part_offset
    assert layout.part_offset + 2 * layout.quarter_bytes <= layout.final_offset
    assert layout.final_offset + 2 * layout.vector_bytes <= layout.copy_base

    # Persistent _A2A4x4Bulk epoch + hop1/hop2 flags reside in [256, 3584) < 4096.
    a2a_flag_start = _island_slab_layout.A2A_EPOCH_OFF
    a2a_flag_end = (
        _island_slab_layout.A2A_HOP2_FLAGS_OFF
        + 2 * _island_slab_layout.MAX_BLOCKS * 12
    )
    assert a2a_flag_start == 256
    assert a2a_flag_end == 3584
    assert a2a_flag_end <= layout.flag_bytes == _island_slab_layout.COPY_FLAG_BYTES

    # island_row cross-island staging `xo` for both parities must never overlap
    # [copy_base, copy_base + 4096) or [copy_base + a2a_off, copy_base + a2a_off + 2*qbytes).
    a2a_data_start = layout.copy_base + layout.a2a_off_in_copy
    a2a_data_end = a2a_data_start + 2 * layout.quarter_bytes
    copy_end = layout.copy_base + layout.copy_scratch_size
    assert a2a_data_end <= copy_end

    for parity in (0, 1):
        xo_start = layout.row_cross_offset(parity)
        xo_end = xo_start + 3 * layout.quarter_bytes
        assert xo_start >= layout.copy_base + layout.flag_bytes
        assert xo_start >= layout.copy_base + a2a_flag_end
        assert xo_end <= a2a_data_start
        assert xo_end <= copy_end

    assert copy_end <= layout.ro_offset
    assert layout.ro_offset + layout.ro_bytes <= layout.ws_offset
    assert layout.ws_offset + layout.ws_bytes == layout.slab_bytes


def test_island_row_uses_shared_copy_flag_bytes_and_drops_dead_ro_param() -> None:
    row_src = inspect.getsource(island_row.reduce_rows.fn)
    assert "copy_base + 256" not in row_src
    assert row_src.count("_copy_cross_offset(final, capacity, parity)") == 3

    helper_src = inspect.getsource(island_row._copy_cross_offset.fn)
    assert "COPY_FLAG_BYTES" in helper_src
    assert int(island_row.COPY_FLAG_BYTES) == _island_slab_layout.COPY_FLAG_BYTES == 4096

    assert len(inspect.signature(_island_ro_cute.ro_slot_bytes_for_capacity).parameters) == 0
    assert len(inspect.signature(_island_ro_cute.ro_region_bytes).parameters) == 0


def _make_fake_island_owner(
    *,
    ro_allreduce_enabled: bool = True,
    ro_fused_enabled: bool = True,
    a2a_bulk_enabled: bool = True,
):
    owner = object.__new__(pcie_island_rs.PCIeIslandRSAllReduce)
    owner.rank = 0
    owner.world_size = 16
    owner.device = torch.device("cpu")
    owner.blocks = 64
    owner.blocks_override = False
    owner.threads = 256
    owner.threads_override = False
    owner.wait_nanosleep_cycles = 24
    owner.max_elements = 64 * 7168
    owner.ro_allreduce_enabled = ro_allreduce_enabled
    owner.ro_fused_enabled = ro_fused_enabled
    owner.a2a_bulk_enabled = a2a_bulk_enabled
    layout = _island_slab_layout.island_slab_layout_for_max_elements(owner.max_elements)
    owner.quarter_capacity = layout.quarter_capacity
    owner.stage_offset = layout.stage_offset
    owner.part_offset = layout.part_offset
    owner.final_offset = layout.final_offset
    owner.copy_base = layout.copy_base
    owner.ro_offset = layout.ro_offset
    owner.ro_slot_bytes = layout.ro_slot_bytes
    owner.ws_offset = layout.ws_offset
    owner.ws_slot_bytes = layout.ws_slot_bytes
    owner.slab_bytes = layout.slab_bytes
    owner._slab_ptrs = tuple(256 * (i + 1) for i in range(16))
    owner._mapped_peers = (1, 2, 3, 4, 8, 12)
    owner._closed = False
    owner._group_timing_records = None
    return owner


def test_island_ro_allreduce_runtime_16b_alignment_and_timing_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 4B-aligned operands and group timing fall back from IslandRO to IslandRS."""
    owner = _make_fake_island_owner()
    ro_calls: list[tuple[int, int]] = []
    rs_calls: list[tuple[int, int, int]] = []

    def fake_ro_launcher(
        slab_ptrs, inp_addr, out_addr, ro_off, ro_slot_bytes, num_elems, **kwargs
    ):
        del slab_ptrs, ro_off, ro_slot_bytes, num_elems, kwargs
        ro_calls.append((int(inp_addr), int(out_addr)))

    def fake_rs_launcher(
        slab_ptrs,
        inp_addr,
        out_addr,
        stage_offset,
        part_offset,
        final_offset,
        quarter_capacity,
        num_elems,
        blocks,
        stream,
        **kwargs,
    ):
        del (
            slab_ptrs,
            stage_offset,
            part_offset,
            final_offset,
            quarter_capacity,
            num_elems,
            blocks,
            stream,
        )
        rs_calls.append((int(inp_addr), int(out_addr), int(kwargs["timing_address"])))

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        _island_ro_cute,
        "get_island_ro_allreduce_launcher",
        lambda *_args, **_kwargs: fake_ro_launcher,
    )
    from b12x.comm.pcie import _island_rs_cute

    monkeypatch.setattr(
        _island_rs_cute,
        "get_island_rs_launcher",
        lambda *_args, **_kwargs: fake_rs_launcher,
    )

    # Create a 16B-aligned storage buffer and both 16B-aligned and 4B-aligned views.
    storage = torch.empty(128 + 16, dtype=torch.bfloat16)
    base_off = (16 - (storage.data_ptr() % 16)) % 16 // 2
    aligned_inp = storage[base_off : base_off + 64]
    aligned_out = storage[base_off + 64 : base_off + 128]
    unaligned_out = storage[base_off + 64 + 2 : base_off + 128 + 2]
    unaligned_inp = storage[base_off + 2 : base_off + 64 + 2]
    assert aligned_inp.data_ptr() % 16 == 0
    assert aligned_out.data_ptr() % 16 == 0
    assert unaligned_out.data_ptr() % 16 == 4
    assert unaligned_inp.data_ptr() % 16 == 4

    base_query = _owner_preparation.query_from_runtime(
        owner,
        surface="PCIeIslandRSAllReduce.all_reduce",
        call={"inp": aligned_inp},
    )
    ro_query = replace(
        base_query,
        call=FrozenMapping(
            {
                **base_query.call,
                "local_push": True,
                "cross_island_push": True,
                "cross_island_rsag": False,
                "threads": 256,
            }
        ),
    )

    _owner_preparation.compile_owner_surface.cache_clear()
    try:
        launcher = _owner_preparation.compile_owner_surface(
            _tuning.TUNING.encode_query(ro_query), 0
        )
        assert getattr(launcher, "_is_island_ro_allreduce", False) is True

        # 16B-aligned input & output -> IslandRO fast path.
        owner._run_prepared(launcher, aligned_inp, aligned_out, 64, None, active_blocks=8)
        assert len(ro_calls) == 1
        assert len(rs_calls) == 0

        # 4B-aligned output -> falls back to IslandRS without invoking IslandRO.
        owner._run_prepared(launcher, aligned_inp, unaligned_out, 64, None, active_blocks=8)
        assert len(ro_calls) == 1
        assert len(rs_calls) == 1
        assert rs_calls[-1] == (aligned_inp.data_ptr(), unaligned_out.data_ptr(), 0)

        # 4B-aligned input -> falls back to IslandRS without invoking IslandRO.
        owner._run_prepared(launcher, unaligned_inp, aligned_out, 64, None, active_blocks=8)
        assert len(ro_calls) == 1
        assert len(rs_calls) == 2

        # Group timing attached -> bypasses IslandRO and forwards timing_address to IslandRS.
        records = torch.zeros((2, 64, 4, 1, 16), dtype=torch.int64)
        owner.bind_group_timing(records)
        owner._run_prepared(launcher, aligned_inp, aligned_out, 64, None, active_blocks=8)
        assert len(ro_calls) == 1
        assert len(rs_calls) == 3
        assert rs_calls[-1][2] == records.data_ptr()
    finally:
        _owner_preparation.compile_owner_surface.cache_clear()


def test_get_island_ro_allreduce_launcher_rejects_4b_aligned_pointers_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_calls: list[object] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(_island_ro_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _island_ro_cute,
        "b12x_compile",
        lambda *_args, **_kwargs: lambda *a: raw_calls.append(a),
    )
    _island_ro_cute.get_island_ro_allreduce_launcher.cache_clear()
    try:
        run = _island_ro_cute.get_island_ro_allreduce_launcher(0, 8, 0, threads=256)
        slabs = tuple(256 * (i + 1) for i in range(16))
        slot_bytes = _island_ro_cute.ro_slot_bytes_for_capacity()
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(slabs, 256, 260, 4096, slot_bytes, 64)
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(slabs, 260, 256, 4096, slot_bytes, 64)
        assert not raw_calls
    finally:
        _island_ro_cute.get_island_ro_allreduce_launcher.cache_clear()


def test_island_ro_and_a2a_env_flags_participate_in_query_and_compile_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify env-selected transports flow through PcieQuery and never leak into @program_cache."""
    # Source-level invariant checks: zero raw env reads inside compile_owner_surface
    # or hot-path row_reductions / a2a_bulk launch helpers.
    compile_src = inspect.getsource(_owner_preparation.compile_owner_surface)
    assert "os.environ" not in compile_src
    assert "os.getenv" not in compile_src

    a2a_src = inspect.getsource(_island_copy.get_row_to_col_all_to_all_programs)
    assert "os.environ" not in a2a_src
    assert "os.getenv" not in a2a_src

    fused_src = inspect.getsource(_row_reductions._use_island_ro_fused)
    assert "os.environ" not in fused_src
    assert "os.getenv" not in fused_src
    assert "import " not in fused_src

    owner = _make_fake_island_owner()
    storage = torch.empty(128, dtype=torch.bfloat16)
    base_off = (16 - (storage.data_ptr() % 16)) % 16 // 2
    inp = storage[base_off : base_off + 64]

    monkeypatch.setenv("B12X_PCIE_ISLAND_RO_ALLREDUCE", "1")
    q_on = _owner_preparation.query_from_runtime(
        owner, surface="PCIeIslandRSAllReduce.all_reduce", call={"inp": inp}
    )
    monkeypatch.setenv("B12X_PCIE_ISLAND_RO_ALLREDUCE", "0")
    q_off = _owner_preparation.query_from_runtime(
        owner, surface="PCIeIslandRSAllReduce.all_reduce", call={"inp": inp}
    )
    assert q_on.call["island_ro_allreduce"] is True
    assert q_off.call["island_ro_allreduce"] is False
    assert _tuning.TUNING.encode_query(q_on) != _tuning.TUNING.encode_query(q_off)

    # Confirm compile_owner_surface produces distinct cached results for q_on vs q_off.
    q_on_push = replace(
        q_on,
        call=FrozenMapping(
            {
                **q_on.call,
                "local_push": True,
                "cross_island_push": True,
                "cross_island_rsag": False,
                "threads": 256,
            }
        ),
    )
    q_off_push = replace(
        q_off,
        call=FrozenMapping(
            {
                **q_off.call,
                "local_push": True,
                "cross_island_push": True,
                "cross_island_rsag": False,
                "threads": 256,
            }
        ),
    )
    def ro_sentinel(*_args, **_kwargs):
        return None

    def rs_sentinel(*_args, **_kwargs):
        return None
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        _island_ro_cute,
        "get_island_ro_allreduce_launcher",
        lambda *_args, **_kwargs: ro_sentinel,
    )
    from b12x.comm.pcie import _island_rs_cute

    monkeypatch.setattr(
        _island_rs_cute,
        "get_island_rs_launcher",
        lambda *_args, **_kwargs: rs_sentinel,
    )

    _owner_preparation.compile_owner_surface.cache_clear()
    try:
        l_on = _owner_preparation.compile_owner_surface(
            _tuning.TUNING.encode_query(q_on_push), 0
        )
        l_off = _owner_preparation.compile_owner_surface(
            _tuning.TUNING.encode_query(q_off_push), 0
        )
        assert getattr(l_on, "_is_island_ro_allreduce", False) is True
        assert getattr(l_on, "_island_rs_fallback", None) is rs_sentinel
        assert l_off is rs_sentinel
    finally:
        _owner_preparation.compile_owner_surface.cache_clear()

    # Check B12X_PCIE_ISLAND_A2A_BULK participates in query_from_runtime & compile_owner_surface.
    a2a_inp = torch.empty((4, 32), dtype=torch.bfloat16)
    monkeypatch.setenv("B12X_PCIE_ISLAND_A2A_BULK", "1")
    qa_on = _owner_preparation.query_from_runtime(
        owner, surface="PCIeIslandRSAllReduce.row_to_col_all_to_all", call={"inp": a2a_inp}
    )
    monkeypatch.setenv("B12X_PCIE_ISLAND_A2A_BULK", "0")
    qa_off = _owner_preparation.query_from_runtime(
        owner, surface="PCIeIslandRSAllReduce.row_to_col_all_to_all", call={"inp": a2a_inp}
    )
    assert qa_on.call["a2a_bulk"] is True
    assert qa_off.call["a2a_bulk"] is False
    assert _tuning.TUNING.encode_query(qa_on) != _tuning.TUNING.encode_query(qa_off)

    seen_a2a_flags: list[bool] = []
    monkeypatch.setattr(
        _island_copy,
        "get_row_to_col_all_to_all_programs",
        lambda _r, _t, _o, *, a2a_bulk=True: seen_a2a_flags.append(bool(a2a_bulk)) or a2a_bulk,
    )
    _owner_preparation.compile_owner_surface.cache_clear()
    try:
        assert (
            _owner_preparation.compile_owner_surface(
                _tuning.TUNING.encode_query(qa_on), 0
            )
            is True
        )
        assert (
            _owner_preparation.compile_owner_surface(
                _tuning.TUNING.encode_query(qa_off), 0
            )
            is False
        )
        assert seen_a2a_flags == [True, False]
    finally:
        _owner_preparation.compile_owner_surface.cache_clear()

    # Check _use_island_ro_fused respects owner.ro_fused_enabled policy cleanly.
    monkeypatch.setattr(_row_reductions, "get_visible_sm_count", lambda _d, stream=None: 16)
    owner_off = _make_fake_island_owner(ro_fused_enabled=False)
    assert (
        _row_reductions._use_island_ro_fused(owner_off, 0, max_rows=32, rows=4) is None
    )
    owner_on = _make_fake_island_owner(ro_fused_enabled=True)
    assert _row_reductions._use_island_ro_fused(owner_on, 0, max_rows=32, rows=4) == 16


def test_ws_kernel_getters_bind_target_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered: list[int] = []

    class _DeviceCtx:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def __enter__(self) -> None:
            entered.append(self._idx)

        def __exit__(self, *_exc) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "device", lambda idx: _DeviceCtx(int(idx)))
    monkeypatch.setattr(_island_ws_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _island_ws_cute,
        "b12x_compile",
        lambda *_args, **_kwargs: SimpleNamespace(device_seen=entered[-1]),
    )
    _island_ws_cute.get_ws_rs_kernel.cache_clear()
    _island_ws_cute.get_ws_ag_kernel.cache_clear()
    try:
        rs = _island_ws_cute.get_ws_rs_kernel(0, 3)
        ag = _island_ws_cute.get_ws_ag_kernel(0, 5)
        assert rs.device_seen == 3
        assert ag.device_seen == 5
        assert entered == [3, 5]
    finally:
        _island_ws_cute.get_ws_rs_kernel.cache_clear()
        _island_ws_cute.get_ws_ag_kernel.cache_clear()


def test_flush_and_store_release_ptx_and_vocab_argmax_clobber() -> None:
    flush_src = inspect.getsource(_cute_intrinsics.flush_and_store_release_sys_u32)
    assert "setp.eq.u32 p, tmp, $2;" in flush_src
    assert "selp.u32 val, tmp, $2, p;" in flush_src
    assert "0x7fffffff" not in flush_src

    vocab_src = inspect.getsource(_vocab_argmax_cute._load_acquire_sys_u32)
    assert '"=r,l,~{memory}"' in vocab_src


def test_compile_single_row_route_rejects_batch_ne_1_and_checks_diagonal_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for rank in range(16):
        kernel = _kimi_route_cute.GatherRouterTopK(16, rank, 512, False, rows=1)
        assert rank not in kernel._xs_peers
        assert rank not in kernel._sw_peers

    dispatched: list[tuple[object, ...]] = []
    monkeypatch.setattr(_kimi_route_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _kimi_route_cute,
        "require_min_compute_sms",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        _kimi_route_cute,
        "compile_kernel",
        lambda *_args, **_kwargs: lambda *call_args: dispatched.append(call_args),
    )

    run = _kimi_route_cute.compile_single_row_route(0, False)
    ptrs16 = tuple(256 * (i + 1) for i in range(16))
    for bad_batch in (0, 2, 4):
        with pytest.raises(ValueError, match="batch == 1"):
            run(16, 16, 16, 16, 16, 16, ptrs16, ptrs16, bad_batch, 28, 14, 0)
    assert not dispatched

    run(16, 16, 16, 16, 16, 16, ptrs16, ptrs16, 1, 28, 14, 0)
    assert len(dispatched) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_flush_and_store_release_preserves_0x7fffffff_wraparound() -> None:
    """Execute flush_and_store_release_sys_u32 on GPU across 0x7fffffff -> 0x80000000."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int64, Uint32

    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    @cute.kernel
    def _probe_kernel(buf: cute.Pointer, val: Uint32):
        addr = Int64(buf.toint())
        _cute_intrinsics.flush_and_store_release_sys_u32(addr, addr, val)

    @cute.jit
    def _launch(buf: cute.Pointer, val: Uint32, stream: cuda.CUstream):
        _probe_kernel(buf, val).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    device = torch.device("cuda", 0)
    word = torch.empty((1,), dtype=torch.int32, device=device)
    ptr = make_ptr(cutlass.Uint32, word.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
    compiled = cute.compile(_launch, ptr, Uint32(0), current_cuda_stream())

    transitions = (
        (0x7FFFFFFF, 0x80000000),
        (0x80000000, 0x80000001),
        (0x7FFFFFFF, 0x00000000),
        (0xFFFFFFFF, 0x00000000),
        (0x00000000, 0x7FFFFFFF),
    )
    for initial, published in transitions:
        word.fill_(int(torch.tensor(initial, dtype=torch.uint32).view(torch.int32).item()))
        compiled(ptr, Uint32(published), current_cuda_stream())
        torch.cuda.synchronize(device)
        observed = int(word.view(torch.uint32).item())
        assert observed == published, (
            f"flush_and_store_release_sys_u32 corrupted {initial:#x} -> {published:#x} "
            f"to {observed:#x}"
        )
