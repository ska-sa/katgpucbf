################################################################################
# Copyright (c) 2026, National Research Foundation (SARAO)
#
# Licensed under the BSD 3-Clause License (the "License"); you may not use
# this file except in compliance with the License. You may obtain a copy
# of the License at
#
#   https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

"""Tests for :mod:`katgpucbf.profile_utils`."""

from dataclasses import dataclass
from typing import Any, override

import numpy as np
import pytest
import pytest_mock
from katsdpsigproc.abc import AbstractCommandQueue
from katsdpsigproc.accel import DeviceArray, Dimension, IOSlot, Operation, OperationSequence

from katgpucbf.profile_utils import benchmark_operation, replicate_slots


class ChildOperation(Operation):
    """Operation that exists just to be a child to :class:`DummyOperation`.

    This is needed for testing compound and alias slots.
    """

    def __init__(self, command_queue: AbstractCommandQueue) -> None:
        super().__init__(command_queue)
        self.slots["in"] = IOSlot((Dimension(1000000, min_padded_size=1000064),), np.uint8)
        self.slots["out"] = IOSlot((500, 1000), np.float32)
        self.slots["extra"] = IOSlot((1000,), np.complex64)

    @override
    def _run(self) -> None:
        pass


class DummyOperation(OperationSequence):
    """Subclass :class:`katsdpsigproc.accel.OperationSequence` to provide a test fixture."""

    def __init__(self, command_queue: AbstractCommandQueue) -> None:
        operations = [("child", ChildOperation(command_queue))]
        compounds = {
            "in": ["child:in"],
            "out": ["child:out"],
        }
        aliases = {"alias": ["child:extra"]}
        super().__init__(command_queue, operations, compounds, aliases)
        self.calls: list[dict[str, Any]] = []  # Tracks the slots bound at each call

    @override
    def _run(self) -> None:
        super()._run()
        self.calls.append({slot: self.buffer(slot) for slot in ["in", "out"]})


@dataclass
class ExpectedBuffer:
    """Shapes and types to compare a buffer against."""

    shape: tuple[int, ...]
    dtype: np.dtype
    padded_shape: tuple[int, ...]

    def assert_matches(self, buffer: DeviceArray) -> None:
        """Assert that `buffer` is consistent with this expectation."""
        assert buffer.shape == self.shape
        assert buffer.dtype == self.dtype
        assert buffer.padded_shape == self.padded_shape


EXPECTED_BUFFERS = {
    "in": ExpectedBuffer((1000000,), np.dtype(np.uint8), (1000064,)),
    "out": ExpectedBuffer((500, 1000), np.dtype(np.float32), (500, 1024)),
    "alias": ExpectedBuffer((8000,), np.dtype(np.uint8), (8000,)),
}


@pytest.fixture(autouse=True)
def mock_cache_size(mocker: pytest_mock.MockerFixture) -> None:
    """Fix the observed cache size to make the test behave uniformly."""
    mocker.patch("katgpucbf.profile_utils._get_cache_size", return_value=4 * 1024 * 1024)


class TestReplicateSlots:
    """Test :func:`katgpucbf.profile_utils.replicate_slots`."""

    @pytest.mark.parametrize("slots,expected_slots", [(None, {"alias", "in", "out"}), (["in"], {"in"})])
    def test_count(
        self, command_queue: AbstractCommandQueue, slots: list[str] | None, expected_slots: set[str]
    ) -> None:
        """Test with an explicit count."""
        op = DummyOperation(command_queue)
        op.ensure_all_bound()
        buffers = replicate_slots(op, slots, count=3)
        assert len(buffers) == 3
        for buffer_set in buffers:
            assert set(buffer_set) == expected_slots
            for slot in expected_slots:
                EXPECTED_BUFFERS[slot].assert_matches(buffer_set[slot])
        for slot in expected_slots & {"in", "out"}:
            assert buffers[0][slot] is op.buffer(slot)

    def test_cache_factor(self, command_queue: AbstractCommandQueue) -> None:
        """Test with a `cache_factor` argument (explicit and implicit)."""
        op = DummyOperation(command_queue)
        op.ensure_all_bound()
        buffers = replicate_slots(op, ["in"], cache_factor=1)
        assert len(buffers) == 5
        buffers = replicate_slots(op)
        assert len(buffers) == 3

    def test_size(self, command_queue: AbstractCommandQueue) -> None:
        """Test with an explicit target `size`."""
        op = DummyOperation(command_queue)
        op.ensure_all_bound()
        buffers = replicate_slots(op, ["in"], size=4 * 1024 * 1024)
        assert len(buffers) == 5
        buffers = replicate_slots(op, size=9024000)
        assert len(buffers) == 3  # Fits exactly
        buffers = replicate_slots(op, size=9024001)
        assert len(buffers) == 4  # Target is one byte too big for 3

    def test_bad_count(self, command_queue: AbstractCommandQueue) -> None:
        """Test failure handling when count is not positive."""
        op = DummyOperation(command_queue)
        op.ensure_all_bound()
        with pytest.raises(ValueError, match="count must be at least 1"):
            replicate_slots(op, count=0)

    def test_multi_keywords(self, command_queue: AbstractCommandQueue) -> None:
        """Test failure handling when several sizing keywords are passed."""
        op = DummyOperation(command_queue)
        op.ensure_all_bound()
        with pytest.raises(TypeError, match="too many kwargs"):
            replicate_slots(op, count=1, size=1)  # type: ignore
        with pytest.raises(TypeError, match="too many kwargs"):
            replicate_slots(op, size=1, cache_factor=1)  # type: ignore

    def test_no_slots(self, command_queue: AbstractCommandQueue) -> None:
        """Test failure handling when the slots have no size."""
        op = ChildOperation(command_queue)
        op.slots["in"] = IOSlot((Dimension(0, min_padded_size=1),), np.uint8)
        op.ensure_all_bound()
        with pytest.raises(ValueError, match="slots consume zero bytes"):
            replicate_slots(op, ["in"])

    def test_not_bound(self, command_queue: AbstractCommandQueue) -> None:
        """Test failure handling when a slot is not bound."""
        op = DummyOperation(command_queue)
        with pytest.raises(ValueError, match="Slot 'in' is not bound"):
            replicate_slots(op, ["in"])
        with pytest.raises(ValueError, match="Slot 'alias' is not bound"):
            replicate_slots(op, ["alias"])


@pytest.mark.cuda_only
class TestBenchmarkOperation:
    """Test :func:`katgpucbf.profile_utils.benchmark_operation`.

    This is mostly a smoke test to ensure that the operation is run
    the correct number of times, that the error checks function as
    expected and that nothing crashes.
    """

    @pytest.fixture
    def operation(self, command_queue: AbstractCommandQueue) -> DummyOperation:
        """A dummy operation with all slots bound."""
        operation = DummyOperation(command_queue)
        operation.ensure_all_bound()
        return operation

    @pytest.mark.parametrize("sem_passes", [10, None])
    def test_basic(self, operation: DummyOperation, sem_passes: int | None) -> None:
        """Test the simple case."""
        result = benchmark_operation(operation, operation, 100, sem_passes=sem_passes)
        assert result.mean >= 0
        assert len(operation.calls) == 101  # 1 for the warmup pass
        # Check that it cycles buffers
        expected_reps = 3
        for slot in ["in", "out"]:
            buffers = [call[slot] for call in operation.calls]
            assert len(set(buffers[:expected_reps])) == expected_reps
            for i in range(len(buffers)):
                assert buffers[i] is buffers[i % expected_reps]
        if sem_passes is None:
            assert result.sem is None
        else:
            assert result.sem is not None
            assert result.sem >= 0

    def test_explicit_slots(self, operation: DummyOperation) -> None:
        """Test passing a subset of slots to replicate."""
        expected_out = operation.buffer("out")
        result = benchmark_operation(operation, operation, 100, slots=["in"])
        assert result.mean >= 0
        assert result.sem is None
        assert len(operation.calls) == 101  # 1 for the warmup pass
        # Check that the in buffer is cycled
        expected_reps = 9
        in_buffers = [call["in"] for call in operation.calls]
        assert len(set(in_buffers[:expected_reps])) == expected_reps
        for i in range(len(in_buffers)):
            assert in_buffers[i] is in_buffers[i % expected_reps]
        # Check that the out buffer stays fixed
        for call in operation.calls:
            assert call["out"] is expected_out

    def test_custom_run(self, operation: DummyOperation) -> None:
        """Test with a run function that is not just the operation."""
        calls = 0

        def run() -> None:
            nonlocal calls
            calls += 1

        result = benchmark_operation(operation, run, 100)
        assert result.mean >= 0
        assert result.sem is None
        assert operation.calls == []  # should not call the operation directly
        assert calls == 101  # 1 for warmup pass

    def test_bad_sem_passes(self, operation: DummyOperation) -> None:
        """Test invalid values for sem_passes."""
        with pytest.raises(ValueError, match="passes must be a multiple of sem_passes"):
            benchmark_operation(operation, operation, 100, sem_passes=11)
        with pytest.raises(ValueError, match="passes must be a multiple of sem_passes"):
            benchmark_operation(operation, operation, 100, sem_passes=0)
        with pytest.raises(ValueError, match=r"passes must be at least 5\*sem_passes"):
            benchmark_operation(operation, operation, 100, sem_passes=50)

    def test_too_few_passes_warning(self, operation: DummyOperation) -> None:
        """Test warning issued if number of passes does not use all buffers."""
        with pytest.warns(UserWarning, match="passes should be at least 3"):
            benchmark_operation(operation, operation, 2)
