"""Equivalence and edge-case tests for optimized AnyBox.contains."""

import numpy as np
import pytest

from browsergym.core.spaces import AnyBox


def _reference_contains(space: AnyBox, x) -> bool:
    """Exact upstream AnyBox.contains specification."""
    if not isinstance(x, np.ndarray):
        try:
            x = np.asarray(x, dtype=space.dtype)
        except (ValueError, TypeError):
            return False

    return bool(
        np.can_cast(x.dtype, space.dtype)
        and len(x.shape) == len(space.shape)
        and all([dim in (xdim, -1) for xdim, dim in zip(x.shape, space.shape)])
        and np.all(x >= space.low)
        and np.all(x <= space.high)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
    ],
)
def test_integer_and_bool_dtype_bounds_equivalence(dtype):
    rng = np.random.default_rng(7)
    if dtype is np.bool_:
        arr = rng.integers(0, 2, size=(4, 5, 3), dtype=np.bool_)
        bound_pairs = [(False, True), (0, 1), (0, 0), (1, 1), (-1, 2), (2, 3), (-2, -1), (1, 0)]
    else:
        info = np.iinfo(dtype)
        dmin, dmax = int(info.min), int(info.max)
        if dtype is np.uint64:
            arr = np.array([0, 42, dmax], dtype=np.uint64).reshape(1, 3, 1)
            arr = np.broadcast_to(arr, (4, 3, 1)).copy()
        else:
            arr = rng.integers(max(dmin, -20), min(dmax, 20) + 1, size=(4, 5, 3), dtype=dtype)
            arr.flat[0] = dtype(dmin)
            arr.flat[-1] = dtype(dmax)
        bound_pairs = [
            (dmin, dmax),
            (dmin, min(dmax, 10)),
            (max(dmin, -10), dmax),
            (0, 10),
            (dmin - 1, dmax + 1),
            (dmax + 1, dmax + 10),
            (dmin - 10, dmin - 1),
            (10, 5),
            (float("-inf"), float("inf")),
            (float("nan"), 10),
            (0, float("nan")),
        ]

    for low, high in bound_pairs:
        space = AnyBox(low=low, high=high, shape=(-1, -1, 3), dtype=dtype)
        expected = _reference_contains(space, arr)
        assert space.contains(arr) is expected


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_bounds_nan_inf_and_empty_equivalence(dtype):
    rng = np.random.default_rng(13)
    base = rng.uniform(-1.0, 2.0, size=(3, 4, 3)).astype(dtype)
    variants = [base.copy()]
    for special in (np.nan, -np.inf, np.inf):
        a = base.copy()
        a.flat[0] = special
        variants.append(a)

    bound_pairs = [
        (-1.0, 2.0),
        (-np.inf, np.inf),
        (-np.inf, 2.0),
        (-1.0, np.inf),
        (-2.0, 1.5),
        (3.0, 4.0),
        (2.0, 1.0),
        (np.nan, 1.0),
        (0.0, np.nan),
    ]
    for arr in variants:
        for low, high in bound_pairs:
            space = AnyBox(low=low, high=high, shape=(-1, -1, 3), dtype=dtype)
            expected = _reference_contains(space, arr)
            assert space.contains(arr) is expected


def test_shapes_wildcards_empty_and_zero_dim():
    space = AnyBox(low=0, high=255, shape=(-1, -1, 3), dtype=np.uint8)
    assert space.contains(np.zeros((720, 1280, 3), dtype=np.uint8)) is True
    assert space.contains(np.zeros((720, 1280, 4), dtype=np.uint8)) is False
    assert space.contains(np.zeros((720, 1280), dtype=np.uint8)) is False
    assert space.contains(np.empty((0, 10, 3), dtype=np.uint8)) is True

    # Empty array with disjoint bounds is vacuously valid (matches np.all on empty array)
    disjoint_empty = AnyBox(low=256, high=300, shape=(-1, -1, 3), dtype=np.uint8)
    assert disjoint_empty.contains(np.empty((0, 10, 3), dtype=np.uint8)) is True
    assert disjoint_empty.contains(np.zeros((2, 2, 3), dtype=np.uint8)) is False

    # 0-D scalar arrays
    scalar_space = AnyBox(low=0, high=255, shape=(), dtype=np.uint8)
    assert scalar_space.contains(np.array(5, dtype=np.uint8)) is True
    assert scalar_space.contains(np.array([5], dtype=np.uint8)) is False

    # Non-contiguous views
    strided = np.zeros((20, 20, 3), dtype=np.uint8)[::2, ::2, :]
    assert space.contains(strided) is True


def test_non_ndarray_and_cross_dtype_and_array_bounds():
    space = AnyBox(low=0, high=255, shape=(-1, -1, 3), dtype=np.uint8)
    assert space.contains([[[0, 128, 255]]]) is True
    assert space.contains([[[0, 0]]]) is False
    assert space.contains("invalid") is False
    assert space.contains(None) is False

    with pytest.raises(OverflowError):
        space.contains([[[-1, 0, 0]]])
    with pytest.raises(OverflowError):
        space.contains([[[256, 0, 0]]])

    # Cross-dtype casting rules match np.can_cast
    assert space.contains(np.zeros((4, 4, 3), dtype=np.int16)) is False
    assert space.contains(np.zeros((4, 4, 3), dtype=np.float32)) is False
    wider = AnyBox(low=0, high=65535, shape=(-1, -1, 3), dtype=np.int16)
    assert wider.contains(np.zeros((4, 4, 3), dtype=np.uint8)) is True

    # Non-scalar ndarray bounds fall back cleanly to elementwise checks
    arr_space = AnyBox(
        low=np.array([0, 100, 200]),
        high=np.array([255, 255, 255]),
        shape=(-1, 3),
        dtype=np.uint8,
    )
    assert arr_space.contains(np.array([[0, 100, 255]], dtype=np.uint8)) is True
    assert arr_space.contains(np.array([[255, 255, 255], [0, 0, 0]], dtype=np.uint8)) is False
    assert arr_space.contains(np.empty((0, 3), dtype=np.uint8)) is True


def test_repr_and_equality_preserved():
    a = AnyBox(low=0, high=255, shape=(-1, -1, 3), dtype=np.uint8)
    b = AnyBox(low=0, high=255, shape=(-1, -1, 3), dtype=np.uint8)
    c = AnyBox(low=0, high=1, shape=(-1, -1, 3), dtype=np.float32)
    assert a == b
    assert a != c
    assert repr(a) == "AnyBox(low=0, high=255, shape=(-1, -1, 3), dtype=dtype('uint8'))"
