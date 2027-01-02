"""Borrowed from https://github.com/Farama-Foundation/miniwob-plusplus/blob/553daee55ea0b2cc32b181a474083ab4cad782a1/miniwob/spaces.py"""

import math
from typing import Any

import numpy as np
from gymnasium.spaces import Space
from numpy.typing import NDArray

_SCALAR_NUM_TYPES = (int, float, np.integer, np.floating)
_INT_DTYPE_BOUNDS: dict[np.dtype, tuple[int, int]] = {
    np.dtype(np.bool_): (0, 1),
    np.dtype(np.int8): (-128, 127),
    np.dtype(np.uint8): (0, 255),
    np.dtype(np.int16): (-32768, 32767),
    np.dtype(np.uint16): (0, 65535),
    np.dtype(np.int32): (-2147483648, 2147483647),
    np.dtype(np.uint32): (0, 4294967295),
    np.dtype(np.int64): (-9223372036854775808, 9223372036854775807),
    np.dtype(np.uint64): (0, 18446744073709551615),
}


class Unicode(Space):
    """
    A space representing a unicode string.
    """

    def __init__(self):
        super().__init__()

    def contains(self, x: Any) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        # Do not check the character set.
        return isinstance(x, str)

    def __repr__(self) -> str:
        """Gives a string representation of this space."""
        return f"Unicode()"

    def __eq__(self, other: Any) -> bool:
        """Check whether ``other`` is equivalent to this instance."""
        return isinstance(other, Unicode)


class Float(Space):
    """
    A space representing a float.
    """

    def __init__(self):
        super().__init__()

    def contains(self, x: Any) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        return isinstance(x, float)

    def __repr__(self) -> str:
        """Gives a string representation of this space."""
        return f"Float()"

    def __eq__(self, other: Any) -> bool:
        """Check whether ``other`` is equivalent to this instance."""
        return isinstance(other, Float)


class Integer(Space):
    """
    A space representing an integer.
    """

    def __init__(self):
        super().__init__()

    def contains(self, x: Any) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        return isinstance(x, int)

    def __repr__(self) -> str:
        """Gives a string representation of this space."""
        return f"Integer()"

    def __eq__(self, other: Any) -> bool:
        """Check whether ``other`` is equivalent to this instance."""
        return isinstance(other, Integer)


class AnyDict(Space):
    """A space representing an arbitrary dictionary object."""

    def contains(self, x: Any) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        # Do not check anything specific.
        return isinstance(x, dict)

    def __repr__(self) -> str:
        """Gives a string representation of this space."""
        return f"AnyDict()"

    def __eq__(self, other: Any) -> bool:
        """Check whether ``other`` is equivalent to this instance."""
        return isinstance(other, AnyDict)


class Anything(Space):
    """A space representing an arbitrary dictionary object."""

    def contains(self, x: Any) -> bool:
        return True

    def __repr__(self) -> str:
        return f"Anything()"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Anything)


class AnyBox(Space[NDArray[Any]]):
    """A space representing an arbitrary dictionary object."""

    def __init__(self, low, high, shape, dtype):
        super().__init__(shape, dtype)
        self.low = low
        self.high = high

    def contains(self, x: Any) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        if not isinstance(x, np.ndarray):
            try:
                x = np.asarray(x, dtype=self.dtype)
            except (ValueError, TypeError):
                return False

        x_dtype = x.dtype
        target_dtype = self.dtype
        if (
            target_dtype is not None
            and x_dtype != target_dtype
            and not np.can_cast(x_dtype, target_dtype)
        ):
            return False

        x_shape = x.shape
        expected_shape = self.shape
        if len(x_shape) != len(expected_shape):
            return False
        for xdim, dim in zip(x_shape, expected_shape):
            if dim != -1 and xdim != dim:
                return False

        low = self.low
        high = self.high
        if isinstance(low, _SCALAR_NUM_TYPES) and isinstance(high, _SCALAR_NUM_TYPES):
            bounds = _INT_DTYPE_BOUNDS.get(x_dtype)
            if bounds is not None:
                dmin, dmax = bounds
                if low <= dmin and dmax <= high:
                    return True
                if x.size == 0:
                    return True
                if high < dmin or dmax < low:
                    return False
                if low <= dmin:
                    return bool(x.max() <= high)
                if dmax <= high:
                    return bool(x.min() >= low)
                return bool(x.min() >= low and x.max() <= high)

            if x.size == 0:
                return True
            low_f = float(low)
            high_f = float(high)
            if not (low_f <= high_f):
                return False
            if low_f == -math.inf:
                return bool(x.max() <= high)
            if high_f == math.inf:
                return bool(x.min() >= low)
            return bool(x.min() >= low and x.max() <= high)

        if x.size == 0:
            return True
        return bool(np.all(x >= low) and np.all(x <= high))

    def __repr__(self) -> str:
        """Gives a string representation of this space."""
        return f"AnyBox(low={repr(self.low)}, high={repr(self.high)}, shape={repr(self.shape)}, dtype={repr(self.dtype)})"

    def __eq__(self, other: Any) -> bool:
        """Check whether ``other`` is equivalent to this instance."""
        return (
            isinstance(other, AnyBox)
            and self.low == other.low
            and self.high == other.high
            and self.shape == other.shape
            and self.dtype == other.dtype
        )
