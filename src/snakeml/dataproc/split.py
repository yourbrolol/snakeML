from __future__ import annotations

import random
from typing import Sequence, TypeVar

from .dataset import Dataset

T = TypeVar("T")


def train_test_split(
    dataset: Dataset[T] | Sequence[T],
    *,
    test_size: float | int = 0.2,
    shuffle: bool = True,
    seed: int | None = None,
) -> tuple[Dataset[T], Dataset[T]]:
    """Split a dataset into train and test subsets.

    Args:
        dataset: Dataset or sequence to split. The data is materialized into a
            list so items can be partitioned.
        test_size: If a float in (0, 1), treated as the fraction of items to
            include in the test split. If an int, treated as the absolute number
            of test items.
        shuffle: When True, shuffle items before splitting.
        seed: Optional random seed used when ``shuffle`` is enabled.

    Returns:
        A ``(train_dataset, test_dataset)`` tuple.

    Raises:
        ValueError: If ``test_size`` is invalid for the dataset length.
    """
    items = list(dataset)
    n_items = len(items)
    n_test = _resolve_test_size(test_size, n_items)

    indices = list(range(n_items))
    if shuffle:
        random.Random(seed).shuffle(indices)

    n_train = n_items - n_test
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    train = Dataset([items[i] for i in train_indices])
    test = Dataset([items[i] for i in test_indices])
    return train, test


def _resolve_test_size(test_size: float | int, n_items: int) -> int:
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise TypeError("test_size must be an int or float")

    if isinstance(test_size, float):
        if not 0.0 <= test_size <= 1.0:
            raise ValueError("float test_size must be between 0.0 and 1.0")
        n_test = int(n_items * test_size)
    else:
        n_test = test_size

    if n_test < 0 or n_test > n_items:
        raise ValueError("test_size results in an invalid split for this dataset")
    return n_test
