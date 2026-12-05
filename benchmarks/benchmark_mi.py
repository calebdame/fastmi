import os
import sys
import numpy as np
from timeit import default_timer as timer

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pymutualinfo.mutual_information import (
    _mi_discrete_counter,
    _mi_discrete_vectorized,
    select_features_by_mutual_information,
)

def benchmark_single_thread_mi():

    sizes = [10_000, 100_000, 1_000_000]
    repeats = 3
    np.random.seed(0)

    for n in sizes:
        x = np.random.randint(0, 50, size=n)
        y = np.random.randint(0, 50, size=n)

        start = timer()
        for _ in range(repeats):
            _mi_discrete_counter(x, y)
        counter_time = (timer() - start) / repeats

        start = timer()
        for _ in range(repeats):
            _mi_discrete_vectorized(x, y)
        vector_time = (timer() - start) / repeats

        print(f"n={n:5d} Counter: {counter_time:.6f}s  Vectorized: {vector_time:.6f}s")


def benchmark_parallel_mi() -> None:
    n = 500_000
    p = 50
    X = np.random.randint(0, 50, size=(n, p))
    y = (X[:, 0] > 25).astype(int)

    start = timer()
    select_features_by_mutual_information(X, y, target_type="binary", n_jobs=1)
    serial_time = timer() - start

    for backend in ["multiprocessing", "joblib"]:
        start = timer()
        select_features_by_mutual_information(
            X, y, target_type="binary", n_jobs=4, backend=backend
        )
        parallel_time = timer() - start
        print(
            f"MI {backend} parallel: {parallel_time:.6f}s (serial {serial_time:.6f}s)"
        )


if __name__ == "__main__":
    benchmark_single_thread_mi()
    benchmark_parallel_mi()
