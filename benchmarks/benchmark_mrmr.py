import os
import sys
import numpy as np
from timeit import default_timer as timer

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pymutualinfo.mutual_information import select_features_by_mrmr

sizes = [20_000, 100_000]
nw = 30
repeats = 3
np.random.seed(0)


def run_benchmark() -> None:
    for n in sizes:
        X = np.random.randint(0, 50, size=(n, nw))
        y = (X[:, 0] > 25).astype(int)

        start = timer()
        for _ in range(repeats):
            select_features_by_mrmr(X, y, target_type="binary", n_jobs=1)
        serial_time = (timer() - start) / repeats

        for backend in ["multiprocessing", "joblib"]:
            start = timer()
            for _ in range(repeats):
                select_features_by_mrmr(
                    X,
                    y,
                    target_type="binary",
                    n_jobs=4,
                    backend=backend,
                )
            parallel_time = (timer() - start) / repeats

            print(
                f"n={n:5d} mRMR {backend} parallel: {parallel_time:.6f}s (serial {serial_time:.6f}s)"
            )


if __name__ == "__main__":
    run_benchmark()