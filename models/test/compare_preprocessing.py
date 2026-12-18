from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent

PYTHON_TENSOR_PATH = SCRIPT_DIR / "preprocessed.bin"
CPP_TENSOR_PATH = SCRIPT_DIR / "preprocessed_cpp.bin"

TOLERANCE = 1e-6


def load_tensor(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Preprocessing dump not found: {path}"
        )

    tensor = np.fromfile(path, dtype=np.float32)

    if tensor.size == 0:
        raise ValueError(
            f"Preprocessing dump is empty: {path}"
        )

    if not np.all(np.isfinite(tensor)):
        raise ValueError(
            f"Preprocessing dump contains NaN or Inf: {path}"
        )

    return tensor


def main():
    python_tensor = load_tensor(PYTHON_TENSOR_PATH)
    cpp_tensor = load_tensor(CPP_TENSOR_PATH)

    if python_tensor.shape != cpp_tensor.shape:
        raise ValueError(
            f"Different tensor sizes: "
            f"Python={python_tensor.size}, "
            f"C++={cpp_tensor.size}"
        )

    diff = np.abs(python_tensor - cpp_tensor)

    max_diff_index = int(np.argmax(diff))
    max_diff = float(diff[max_diff_index])
    mean_diff = float(np.mean(diff))

    different_elements = int(
        np.count_nonzero(diff)
    )

    outside_tolerance = int(
        np.count_nonzero(diff > TOLERANCE)
    )

    within_tolerance = outside_tolerance == 0

    print(f"Elements: {python_tensor.size}")
    print(
        f"Identical: "
        f"{np.array_equal(python_tensor, cpp_tensor)}"
    )
    print(f"Max difference: {max_diff:.10f}")
    print(f"Max difference index: {max_diff_index}")
    print(f"Mean difference: {mean_diff:.10f}")
    print(f"Different elements: {different_elements}")
    print(f"Outside tolerance: {outside_tolerance}")
    print(
        f"Within tolerance ({TOLERANCE}): "
        f"{within_tolerance}"
    )

    if not within_tolerance:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
