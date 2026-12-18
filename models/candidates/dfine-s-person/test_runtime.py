
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL_PATH = Path(__file__).parent / "model.onnx"


def main() -> None:
    print("ONNX Runtime:", ort.__version__)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    print("\nProviders:")
    print(session.get_providers())

    print("\nInputs:")
    for item in session.get_inputs():
        print(item.name, item.shape, item.type)

    print("\nOutputs:")
    for item in session.get_outputs():
        print(item.name, item.shape, item.type)

    input_info = session.get_inputs()[0]

    input_shape = input_info.shape

    dummy_input = np.zeros(
        input_shape,
        dtype=np.float32,
    )

    print("\nRunning inference...")

    outputs = session.run(
        None,
        {input_info.name: dummy_input},
    )

    print("\nInference successful.")

    for info, output in zip(session.get_outputs(), outputs):
        print(
            f"{info.name}: "
            f"shape={output.shape}, "
            f"dtype={output.dtype}, "
            f"finite={np.isfinite(output).all()}, "
            f"min={output.min()}, "
            f"max={output.max()}"
        )


if __name__ == "__main__":
    main()
