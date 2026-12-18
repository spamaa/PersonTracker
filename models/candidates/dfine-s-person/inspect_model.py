
from pathlib import Path

import onnx

MODEL_PATH = Path(__file__).parent / "model.onnx"


def main() -> None:
    print(f"Model: {MODEL_PATH}")
    print(f"Size: {MODEL_PATH.stat().st_size} bytes")

    print("\nLoading ONNX model...")
    model = onnx.load(str(MODEL_PATH))

    print("Checking ONNX model...")
    onnx.checker.check_model(model)
    print("ONNX checker: OK")

    print(f"\nIR version: {model.ir_version}")

    print("\nOpsets:")
    for opset in model.opset_import:
        print(f"  {opset.domain or 'ai.onnx'}: {opset.version}")

    print("\nInputs:")
    for value in model.graph.input:
        print(f"  Name: {value.name}")
        print(f"  Type: {value.type.tensor_type.elem_type}")
        print(
            "  Shape:",
            [
                d.dim_value if d.dim_value else d.dim_param
                for d in value.type.tensor_type.shape.dim
            ],
        )

    print("\nOutputs:")
    for value in model.graph.output:
        print(f"  Name: {value.name}")
        print(f"  Type: {value.type.tensor_type.elem_type}")
        print(
            "  Shape:",
            [
                d.dim_value if d.dim_value else d.dim_param
                for d in value.type.tensor_type.shape.dim
            ],
        )

    print("\nMetadata:")
    for item in model.metadata_props:
        print(f"  {item.key}: {item.value}")


if __name__ == "__main__":
    main()
