from pathlib import Path

import onnx
from onnx import TensorProto


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "candidates"
    / "dfine-s-person"
    / "model.onnx"
)

def tensor_type_name(element_type):
    try:
        return TensorProto.DataType.Name(element_type)
    except ValueError:
        return f"UNKNOWN ({element_type})"


def tensor_shape(tensor):
    dimensions = tensor.type.tensor_type.shape.dim

    return [
        dim.dim_value if dim.HasField("dim_value")
        else dim.dim_param or "?"
        for dim in dimensions
    ]


def print_tensors(title, tensors):
    print(f"\n=== {title} ===")

    for tensor in tensors:
        element_type = tensor.type.tensor_type.elem_type

        print(f"Name: {tensor.name}")
        print(f"Type: {tensor_type_name(element_type)}")
        print(f"Shape: {tensor_shape(tensor)}")


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {MODEL_PATH}"
        )

    model = onnx.load(str(MODEL_PATH))

    print(f"Model: {MODEL_PATH}")
    print(f"Size: {MODEL_PATH.stat().st_size:,} bytes")

    print("\n=== Validation ===")
    onnx.checker.check_model(model)
    print("Model validation: OK")

    print("\n=== ONNX IR ===")
    print(f"IR version: {model.ir_version}")

    print("\n=== Opset ===")
    for opset in model.opset_import:
        print(
            f"Domain: {opset.domain or 'ai.onnx'}, "
            f"version: {opset.version}"
        )

    print_tensors("Inputs", model.graph.input)
    print_tensors("Outputs", model.graph.output)

    print("\n=== Metadata ===")
    if model.metadata_props:
        for item in model.metadata_props:
            print(f"{item.key}: {item.value}")
    else:
        print("No metadata available.")


if __name__ == "__main__":
    main()
