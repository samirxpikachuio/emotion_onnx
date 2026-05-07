import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from pathlib import Path

def clean_and_quantize():
    model_path = "onnx/model.onnx"
    temp_model = "onnx/model_clean.onnx"
    output_model = "onnx/model_quantized.onnx"

    print(f"1. Loading model to clean metadata...")
    model = onnx.load(model_path)
    
    # Strip shape information to prevent quantization errors
    # The quantization tool will re-infer what it needs
    for value_info in model.graph.value_info:
        value_info.type.tensor_type.ClearField("shape")
    for output in model.graph.output:
        output.type.tensor_type.ClearField("shape")
        
    onnx.save(model, temp_model)
    print(f"2. Saved cleaned model to {temp_model}")

    print(f"3. Running dynamic quantization...")
    # Quantize to Int8
    quantize_dynamic(
        model_input=temp_model,
        model_output=output_model,
        weight_type=QuantType.QInt8
    )

    orig_size = Path(model_path).stat().st_size / (1024 * 1024)
    quant_size = Path(output_model).stat().st_size / (1024 * 1024)

    print(f"\n[SUCCESS]")
    print(f"Original size:  {orig_size:.2f} MB")
    print(f"Quantized size: {quant_size:.2f} MB")
    
    # Cleanup temp file
    if Path(temp_model).exists():
        os.remove(temp_model)

if __name__ == "__main__":
    import os
    clean_and_quantize()
