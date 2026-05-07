# Text-to-Emotion Detector (Optimized)

## Description
This repository contains a fine-tuned DistilRoBERTa-base model for emotion detection in text, optimized for edge performance. The model classifies text into 7 emotion categories: **anger, disgust, fear, joy, neutral, sadness, and surprise**.

### Research Insight: Optimized for Portability
The model has been quantized from its original 330 MB size down to **79 MB (Int8 Dynamic)**. Our research found that while 4-bit and 2-bit quantization are possible, they currently add significant metadata overhead in the ONNX format for this architecture; therefore, the provided 8-bit version represents the absolute "sweet spot" for speed, size, and accuracy.

## Model Details
- **Base Model**: DistilRoBERTa-base
- **Optimization**: Int8 Dynamic Quantization (79 MB)
- **Training Data**: Transcripts from the Friends TV show
- **Emotions**: anger, disgust, fear, joy, neutral, sadness, surprise

## Usage

This repository contains the exported ONNX model and tokenizer. By default, the examples below are configured to use the **optimized 79MB model**.

### Node.js / Bun Example
Using the quantized model requires specifying the `model_file_name`.

```javascript
import { pipeline } from "@huggingface/transformers";

async function main() {
  // Point to the local directory
  const classifier = await pipeline("text-classification", "./", {
      model_file_name: "model_quantized" // Loads the 79MB version
  });

  const result = await classifier("I love this!");
  console.log(JSON.stringify(result, null, 2));
}

main().catch(console.error);
```

### Python Example
To run the quantized model in Python using `onnxruntime`:

```python
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer, pipeline

# Load the quantized model and tokenizer
model = ORTModelForSequenceClassification.from_pretrained("./", file_name="onnx/model_quantized.onnx")
tokenizer = AutoTokenizer.from_pretrained("./")

classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)
result = classifier("I love this!")
print(result)
```

## Optimization Report (Research)

### The Quantization Spectrum
| Method | Bit-Width | Size | Performance |
|--------|-----------|------|-------------|
| Original | FP32 | 328.6 MB | Baseline |
| **Dynamic Int8** | **8-bit** | **79.3 MB** | **Best Balance** |
| NBits | 4-bit | 173.6 MB | Size Regressed |
| NBits | 2-bit | 167.2 MB | Size Regressed |

*Note: 4-bit/2-bit sizes increased because ONNX metadata overhead (scales/zero-points) outweighed the bit-savings for this specific model scale.*

## Requirements

Install the required packages:

```bash
# For Node.js/Bun
bun install @huggingface/transformers

# For Python (Optimum handles quantized ONNX easily)
pip install optimum[onnxruntime] transformers
```

## Repository Structure
- `onnx/model_quantized.onnx`: The final optimized 8-bit model (79 MB).
- `quantize_robust.py`: The script used to generate the 8-bit model.
- `examples/run_quantized.js`: Production-ready JS runner.
