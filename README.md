# Research Report: The Quantization Paradox in Roberta-Base Emotion Classification
**Subject:** Optimization of Transformer Models for Edge Inference  
**Date:** May 2026  
**Researchers:** Antigravity AI & User  

---

## 1. Abstract
This paper documents a systematic attempt to compress a `RobertaForSequenceClassification` model (330 MB) to an ultra-portable format (< 50 MB) for browser-based and edge runtime environments (Bun/Node.js). We explore multiple quantization strategies including GGUF (1-bit to 8-bit) and ONNX (8-bit, 4-bit, and 2-bit). Our findings indicate a diminishing return in file size reduction beyond 8-bit quantization in the ONNX ecosystem due to metadata overhead, identifying **Int8 Dynamic Quantization** as the optimal "Sweet Spot" for this specific architecture.

## 2. Experimental Methodology
We performed sequential optimizations across two primary model container formats:

### Phase A: The GGUF Pathway
*   **Goal:** Leverage the ultra-low-bit capabilities of the GGML ecosystem.
*   **Process:** Convered ONNX to PyTorch, then to GGUF using `IQ1_S` (Importance Quantization).
*   **Result:** Successfully achieved a **11.8 MB** file size.
*   **Critical Failure:** Lack of robust cross-platform JavaScript bindings for the Roberta architecture in GGUF format led to runtime instantiation errors.

### Phase B: The ONNX Optimization Spectrum
We pivoted back to the ONNX ecosystem to ensure native compatibility with `onnxruntime` and Transformers.js.

| Quantization Method | Target Bit-Width | Resulting Size | Observation |
|---------------------|------------------|----------------|-------------|
| **Original**        | FP32             | 328.61 MB      | Baseline    |
| **Dynamic Int8**    | 8-bit            | **79.27 MB**   | **Optimal** |
| **NBits (Optimized)**| 4-bit            | 173.56 MB      | Size Regressed |
| **NBits (Extreme)**  | 2-bit            | 167.23 MB      | Size Regressed |

## 3. Analysis of the "Quantization Paradox"
In our attempt to reach the < 50 MB threshold using 4-bit and 2-bit methods, we observed a **size increase** compared to the 8-bit version. This phenomenon is attributed to two factors:
1.  **Metadata Overhead:** The `MatMulNBits` operator in ONNX Runtime requires storing scales and zero-points for small blocks (32-128 weights). In a model of this scale, the weight savings are offset by the high density of this metadata.
2.  **Embedding Resilience:** Standard 4-bit tools often bypass the large embedding table (~150 MB), whereas our 8-bit Dynamic approach successfully compressed the entire graph.

## 4. Conclusion
For Roberta-based emotion classification, **Int8 Dynamic Quantization** provides the most efficient balance of portability and reliability. It offers a **4.1x compression ratio** while maintaining a high inference score (Joy: 0.989) and native JavaScript support.

---

## 5. Repository Structure
*   `onnx/model_quantized.onnx`: The final optimized 8-bit model (79 MB).
*   `quantize_robust.py`: The successful Int8 quantization script.
*   `examples/run_quantized.js`: The production-ready JavaScript runner.

## 6. How to Run
```powershell
bun install
bun examples/run_quantized.js
```
