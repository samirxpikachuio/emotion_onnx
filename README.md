# Text-to-Emotion Detector

## Description

This repository contains a fine-tuned DistilRoBERTa-base model for emotion detection in text. The model has been trained on transcripts from the Friends TV show to classify emotions from dialogue in Netflix shows or movies. It predicts 7 emotion categories: anger, disgust, fear, joy, neutral, sadness, and surprise.

## Model Details

- **Base Model**: DistilRoBERTa-base
- **Fine-tuned Version**: Emotion English DistilRoBERTa-base
- **Training Data**: Transcripts from the Friends show
- **Emotions Classified**: anger, disgust, fear, joy, neutral, sadness, surprise

## Usage

This repository contains the exported ONNX model and tokenizer for emotion classification. You can use it from Node.js with the Hugging Face Transformers library or from Python with the ONNX runtime.

Example scripts are available in `examples/run_node.js`, `examples/run_bun.js`, and `examples/run_python.py`.

### Node.js example

```javascript
import { pipeline } from "@huggingface/transformers";

async function main() {
  const classifier = await pipeline("text-classification", "./");
  const result = await classifier("I love this!");
  console.log(result);
}

main().catch(console.error);
```

### Python example

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

model_path = "./"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, from_tf=False)
classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

result = classifier("I love this!")
print(result)
```

> Note: If you want to run the ONNX model directly with `onnxruntime` instead of the Transformers pipeline, install `onnxruntime` and load the model with the ONNX runtime APIs.

### Example Output

The model returns a list of emotions with confidence scores. For the input "I love this!", an example output might be:

```
[
  {"label": "joy", "score": 0.9771687984466553},
  {"label": "anger", "score": 0.004419783595949411},
  {"label": "disgust", "score": 0.0016119900392368436},
  {"label": "fear", "score": 0.0004138521908316761},
  {"label": "neutral", "score": 0.005764586851000786},
  {"label": "sadness", "score": 0.002092392183840275},
  {"label": "surprise", "score": 0.008528684265911579}
]
```

## Requirements

- Node.js or Python
- `@huggingface/transformers`
- `onnxruntime` for direct ONNX runtime usage

Install the required packages for Node.js:

```
npm install @huggingface/transformers
```

Install the required packages for Bun:

```
bun install @huggingface/transformers
```

Install the required packages for Python:

```
pip install transformers onnxruntime
```
