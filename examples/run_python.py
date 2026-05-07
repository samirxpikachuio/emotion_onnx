from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from pathlib import Path

script_dir = Path(__file__).resolve().parent
model_path = script_dir.parent

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, from_tf=False)
classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

text = "I love this!"
result = classifier(text)
print("Input:", text)
print("Result:", result)
