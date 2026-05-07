import { pipeline } from "@huggingface/transformers";
import { dirname, join } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const modelDir = join(__dirname, "../");

async function main() {
  console.log("Loading Int8 Quantized ONNX model...");
  
  try {
    // Transformers.js will look for 'onnx/model_quantized.onnx' 
    // because we specify the file_name.
    const classifier = await pipeline("text-classification", modelDir, {
        model_file_name: "model_quantized",
        device: "cpu"
    });

    const text = "I love this!";
    const result = await classifier(text);

    console.log("\nInput:", text);
    console.log("Result:", JSON.stringify(result, null, 2));

  } catch (error) {
    console.error("\nError running the quantized model:");
    console.error(error.message);
  }
}

main();
