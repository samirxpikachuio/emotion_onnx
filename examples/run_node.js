import { pipeline } from "@huggingface/transformers";
import { dirname, join } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const modelPath = join(__dirname, "../");

async function main() {
  const classifier = await pipeline("text-classification", modelPath);
  const result = await classifier("I love this!");
  console.log("Input:", "I love this!");
  console.log("Result:", result);
}

main().catch((error) => {
  console.error("Error running the model:", error);
  process.exit(1);
});
