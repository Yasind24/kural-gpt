// Reads a JSON array of texts on stdin and prints the Blood module's report for each.
import { readFileSync } from "node:fs";
import { loadMeter } from "./web/meter.js";

const check = await loadMeter(readFileSync(new URL("./web/meter.wasm", import.meta.url)));
console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map(check)));
