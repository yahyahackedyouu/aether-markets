// Reads {cadence, bars, fng} JSON on stdin, prints computeCoreFeatures JSON.
import { computeCoreFeatures } from "../docs/js/field.js";
let raw = "";
process.stdin.on("data", (c) => (raw += c));
process.stdin.on("end", () => {
  const inp = JSON.parse(raw);
  const out = computeCoreFeatures(inp.cadence, inp.bars, inp.fng ?? 0);
  process.stdout.write(JSON.stringify(out));
});
