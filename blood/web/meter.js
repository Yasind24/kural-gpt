// Loads the Blood module and returns check(text) -> report.
const OUT_SIZE = 65536;

export async function loadMeter(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const x = instance.exports;
  x.__wasm_call_ctors();
  return function check(text) {
    const input = new TextEncoder().encode(text);
    const inPtr = x.blood_alloc(input.length || 1, 16) >>> 0;
    const outPtr = x.blood_alloc(OUT_SIZE, 16) >>> 0;
    if (!inPtr || !outPtr) throw new Error("the meter ran out of memory");
    try {
      new Uint8Array(x.memory.buffer).set(input, inPtr);
      const n = x.kural_check(inPtr, input.length, outPtr, OUT_SIZE);
      if (n < 0) throw new Error(n === -2 ? "that text is too long to check" : "that text is not valid UTF-8");
      return JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, outPtr, n)));
    } finally {
      x.blood_free(inPtr, input.length || 1);
      x.blood_free(outPtr, OUT_SIZE);
    }
  };
}
