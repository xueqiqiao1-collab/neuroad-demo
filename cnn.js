/** Float32 implementation of Tutorial 1 SimpleCNN in inference mode. */
export const inputSize = 28;
const architecture = [
  ["conv1", 32, 9],
  ["conv2", 64, 32 * 9],
  ["fc1", 128, 64 * 7 * 7],
  ["fc2", 2, 128],
];

export function readLayers(buffer) {
  const expected = architecture.reduce((n, [, outputs, inputs]) => n + outputs * (inputs + 1), 0) * 4;
  if (buffer.byteLength !== expected) throw new Error("CNN weights have an unexpected length.");
  const data = new DataView(buffer);
  let at = 0;
  function take(n) {
    const tensor = new Float32Array(n);
    for (let i = 0; i < n; i++, at += 4) tensor[i] = data.getFloat32(at, true);
    return tensor;
  }
  return Object.fromEntries(architecture.map(([name, n, m]) => [name, {weights: take(n * m), bias: take(n)}]));
}

function extractFeatures(input, channels, side, layer) {
  const pooledSide = side / 2;
  const pooled = new Float32Array(layer.bias.length * pooledSide * pooledSide);
  for (let out = 0; out < layer.bias.length; out++) {
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        let total = layer.bias[out];
        for (let channel = 0; channel < channels; channel++) {
          const weights = (out * channels + channel) * 9;
          for (let dy = -1; dy <= 1; dy++) {
            const sy = y + dy;
            if (sy < 0 || sy >= side) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const sx = x + dx;
              if (sx < 0 || sx >= side) continue;
              total += input[(channel * side + sy) * side + sx] * layer.weights[weights + (dy + 1) * 3 + dx + 1];
            }
          }
        }
        // ReLU followed by 2 × 2 max-pooling.
        const cell = (out * pooledSide + (y >> 1)) * pooledSide + (x >> 1);
        pooled[cell] = Math.max(pooled[cell], total);
      }
    }
  }
  return pooled;
}

function dense(input, layer) {
  return Float32Array.from(layer.bias, (bias, out) => {
    let value = bias;
    for (let i = 0; i < input.length; i++) value += input[i] * layer.weights[out * input.length + i];
    return value;
  });
}

export function readExample(buffer) {
  if (buffer.byteLength !== inputSize * inputSize * 4) throw new Error("The sample does not have 28 × 28 values.");
  const source = new DataView(buffer);
  return Float32Array.from({length: inputSize * inputSize}, (_, i) => source.getFloat32(i * 4, true));
}

export function predict(slice, layers, threshold) {
  if (slice.length !== inputSize * inputSize || !slice.every(Number.isFinite)) throw new Error("Invalid example pixels.");
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw new Error("Invalid validation threshold.");
  const first = extractFeatures(slice, 1, inputSize, layers.conv1);
  const second = extractFeatures(first, 32, inputSize / 2, layers.conv2);
  const hidden = dense(second, layers.fc1).map(value => Math.max(0, value));
  const [cdr0, higherCDR] = dense(hidden, layers.fc2);
  const score = 1 / (1 + Math.exp(cdr0 - higherCDR));
  return {score, threshold, flagged: score >= threshold};
}
