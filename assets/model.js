// Inference with the exported weights from ann_best_model.keras
export const prepareWeights = raw => raw;

export function predict(input, staticWeights) {
  const dense = (vec, W, b, relu) => {
    const out = new Float32Array(b.length);
    for (let j = 0; j < b.length; j++) {
      let sum = b[j];
      for (let i = 0; i < vec.length; i++) sum += vec[i] * W[i][j];
      out[j] = relu ? (sum > 0 ? sum : 0) : sum;
    }
    return out;
  };
  const h1 = dense(input, staticWeights.W1, staticWeights.b1, true);
  const h2 = dense(h1, staticWeights.W2, staticWeights.b2, true);
  const logits = dense(h2, staticWeights.W3, staticWeights.b3, false);

  let maxVal = -Infinity;
  for (let i = 0; i < 10; i++) if (logits[i] > maxVal) maxVal = logits[i];
  const exps = new Float32Array(10);
  let sum = 0;
  for (let i = 0; i < 10; i++) {
    exps[i] = Math.exp(logits[i] - maxVal);
    sum += exps[i];
  }
  const probs = Array.from(exps, (e) => (e / sum) * 100);
  let bestDigit = 0;
  for (let i = 1; i < 10; i++) if (probs[i] > probs[bestDigit]) bestDigit = i;
  return { prediction: bestDigit, confidence: probs[bestDigit], probabilities: probs };
}
