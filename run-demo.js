import {predict, readExample, readLayers} from "./cnn.js";

const run = document.getElementById("run-cnn");
const status = document.getElementById("cnn-run-status");
const scores = document.getElementById("cnn-live-results");
let resources;
const chinese = () => document.documentElement.lang.startsWith("zh");
const chooseText = (en, zh) => chinese() ? zh : en;

async function getAsset(filename, method) {
  const response = await fetch(new URL(filename, import.meta.url));
  if (!response.ok) throw new Error("Could not load " + filename);
  return response[method]();
}

function loadAssets() {
  return Promise.all([
    getAsset("./cnn-weights.f32", "arrayBuffer"),
    getAsset("./synthetic-slice.f32", "arrayBuffer"),
    getAsset("./cnn-threshold.json", "json"),
  ]).then(([model, sample, {threshold}]) => ({layers: readLayers(model), image: readExample(sample), threshold}));
}

run.addEventListener("click", async () => {
  run.disabled = true;
  scores.hidden = true;
  status.textContent = chooseText("Running the CNN in your browser…", "正在浏览器中运行 CNN…");
  try {
    resources ??= loadAssets();
    const {image, layers, threshold} = await resources;
    const result = predict(image, layers, threshold);
    const ctx = document.getElementById("cnn-synthetic-view").getContext("2d");
    const grayscale = ctx.createImageData(28, 28);
    const lo = Math.min(...image), hi = Math.max(...image);
    image.forEach((value, i) => {
      const display = Math.round(255 * (value - lo) / (hi - lo));
      grayscale.data.set([display, display, display, 255], i * 4);
    });
    ctx.putImageData(grayscale, 0, 0);
    document.getElementById("cnn-demo-score").textContent = result.score.toFixed(3);
    document.getElementById("cnn-demo-threshold").textContent = result.threshold.toFixed(3);
    document.getElementById("cnn-demo-flag").dataset.flagged = String(result.flagged);
    document.getElementById("cnn-demo-flag").textContent = result.flagged
      ? chooseText("Flagged", "已标记")
      : chooseText("Below threshold", "低于阈值");
    scores.hidden = false;
    status.textContent = chooseText("Inference complete. The browser computed this result from the fitted weights.",
      "推理完成。结果由浏览器使用训练后的权重计算。");
  } catch (error) {
    resources = undefined;
    status.textContent = chooseText("Could not run the sample. Check your connection and try again.",
      "无法运行样本，请检查网络后重试。");
    console.error(error);
  } finally {
    run.disabled = false;
  }
});
