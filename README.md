# NeuroAD | BME6145 code demo

[Run the CNN in your browser](https://xueqiqiao1-collab.github.io/neuroad-demo/). Choose **Run CNN on sample**. The browser computes the output from the fitted model on the bundled 28 × 28 synthetic example. The fixed validation threshold is 0.524. The project page reports the held-out MRI evaluation separately.

- `cnn.js` implements convolution, ReLU, max pooling, dense layers and softmax scoring.
- `run-demo.js` loads the assets and connects inference to the page.
- `cnn-weights.f32` contains the float32 weights and biases from the fitted Tutorial 1 SimpleCNN, exported in layer order.
- `synthetic-slice.f32` is a standardized geometric pattern created for testing the runnable demo.
- `cnn-threshold.json` contains the validation-selected operating threshold.

To run a local copy, start an HTTP server from the repository root with `python3 -m http.server 8000` and open `http://localhost:8000/`. Research and teaching use.

## Python and PyTorch

With Python, NumPy, and PyTorch installed, run:

```sh
python3 run_demo.py
```

The model was originally trained in Python using PyTorch. The browser uses the exported weights in the same layer order and performs its own forward pass.
