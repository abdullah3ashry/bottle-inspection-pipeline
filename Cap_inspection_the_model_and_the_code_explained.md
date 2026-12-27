# Cap inspection: the model and the code explained

Dec 25, 2026 · @SalahDin Ahmed Salh Rezk

## The model: YOLO26n layer by layer

*Diagram: YOLO26n: smaller pictures, more channels, three detection sizes (YOLO26n · backbone, neck and head)*

+ Backbone: finds features
+ Input · 3 @ 640×640
+ Layer 0 · 16 @ 320×320
+ Layers 1-2 · 64 @ 160×160
+ 128 @ 80×80
+ 128 @ 40×40
+ 256 @ 20×20
+ Neck: mixes the sizes
+ layers 11 to 22
+ Layer 16 · 64 @ 80×80
+ Layer 19 · 128 @ 40×40
+ Layer 22 · 256 @ 20×20
+ Head (layer 23): finds small, medium, large objects · keeps the best 300 candidates
+ Output · 300 rows × 6
+ 128 @ 80×80 → Layer 16: Layers 3-4
+ 128 @ 40×40 → Layer 19: Layers 5-6
+ 256 @ 20×20 → Layer 22: Layers 7-10
+ Layer 16 → Layer 19
+ Layer 19 → Layer 22
+ Layer 16 → Head (layer 23): finds small, medium, large objects
+ Layer 19 → Head (layer 23): finds small, medium, large objects
+ Layer 22 → Head (layer 23): finds small, medium, large objects
+ Head (layer 23): finds small, medium, large objects → Output

The picture halves in size five times while the number of channels grows. Sizes are read from `models/cap_fp32.onnx`, written as channels @ height × width.

### The maths inside one layer

Most layers do three things: convolution, normalisation (already merged into the convolution in this exported file) and an activation. A convolution multiplies a small filter W with a patch of the input x, and adds a bias b:

```latex
y_{o}(i,j) = \sum_{c=1}^{C_{in}} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} W_{o,c}(u,v)\, x_c(si+u-p,\; sj+v-p) + b_o
```

k is the filter size, s the step (stride) and p the padding. The output size is:

```latex
H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1
```

For layer 0, (640 + 2 − 3) / 2 + 1 = 320. It has 16 filters of 3 × 3 × 3, so it costs 320 × 320 × 16 × 27 ≈ 44 million multiply-adds. All convolutions together cost about 2.63 billion, or 5.3 billion operations.

The activation is SiLU. It adds the non-linearity that lets layers learn shapes and not just sums:

```latex
\mathrm{SiLU}(y) = y \cdot \frac{1}{1 + e^{-y}}
```

### What the blocks are for

| Layers | Block | What it does | Why it is there |
| --- | --- | --- | --- |
| 0, 1, 3, 5, 7 | Convolution, stride 2 | Halves height and width | Each later filter sees a wider area |
| 2, 4, 6, 8 | C3k2 | Splits channels, processes part, joins them | More learning for less computation |
| 9 | SPPF | Repeated max pooling, then join | Sees context at several scales |
| 10, 22 | Attention | Weighs distant positions against each other | Relates parts far apart; uses Softmax |
| 11, 14 | Resize | Doubles height and width | Matches a larger feature map |
| 12, 15, 18, 21 | Concat | Stacks channels, e.g. 256 + 128 = 384 | Combines meaning with fine detail |
| 23 | Head | Predicts box, confidence and class | Three grids find three object sizes |

Attention computes, for queries Q, keys K and values V:

```latex
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{Q^{\top}K}{\sqrt{d}}\right) V
```

(The order of the matrices depends on how they are stored.)

### Where the model appears in the folders

| Model stage | File | What happens there |
| --- | --- | --- |
| Stored layers and weights | `models/cap_fp32.onnx`, `cap_int8.onnx` | The layers above, saved as a graph |
| Input 3 × 640 × 640 | `vision/preprocess.py` | Builds this tensor |
| Layers 0 to 23 | `pipelines/simulated_accelerator.py` | ONNX Runtime runs them; the DPU time is added as a wait |
| Layers 0 to 23 (Config 1) | `pipelines/common.py` | Runs the FP32 model, then waits the CPU time |
| Output 300 × 6 | `vision/postprocess.py` | Filters and rescales it |

No file writes the layers out in Python. They come from the Ultralytics YOLO26n definition, trained and exported before this repository.

## vision: from photo to decision

This folder holds the CPU work before and after the network: photo → `preprocess` → network → `postprocess` → `decide`.

### preprocess.py

Gray value from the blue, green and red values:

```latex
G = 0.299R + 0.587G + 0.114B
```

Shrink so the whole photo fits, then pad the rest (letterbox):

```latex
r = \min\!\left(\frac{640}{H}, \frac{640}{W}\right), \quad W' = rW, \quad H' = rH, \quad p_w = \frac{640 - W'}{2}
```

For your 1440 × 1920 photos, r = 1/3, the new size is 480 × 640 and p\_w = 80. Each pixel is then divided by 255.

| Code | Reason |
| --- | --- |
| `cv2.cvtColor` | The model was trained on gray images |
| `cv2.resize` with `min` ratio | Keeps the cans’ shape |
| `cv2.copyMakeBorder`, value 114 | Same padding colour as in training |
| `/ 255.0` | Puts inputs between 0 and 1 |
| `np.broadcast_to` | Copies gray into the 3 expected channels |

### postprocess.py

A row is kept only if its confidence is at least 0.5. Its corners are then mapped back to the photo:

```latex
x_{orig} = \frac{x - p_w}{r}, \qquad y_{orig} = \frac{y - p_h}{r}
```

Example: x = 200 gives (200 − 80) × 3 = 360. The code filters all 300 rows at once with a NumPy mask, which is faster than a Python loop. The model already returns one box per object, so no duplicate-removal step (NMS) is run.

### decision.py

```latex
\text{pass} \iff (\text{at least one cap\_ok}) \wedge (\text{no cap\_missing})
```

If the only row has confidence 0.4, it is dropped, the list is empty and the frame is **rejected**. This is fail-safe: when unsure, do not ship the can.

### base\_accelerator.py

It defines what any accelerator must offer: `infer` (wait for the answer) and `infer_async` (get a ticket, collect later). The pipelines depend on this interface, so a real DPU or Hailo class could replace the simulated one.

## config and pipelines: the four architectures

`config/hardware_profiles.json` holds the stage times for both boards. The pipelines read them and wait that long, so editing the file changes the results.

With stage times t, a sequential design and a pipeline have these throughputs:

```latex
FPS_{seq} = \frac{1000}{\sum_i t_i}, \qquad FPS_{pipe} \approx \frac{1000}{\max_i (t_i / n_i)}
```

n is the number of workers for that stage.

*Diagram: Config 3: each stage has its own thread (Config 3 · threads and queues)*

+ Prepare thread · 12.5 ms
+ queue of 4 \[1\]
+ Accelerator thread · 14.3 ms (slowest)
+ queue of 4 \[2\]
+ Finish thread · 1.2 ms
+ KV260 times. A full queue makes the thread before it wait.
+ Prepare thread → queue of 4 \[1\]
+ queue of 4 \[1\] → Accelerator thread
+ Accelerator thread → queue of 4 \[2\]
+ queue of 4 \[2\] → Finish thread

| File | How it is written | KV260 reasoning | Modeled FPS |
| --- | --- | --- | --- |
| `common.py` | Shared helpers: load, prepare, finish, log | All configs time stages the same way | — |
| `config1_seq_cpu.py` | A `for` loop, CPU only | 1000 / 233.7 | 4.3 |
| `config2_seq_accel.py` | Same loop, calls `accel.infer` | 1000 / 28.0 | 35.4 |
| `config3_pipelined.py` | 3 `threading.Thread`, 2 `queue.Queue` | 1000 / 14.3 | 69.0 |
| `config4_async_opt.py` | 2 preparation workers; separate locks for transfer and compute | 1000 / 12.0 | 81.9 |
| `simulated_accelerator.py` | Runs the model before timing, then holds a lock for the modeled time | Real outputs, modeled speed | — |

Three code ideas matter here:

- **Lock:** only one frame can use the chip at a time.
- **Bounded queue:** `put` blocks when the queue is full, and `None` marks the end.
- **Precise wait:** sleep for most of the time, then loop until the deadline, because Windows sleep alone is too coarse.

Config 4 assumes the board can transfer one frame while computing another. That has not been checked on hardware.

## simulator and benchmarks: checking and measuring

### simulator/architecture\_sim.py

It replays the same designs in virtual time with SimPy, so nothing really waits. The CPU cores, the data bus and the accelerator are resources that a frame must request. Each stage time varies randomly by about 4%:

```latex
t \sim \mathcal{N}(\mu,\; (0.04\mu)^2)
```

Its FPS agrees with the threaded runs within 2%. Both use the same input times, so this checks the logic, not the hardware. Latency agrees less well: about 10% lower for Config 4.

### benchmarks

| File | What it calculates |
| --- | --- |
| `metrics_logger.py` | Records timestamps per frame; FPS, latency, utilisation, memory |
| `run_experiments.py` | 4 configs × 2 boards × 3 runs of 100 frames, then SimPy |
| `plot_results.py` | Draws the 5 figures from the saved results |
| `quantize_static_int8.py` | Builds the INT8 model |
| `evaluate_quantization.py` | Compares FP32 and INT8 accuracy |

The main measures, where N is the number of frames:

```latex
FPS = \frac{N}{t_{last\,end} - t_{first\,start}}, \qquad \text{latency} = \frac{1}{N}\sum (t_{end} - t_{start})
```

Energy per frame is estimated from the power numbers in the config file, in joules when power is in watts and time in milliseconds:

```latex
E = \frac{P_{idle}T_{total} + P_{cpu}T_{cpu} + P_{acc}T_{acc}}{1000\,N}
```

INT8 stores a value as an 8-bit integer q using a scale s and a zero point z:

```latex
q = \mathrm{round}\!\left(\frac{x}{s}\right) + z, \qquad x \approx s\,(q - z)
```

The scales were chosen from sample photos (calibration). Here those were the same 62 photos used for testing, so the accuracy result is optimistic.

## data, models and demo.py

| Path | Content |
| --- | --- |
| `data/sample_images/` | 62 can photos used by every run |
| `data/sample_labels.json` | The true boxes and the expected decision per photo |
| `data/valid_labels/` | The same labels in YOLO text format |
| `data/golden/` | 9 photos with reference outputs, to check the vision code |
| `models/cap_best.pt` | Trained PyTorch weights |
| `models/cap_fp32.onnx` | 32-bit model, 9.41 MB, used by Config 1 |
| `models/cap_int8.onnx` | 8-bit model, 2.90 MB, used by Configs 2 to 4 |
| `demo.py` | Runs Config 1 and Config 4 on 20 frames for both boards |

Accuracy of the decisions is measured against the labels:

```latex
\text{accuracy} = \frac{\text{correct decisions}}{62}
```

The INT8 pipelines score 59 / 62 ≈ 95.2%.
