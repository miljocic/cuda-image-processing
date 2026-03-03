# GPU-Accelerated Image Processing with CUDA

Image filter processing implemented in Python with custom CUDA kernels, running directly on the GPU.

---

## Tech Stack

- **Python 3** — core language
- **PyCUDA** — CUDA integration and GPU memory management
- **CUDA C kernels** — custom GPU kernels compiled at runtime via `SourceModule`
- **OpenCV (cv2)** — image loading and saving
- **NumPy** — host-side array handling

---

## Filters

| Filter | Implementation |
|--------|---------------|
| `Grayscale` | 2D grid kernel, weighted RGB → single channel (0.299R + 0.587G + 0.114B) |
| `Gaussian Blur` | 2D grid kernel with shared memory, convolution using OpenCV-generated kernel |
| `Brightness Adjustment` | Parallel reduction kernel to compute mean brightness, then per-pixel adjustment |

---

## Architecture

Each filter is implemented as a **custom CUDA kernel** compiled at runtime:

- **Grayscale** — one thread per pixel, direct RGB-to-gray conversion
- **Gaussian Blur** — per-pixel convolution with a configurable kernel size and sigma, uses shared memory
- **Brightness Adjustment** — two-pass: parallel reduction with `atomicAdd` to compute mean, then per-pixel scaling

GPU memory is managed manually via `cuda.mem_alloc` and `memcpy_htod` / `memcpy_dtoh`. Block size is 16×16 for 2D kernels and 256 for 1D reduction.

---

## Usage
```python
image = load_image("input.jpg")

grayscale_image = grayscale(image)
blurred_image = gaussian_blur(image, kernel_size=5, sigma=1.0)
brightened_image = brightness_adjust(image, factor=1.2)

save_image("output.jpg", brightened_image)
```

---

## Requirements
```bash
pip install pycuda numpy opencv-python
```

> Requires an NVIDIA GPU with CUDA toolkit installed.

---
