import numpy as np
import cv2
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# CUDA kernel definitions
cuda_code = """
__global__ void grayscale_kernel(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3; // RGB ima 3 kanala
        unsigned char r = input[idx];
        unsigned char g = input[idx + 1];
        unsigned char b = input[idx + 2];

        // Računanje sive vrednosti
        output[y * width + x] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
}

__global__ void gaussian_blur_kernel(unsigned char* input, unsigned char* output, float* kernel, int width, int height, int kernel_size) {
    extern __shared__ unsigned char shared_mem[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int half_k = kernel_size / 2;

    if (x < width && y < height) {
        float result = 0.0f;
        for (int ky = -half_k; ky <= half_k; ++ky) {
            for (int kx = -half_k; kx <= half_k; ++kx) {
                int px = min(max(x + kx, 0), width - 1);
                int py = min(max(y + ky, 0), height - 1);
                int pixel_idx = (py * width + px) * 3; // RGB

                result += kernel[(ky + half_k) * kernel_size + (kx + half_k)] * input[pixel_idx];
            }
        }
        output[y * width + x] = min(max(result, 0.0f), 255.0f);
    }
}

__global__ void brightness_sum_kernel(unsigned char* input, float* output, int width, int height) {
    __shared__ float block_sum[256];

    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;
    if (idx < width * height) {
        sum = input[idx];
    }
    block_sum[tid] = sum;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            block_sum[tid] += block_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, block_sum[0]);
    }
}

__global__ void brightness_adjust_kernel(unsigned char* input, unsigned char* output, float mean, float factor, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        float value = input[idx];
        float adjusted = mean + (value - mean) * factor;
        output[idx] = min(max(0.0f, adjusted), 255.0f);
    }
}
"""

# Compile CUDA code
mod = SourceModule(cuda_code)
grayscale_kernel = mod.get_function("grayscale_kernel")
gaussian_blur_kernel = mod.get_function("gaussian_blur_kernel")
brightness_sum_kernel = mod.get_function("brightness_sum_kernel")
brightness_adjust_kernel = mod.get_function("brightness_adjust_kernel")


# Utility functions
def load_image(path):
    image = cv2.imread(path)
    return image.astype(np.uint8)


def save_image(path, image):
    cv2.imwrite(path, image)


def grayscale(image):
    height, width, _ = image.shape
    input_gpu = cuda.mem_alloc(image.nbytes)
    output_gpu = cuda.mem_alloc(width * height)

    cuda.memcpy_htod(input_gpu, image)
    block = (16, 16, 1)
    grid = ((width + block[0] - 1) // block[0], (height + block[1] - 1) // block[1], 1)

    grayscale_kernel(input_gpu, output_gpu, np.int32(width), np.int32(height), block=block, grid=grid)

    result = np.empty((height, width), dtype=np.uint8)
    cuda.memcpy_dtoh(result, output_gpu)

    return result


def gaussian_blur(image, kernel_size=3, sigma=1.0):
    height, width, _ = image.shape
    input_gpu = cuda.mem_alloc(image.nbytes)
    output_gpu = cuda.mem_alloc(image.nbytes)

    # Create Gaussian kernel
    kernel = cv2.getGaussianKernel(kernel_size, sigma)
    kernel = np.outer(kernel, kernel).astype(np.float32)
    kernel /= kernel.sum()

    kernel_gpu = cuda.mem_alloc(kernel.nbytes)
    cuda.memcpy_htod(input_gpu, image)
    cuda.memcpy_htod(kernel_gpu, kernel)

    block = (16, 16, 1)
    grid = ((width + block[0] - 1) // block[0], (height + block[1] - 1) // block[1], 1)

    gaussian_blur_kernel(input_gpu, output_gpu, kernel_gpu, np.int32(width), np.int32(height), np.int32(kernel_size),
                         block=block, grid=grid, shared=kernel.nbytes)

    result = np.empty_like(image)
    cuda.memcpy_dtoh(result, output_gpu)

    return result


def brightness_adjust(image, factor):
    height, width, _ = image.shape
    input_gpu = cuda.mem_alloc(image.nbytes)
    output_gpu = cuda.mem_alloc(image.nbytes)
    sum_gpu = cuda.mem_alloc(np.float32(0).nbytes)

    cuda.memcpy_htod(input_gpu, image)

    # Compute mean brightness
    block = (256, 1, 1)
    grid = ((width * height + block[0] - 1) // block[0], 1, 1)

    brightness_sum_kernel(input_gpu, sum_gpu, np.int32(width), np.int32(height), block=block, grid=grid)

    sum_host = np.zeros(1, dtype=np.float32)
    cuda.memcpy_dtoh(sum_host, sum_gpu)
    mean = sum_host[0] / (width * height)

    # Adjust brightness
    brightness_adjust_kernel(input_gpu, output_gpu, np.float32(mean), np.float32(factor), np.int32(width),
                             np.int32(height), block=block, grid=grid)

    result = np.empty_like(image)
    cuda.memcpy_dtoh(result, output_gpu)

    return result


# Example usage
if __name__ == "__main__":
    image_path = "input.jpg"
    output_path = "output.jpg"

    image = load_image(image_path)

    # Apply grayscale
    grayscale_image = grayscale(image)
    save_image("grayscale.jpg", grayscale_image)

    # Apply Gaussian blur
    blurred_image = gaussian_blur(image, kernel_size=5, sigma=1.0)
    save_image("blurred.jpg", blurred_image)

    # Adjust brightness
    brightened_image = brightness_adjust(image, factor=1.2)
    save_image("brightened.jpg", brightened_image)
