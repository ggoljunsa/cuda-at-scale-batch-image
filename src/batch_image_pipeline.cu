// Copyright 2026. Released under the MIT License (see LICENSE).
//
// CUDA at Scale: Batch Image Edge-Detection Pipeline.
//
// Processes an entire directory of images in a single execution. For every
// image the following GPU pipeline is applied:
//
//   1. Load the image on the host with FreeImage (any common format).
//   2. Upload the interleaved RGB pixels to the device.
//   3. Custom CUDA kernel  : convert RGB -> 8-bit grayscale (luminance).
//   4. NPP library call     : Gaussian blur to suppress noise.
//   5. NPP library calls    : horizontal and vertical Sobel filters.
//   6. Custom CUDA kernel   : combine the two gradients into an edge map
//                             (magnitude = sqrt(gx^2 + gy^2)).
//   7. Download the result and save it with FreeImage as a PNG.
//
// The program is intended to run "at scale" over hundreds of small images and
// reports per-image timing plus an aggregate throughput summary.

#include <dirent.h>
#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <npp.h>

#include <FreeImage.h>

namespace {

// ---------------------------------------------------------------------------
// Error-checking helpers.
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t status = (call);                                            \
    if (status != cudaSuccess) {                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",                      \
                   cudaGetErrorString(status), __FILE__, __LINE__);         \
      std::exit(EXIT_FAILURE);                                              \
    }                                                                        \
  } while (0)

#define NPP_CHECK(call)                                                      \
  do {                                                                       \
    NppStatus status = (call);                                              \
    if (status != NPP_SUCCESS) {                                            \
      std::fprintf(stderr, "NPP error %d at %s:%d\n",                       \
                   static_cast<int>(status), __FILE__, __LINE__);           \
      std::exit(EXIT_FAILURE);                                              \
    }                                                                        \
  } while (0)

// ---------------------------------------------------------------------------
// Configuration parsed from the command line.
// ---------------------------------------------------------------------------

struct Config {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string op = "edges";  // grayscale | blur | sobel | edges
  int limit = 0;             // 0 means "process every image".
};

// ---------------------------------------------------------------------------
// CUDA kernels (the hand-written half of the hybrid pipeline).
// ---------------------------------------------------------------------------

// Converts an interleaved 3-channel image to single-channel luminance.
// FreeImage stores pixels as B, G, R on little-endian platforms, which is why
// the weights are applied in that order.
__global__ void RgbToGrayKernel(const unsigned char* src, int src_pitch,
                                 unsigned char* dst, int dst_pitch, int width,
                                 int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const unsigned char* pixel = src + y * src_pitch + x * 3;
  const float blue = pixel[0];
  const float green = pixel[1];
  const float red = pixel[2];
  const float gray = 0.299f * red + 0.587f * green + 0.114f * blue;
  dst[y * dst_pitch + x] = static_cast<unsigned char>(gray + 0.5f);
}

// Combines the horizontal and vertical Sobel responses into an edge map.
__global__ void GradientMagnitudeKernel(const unsigned char* gx, int gx_pitch,
                                        const unsigned char* gy, int gy_pitch,
                                        unsigned char* dst, int dst_pitch,
                                        int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const float fx = gx[y * gx_pitch + x];
  const float fy = gy[y * gy_pitch + x];
  float magnitude = sqrtf(fx * fx + fy * fy);
  if (magnitude > 255.0f) {
    magnitude = 255.0f;
  }
  dst[y * dst_pitch + x] = static_cast<unsigned char>(magnitude);
}

// ---------------------------------------------------------------------------
// Small utilities.
// ---------------------------------------------------------------------------

bool HasImageExtension(const std::string& name) {
  static const char* kExtensions[] = {".png",  ".jpg", ".jpeg", ".bmp",
                                      ".tif",  ".tiff", ".pgm",  ".ppm",
                                      ".gif"};
  std::string lower = name;
  std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
  for (const char* ext : kExtensions) {
    const size_t pos = lower.rfind(ext);
    if (pos != std::string::npos && pos == lower.size() - std::strlen(ext)) {
      return true;
    }
  }
  return false;
}

std::string Stem(const std::string& filename) {
  const size_t slash = filename.find_last_of("/\\");
  const std::string base =
      (slash == std::string::npos) ? filename : filename.substr(slash + 1);
  const size_t dot = base.find_last_of('.');
  return (dot == std::string::npos) ? base : base.substr(0, dot);
}

std::vector<std::string> ListImages(const std::string& dir) {
  std::vector<std::string> files;
  DIR* handle = opendir(dir.c_str());
  if (handle == nullptr) {
    std::fprintf(stderr, "Could not open input directory: %s\n", dir.c_str());
    return files;
  }
  struct dirent* entry = nullptr;
  while ((entry = readdir(handle)) != nullptr) {
    const std::string name = entry->d_name;
    if (HasImageExtension(name)) {
      files.push_back(dir + "/" + name);
    }
  }
  closedir(handle);
  std::sort(files.begin(), files.end());
  return files;
}

// Allocates an 8-bit grayscale FreeImage bitmap with a linear palette.
FIBITMAP* AllocateGray(int width, int height) {
  FIBITMAP* bitmap = FreeImage_Allocate(width, height, 8);
  if (bitmap == nullptr) {
    return nullptr;
  }
  RGBQUAD* palette = FreeImage_GetPalette(bitmap);
  for (int i = 0; i < 256; ++i) {
    palette[i].rgbRed = static_cast<BYTE>(i);
    palette[i].rgbGreen = static_cast<BYTE>(i);
    palette[i].rgbBlue = static_cast<BYTE>(i);
  }
  return bitmap;
}

// ---------------------------------------------------------------------------
// Per-image GPU pipeline.
// ---------------------------------------------------------------------------

bool ProcessImage(const Config& config, const std::string& path,
                  const std::string& out_path) {
  FREE_IMAGE_FORMAT format = FreeImage_GetFileType(path.c_str(), 0);
  if (format == FIF_UNKNOWN) {
    format = FreeImage_GetFIFFromFilename(path.c_str());
  }
  FIBITMAP* loaded = FreeImage_Load(format, path.c_str(), 0);
  if (loaded == nullptr) {
    std::fprintf(stderr, "Failed to load %s\n", path.c_str());
    return false;
  }
  FIBITMAP* rgb = FreeImage_ConvertTo24Bits(loaded);
  FreeImage_Unload(loaded);

  const int width = static_cast<int>(FreeImage_GetWidth(rgb));
  const int height = static_cast<int>(FreeImage_GetHeight(rgb));
  const int host_pitch = static_cast<int>(FreeImage_GetPitch(rgb));
  const unsigned char* host_bits = FreeImage_GetBits(rgb);

  // Device buffers (pitched allocations supplied by NPP).
  int rgb_step = 0, gray_step = 0, blur_step = 0;
  int gx_step = 0, gy_step = 0, out_step = 0;
  Npp8u* d_rgb = nppiMalloc_8u_C3(width, height, &rgb_step);
  Npp8u* d_gray = nppiMalloc_8u_C1(width, height, &gray_step);
  Npp8u* d_blur = nppiMalloc_8u_C1(width, height, &blur_step);
  Npp8u* d_gx = nppiMalloc_8u_C1(width, height, &gx_step);
  Npp8u* d_gy = nppiMalloc_8u_C1(width, height, &gy_step);
  Npp8u* d_out = nppiMalloc_8u_C1(width, height, &out_step);

  CUDA_CHECK(cudaMemcpy2D(d_rgb, rgb_step, host_bits, host_pitch,
                          static_cast<size_t>(width) * 3, height,
                          cudaMemcpyHostToDevice));

  const dim3 block(16, 16);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);

  // Step 1: custom kernel, RGB -> grayscale.
  RgbToGrayKernel<<<grid, block>>>(d_rgb, rgb_step, d_gray, gray_step, width,
                                   height);
  CUDA_CHECK(cudaGetLastError());

  const NppiSize roi = {width, height};
  const NppiPoint offset = {0, 0};

  // The buffer that will eventually be written out.
  Npp8u* result = d_gray;
  int result_step = gray_step;

  if (config.op == "blur" || config.op == "edges") {
    // Step 2: NPP Gaussian blur (5x5) for denoising.
    NPP_CHECK(nppiFilterGaussBorder_8u_C1R(d_gray, gray_step, roi, offset,
                                           d_blur, blur_step, roi,
                                           NPP_MASK_SIZE_5_X_5,
                                           NPP_BORDER_REPLICATE));
    result = d_blur;
    result_step = blur_step;
  }

  if (config.op == "sobel" || config.op == "edges") {
    Npp8u* sobel_src = (config.op == "edges") ? d_blur : d_gray;
    int sobel_src_step = (config.op == "edges") ? blur_step : gray_step;

    // Step 3: NPP horizontal and vertical Sobel filters.
    NPP_CHECK(nppiFilterSobelHorizBorder_8u_C1R(
        sobel_src, sobel_src_step, roi, offset, d_gx, gx_step, roi,
        NPP_MASK_SIZE_3_X_3, NPP_BORDER_REPLICATE));
    NPP_CHECK(nppiFilterSobelVertBorder_8u_C1R(
        sobel_src, sobel_src_step, roi, offset, d_gy, gy_step, roi,
        NPP_MASK_SIZE_3_X_3, NPP_BORDER_REPLICATE));

    // Step 4: custom kernel, gradient magnitude -> edge map.
    GradientMagnitudeKernel<<<grid, block>>>(d_gx, gx_step, d_gy, gy_step,
                                             d_out, out_step, width, height);
    CUDA_CHECK(cudaGetLastError());
    result = d_out;
    result_step = out_step;
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Download the result into a grayscale FreeImage bitmap and save it.
  FIBITMAP* out_bitmap = AllocateGray(width, height);
  unsigned char* out_bits = FreeImage_GetBits(out_bitmap);
  const int out_host_pitch = static_cast<int>(FreeImage_GetPitch(out_bitmap));
  CUDA_CHECK(cudaMemcpy2D(out_bits, out_host_pitch, result, result_step, width,
                          height, cudaMemcpyDeviceToHost));

  const bool saved =
      FreeImage_Save(FIF_PNG, out_bitmap, out_path.c_str(), 0) != 0;

  // Release all resources.
  FreeImage_Unload(out_bitmap);
  FreeImage_Unload(rgb);
  nppiFree(d_rgb);
  nppiFree(d_gray);
  nppiFree(d_blur);
  nppiFree(d_gx);
  nppiFree(d_gy);
  nppiFree(d_out);

  if (!saved) {
    std::fprintf(stderr, "Failed to save %s\n", out_path.c_str());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Command-line handling.
// ---------------------------------------------------------------------------

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s [options]\n"
      "  --input  <dir>   Directory of input images   (default data/input)\n"
      "  --output <dir>   Directory for output images (default data/output)\n"
      "  --op     <name>  grayscale | blur | sobel | edges (default edges)\n"
      "  --limit  <N>     Process at most N images (default 0 = all)\n"
      "  --help           Show this message\n",
      program);
}

bool ParseArgs(int argc, char** argv, Config* config) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const bool has_value = (i + 1 < argc);
    if (arg == "--help") {
      PrintUsage(argv[0]);
      return false;
    } else if (arg == "--input" && has_value) {
      config->input_dir = argv[++i];
    } else if (arg == "--output" && has_value) {
      config->output_dir = argv[++i];
    } else if (arg == "--op" && has_value) {
      config->op = argv[++i];
    } else if (arg == "--limit" && has_value) {
      config->limit = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
      PrintUsage(argv[0]);
      return false;
    }
  }
  return true;
}

void PrintGpuInfo() {
  const NppLibraryVersion* version = nppGetLibVersion();
  int driver = 0, runtime = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU device         : %s\n", prop.name);
  std::printf("NPP library version: %d.%d.%d\n", version->major, version->minor,
              version->build);
  std::printf("CUDA driver/runtime: %d.%d / %d.%d\n", driver / 1000,
              (driver % 100) / 10, runtime / 1000, (runtime % 100) / 10);
}

}  // namespace

int main(int argc, char** argv) {
  Config config;
  if (!ParseArgs(argc, argv, &config)) {
    return EXIT_SUCCESS;
  }

  FreeImage_Initialise(TRUE);
  PrintGpuInfo();

  // Ensure the output directory exists.
  mkdir(config.output_dir.c_str(), 0755);

  std::vector<std::string> images = ListImages(config.input_dir);
  if (images.empty()) {
    std::fprintf(stderr,
                 "No images found in %s. Run scripts/generate_dataset.py "
                 "first.\n",
                 config.input_dir.c_str());
    FreeImage_DeInitialise();
    return EXIT_FAILURE;
  }
  if (config.limit > 0 && static_cast<int>(images.size()) > config.limit) {
    images.resize(config.limit);
  }

  std::printf("Operation          : %s\n", config.op.c_str());
  std::printf("Images to process  : %zu\n", images.size());
  std::printf("----------------------------------------------------------\n");

  const auto wall_start = std::chrono::high_resolution_clock::now();
  int processed = 0;
  int failed = 0;
  for (size_t i = 0; i < images.size(); ++i) {
    const std::string out_path =
        config.output_dir + "/" + Stem(images[i]) + "_" + config.op + ".png";

    const auto t0 = std::chrono::high_resolution_clock::now();
    const bool ok = ProcessImage(config, images[i], out_path);
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (ok) {
      ++processed;
      std::printf("[%4zu/%4zu] %-40s %7.2f ms -> %s\n", i + 1, images.size(),
                  images[i].c_str(), ms, out_path.c_str());
    } else {
      ++failed;
    }
  }
  const auto wall_end = std::chrono::high_resolution_clock::now();
  const double total_s =
      std::chrono::duration<double>(wall_end - wall_start).count();

  std::printf("----------------------------------------------------------\n");
  std::printf("Processed %d image(s), %d failure(s) in %.2f s (%.1f img/s)\n",
              processed, failed, total_s,
              total_s > 0.0 ? processed / total_s : 0.0);

  FreeImage_DeInitialise();
  return (failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
