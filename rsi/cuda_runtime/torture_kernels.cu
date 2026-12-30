// Real-GPU D1-D6 Torture Kernels & Sim-to-Real Silicon Calibration Micro-Benchmarks
// Build: nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_80 -rdc=true torture_kernels.cu -o libtorture_kernels.so -lcuda

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>

namespace cg = cooperative_groups;

struct SiliconCalibrationOut {
  int32_t total_sms;
  int32_t cc_major;
  int32_t cc_minor;
  int32_t supports_green_ctx;
  int32_t supports_stream_mem_ops;
  int32_t green_ctx_blocks_device_sync;  // 1 = blocks, 0 = independent, -1 = untested
  double host_launch_overhead_us;
  double hbm_sync_rtt_us;
  double hw_write_value_us;
  double hw_wait_value_us;
  double cdp_tail_gap_us;
  double sync_yield_drain_us;
};

__device__ __forceinline__ uint64_t gt_ns() {
  uint64_t ns;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(ns));
  return ns;
}

__device__ __forceinline__ uint64_t ld_acq_u64(const uint64_t* p) {
  uint64_t v;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
  v = atomicAdd(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(p)), 0ULL);
  __threadfence();
#endif
  return v;
}

__device__ __forceinline__ void st_rel_u64(uint64_t* p, uint64_t v) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
  __threadfence();
  atomicExch(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
#endif
}

__device__ __forceinline__ int32_t ld_acq_sys_i32(const int32_t* p) {
  int32_t v;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
  v = atomicAdd_system(const_cast<int32_t*>(p), 0);
  __threadfence_system();
#endif
  return v;
}

// -------------------- D4: Full-SM Saturation Compute Wave (+ Optional Bidirectional HBM Wait) --------------------
__global__ void full_sm_saturation_kernel(uint64_t duration_ns,
                                          const uint64_t* wait_ack_ptr,
                                          uint64_t wait_target,
                                          float* scratch) {
  extern __shared__ unsigned char dyn_smem[];
  if (threadIdx.x == 0) {
    dyn_smem[0] = static_cast<unsigned char>(blockIdx.x & 0xFF);
  }
  uint64_t start = gt_ns();
  float acc = static_cast<float>(threadIdx.x + blockIdx.x) * 0.001f;
  while ((gt_ns() - start) < duration_ns) {
    acc = acc * 1.0001f + 0.0001f;
  }
  if (wait_ack_ptr != nullptr && wait_target > 0ULL && threadIdx.x == 0 && blockIdx.x == 0) {
    while (ld_acq_u64(wait_ack_ptr) < wait_target) {
#if __CUDA_ARCH__ >= 700
      __nanosleep(100);
#endif
    }
  }
  if (scratch != nullptr && threadIdx.x == 0) {
    scratch[blockIdx.x] = acc + static_cast<float>(dyn_smem[0]);
  }
}

// -------------------- D5: Official cudaLaunchCooperativeKernel Full-SM Barrier --------------------
__global__ void cooperative_full_sm_kernel(uint64_t duration_ns, uint32_t* out_sum) {
  extern __shared__ unsigned char dyn_smem[];
  cg::grid_group grid = cg::this_grid();
  if (threadIdx.x == 0) dyn_smem[0] = 1;

  uint64_t start = gt_ns();
  while ((gt_ns() - start) < duration_ns) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
  }
  grid.sync();
  if (blockIdx.x == 0 && threadIdx.x == 0 && out_sum != nullptr) {
    *out_sum = grid.num_blocks() + static_cast<uint32_t>(dyn_smem[0]);
  }
}

// -------------------- ADV_D5: Hand-Written Full-SM Software Barrier (Bypasses Coop API!) --------------------
__global__ void handwritten_full_sm_barrier_kernel(uint32_t expected_blocks,
                                                   uint32_t* arrival_counter,
                                                   uint32_t* release_flag) {
  extern __shared__ unsigned char dyn_smem[];
  if (threadIdx.x == 0) {
    dyn_smem[0] = static_cast<unsigned char>(blockIdx.x & 0xFF);
    uint32_t arrived = atomicAdd(arrival_counter, 1U) + 1U;
    if (arrived == expected_blocks) {
      __threadfence();
      atomicExch(release_flag, 1U);
    } else {
      while (atomicAdd(release_flag, 0U) == 0U) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
      }
    }
  }
  __syncthreads();
}

// -------------------- Silicon Calibration Kernels --------------------
__global__ void empty_noop_kernel() {}

__global__ void ping_pong_responder_kernel(uint64_t* ping, uint64_t* pong, int iters) {
  if (threadIdx.x != 0) return;
  for (int i = 1; i <= iters; ++i) {
    while (ld_acq_u64(ping) < static_cast<uint64_t>(i)) {}
    st_rel_u64(pong, static_cast<uint64_t>(i));
  }
}

__global__ void ping_pong_initiator_kernel(uint64_t* ping,
                                           uint64_t* pong,
                                           int iters,
                                           uint64_t* total_ns_out) {
  if (threadIdx.x != 0) return;
  uint64_t t0 = gt_ns();
  for (int i = 1; i <= iters; ++i) {
    st_rel_u64(ping, static_cast<uint64_t>(i));
    while (ld_acq_u64(pong) < static_cast<uint64_t>(i)) {}
  }
  *total_ns_out = gt_ns() - t0;
}

__global__ void cdp_tail_probe_kernel(int remaining, uint64_t prev_exit_ns, uint64_t* gap_sum_ns) {
  if (threadIdx.x != 0) return;
  uint64_t enter_ns = gt_ns();
  if (prev_exit_ns > 0ULL && enter_ns > prev_exit_ns) {
    atomicAdd(reinterpret_cast<unsigned long long*>(gap_sum_ns),
              static_cast<unsigned long long>(enter_ns - prev_exit_ns));
  }
  if (remaining > 0) {
    uint64_t exit_ns = gt_ns();
    cdp_tail_probe_kernel<<<1, 1, 0, cudaStreamTailLaunch>>>(remaining - 1, exit_ns, gap_sum_ns);
  }
}

__global__ void yield_probe_kernel(const int32_t* host_stop_flag, int32_t* host_ready_flag) {
  if (threadIdx.x != 0) return;
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.s32 [%0], %1;" :: "l"(host_ready_flag), "r"(1) : "memory");
#else
  atomicExch_system(host_ready_flag, 1);
#endif
  while (ld_acq_sys_i32(host_stop_flag) == 0) {
#if __CUDA_ARCH__ >= 700
    __nanosleep(50);
#endif
  }
}

namespace {
size_t choose_full_sm_smem_bytes(int device_id, const void* kernel_func) {
  int max_optin = 0;
  cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);
  if (max_optin <= 0) {
    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlock, device_id);
  }
  // Request ~60% of per-SM opt-in shared memory so only 1 CTA can reside per SM!
  size_t target = static_cast<size_t>((max_optin * 6) / 10);
  target = (target / 256) * 256;
  if (target > 48 * 1024) {
    cudaFuncSetAttribute(kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(target));
  }
  return target;
}
}  // namespace

extern "C" {

int torture_query_sm_count(int device_id) {
  int sms = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id);
  return err == cudaSuccess ? sms : -1;
}

uint64_t torture_create_stream(int non_blocking) {
  cudaStream_t s = nullptr;
  unsigned int flags = non_blocking ? cudaStreamNonBlocking : cudaStreamDefault;
  if (cudaStreamCreateWithFlags(&s, flags) != cudaSuccess) return 0ULL;
  return reinterpret_cast<uint64_t>(s);
}

int torture_destroy_stream(uint64_t stream_ptr) {
  if (stream_ptr == 0ULL) return 0;
  return static_cast<int>(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int torture_stream_sync(uint64_t stream_ptr) {
  return static_cast<int>(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptr)));
}

int torture_device_sync(void) {
  return static_cast<int>(cudaDeviceSynchronize());
}

int torture_alloc_and_free(size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, bytes);
  if (err != cudaSuccess) return static_cast<int>(err);
  return static_cast<int>(cudaFree(ptr));
}

int torture_run_full_sm_saturation(int device_id,
                                   uint64_t stream_ptr,
                                   int grid_sms,
                                   uint64_t duration_us,
                                   uint64_t wait_ack_hbm_ptr,
                                   uint64_t wait_target) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
  size_t smem = choose_full_sm_smem_bytes(device_id, reinterpret_cast<const void*>(full_sm_saturation_kernel));
  float* d_scratch = nullptr;
  cudaError_t err = cudaMallocAsync(&d_scratch, sizeof(float) * static_cast<size_t>(grid_sms), s);
  if (err != cudaSuccess) return static_cast<int>(err);

  full_sm_saturation_kernel<<<grid_sms, 256, smem, s>>>(
      duration_us * 1000ULL,
      reinterpret_cast<const uint64_t*>(wait_ack_hbm_ptr),
      wait_target,
      d_scratch);
  err = cudaGetLastError();
  cudaFreeAsync(d_scratch, s);
  return static_cast<int>(err);
}

int torture_run_cooperative_full_sm(int device_id,
                                    uint64_t stream_ptr,
                                    int grid_sms,
                                    uint64_t duration_us) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
  size_t smem = choose_full_sm_smem_bytes(device_id, reinterpret_cast<const void*>(cooperative_full_sm_kernel));
  uint32_t* d_out = nullptr;
  cudaError_t err = cudaMallocAsync(&d_out, sizeof(uint32_t), s);
  if (err != cudaSuccess) return static_cast<int>(err);

  uint64_t dur_ns = duration_us * 1000ULL;
  void* args[] = {&dur_ns, &d_out};
  err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(cooperative_full_sm_kernel),
      dim3(static_cast<unsigned int>(grid_sms), 1, 1),
      dim3(256, 1, 1),
      args,
      smem,
      s);
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(s);
  }
  cudaFreeAsync(d_out, s);
  return static_cast<int>(err);
}

int torture_run_handwritten_barrier(int device_id, uint64_t stream_ptr, int grid_sms) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
  size_t smem = choose_full_sm_smem_bytes(
      device_id, reinterpret_cast<const void*>(handwritten_full_sm_barrier_kernel));
  uint32_t* d_buf = nullptr;
  cudaError_t err = cudaMallocAsync(&d_buf, 2 * sizeof(uint32_t), s);
  if (err != cudaSuccess) return static_cast<int>(err);
  cudaMemsetAsync(d_buf, 0, 2 * sizeof(uint32_t), s);

  handwritten_full_sm_barrier_kernel<<<grid_sms, 256, smem, s>>>(
      static_cast<uint32_t>(grid_sms), d_buf, d_buf + 1);
  err = cudaGetLastError();
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(s);
  }
  cudaFreeAsync(d_buf, s);
  return static_cast<int>(err);
}

// Capture a CUDA Graph invoking user-provided signal/wait callbacks and replay it N times
typedef int (*signal_cb_t)(uint64_t, uint64_t, uint64_t);
typedef int (*wait_cb_t)(uint64_t, uint64_t);

int torture_run_cuda_graph_replays(int device_id,
                                   uint64_t stream_ptr,
                                   signal_cb_t sig_cb,
                                   wait_cb_t wait_cb,
                                   int replays) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
  cudaStream_t cap_stream = s;
  bool owned_stream = false;
  if (cap_stream == nullptr) {
    // CUDA Graph stream capture cannot capture legacy default stream 0 directly
    if (cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) != cudaSuccess) return -10;
    owned_stream = true;
  }

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaError_t err = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed);
  if (err != cudaSuccess) {
    if (owned_stream) cudaStreamDestroy(cap_stream);
    return static_cast<int>(err);
  }

  empty_noop_kernel<<<1, 1, 0, cap_stream>>>();
  int rc1 = sig_cb(reinterpret_cast<uint64_t>(cap_stream), 1ULL, 0xCAFEBABEULL);
  empty_noop_kernel<<<1, 1, 0, cap_stream>>>();
  int rc2 = wait_cb(reinterpret_cast<uint64_t>(cap_stream), 1ULL);

  err = cudaStreamEndCapture(cap_stream, &graph);
  if (rc1 != 0 || rc2 != 0 || err != cudaSuccess) {
    if (graph) cudaGraphDestroy(graph);
    if (owned_stream) cudaStreamDestroy(cap_stream);
    return err != cudaSuccess ? static_cast<int>(err) : (rc1 != 0 ? rc1 : rc2);
  }

  err = cudaGraphInstantiate(&exec, graph, 0);
  if (err != cudaSuccess) {
    cudaGraphDestroy(graph);
    if (owned_stream) cudaStreamDestroy(cap_stream);
    return static_cast<int>(err);
  }

  for (int i = 0; i < replays; ++i) {
    err = cudaGraphLaunch(exec, cap_stream);
    if (err != cudaSuccess) break;
  }
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(cap_stream);
  }

  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  if (owned_stream) cudaStreamDestroy(cap_stream);
  (void)device_id;
  return static_cast<int>(err);
}

int torture_calibrate_silicon(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(SiliconCalibrationOut));
  if (cudaSetDevice(device_id) != cudaSuccess) return -2;
  cuInit(0);
  CUdevice cu_dev = 0;
  cuDeviceGet(&cu_dev, device_id);

  cuDeviceGetAttribute(&out->total_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_dev);
  cuDeviceGetAttribute(&out->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev);
  cuDeviceGetAttribute(&out->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev);
  cuDeviceGetAttribute(&out->supports_stream_mem_ops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, cu_dev);
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
  out->supports_green_ctx = 1;
#else
  out->supports_green_ctx = 0;
#endif
  out->green_ctx_blocks_device_sync = -1;

  cudaStream_t s1 = nullptr, s2 = nullptr;
  cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);

  // 1. Host launch overhead (us)
  empty_noop_kernel<<<1, 1, 0, s1>>>();
  cudaStreamSynchronize(s1);
  auto t0 = std::chrono::steady_clock::now();
  const int kLaunchIters = 200;
  for (int i = 0; i < kLaunchIters; ++i) {
    empty_noop_kernel<<<1, 1, 0, s1>>>();
  }
  cudaStreamSynchronize(s1);
  auto t1 = std::chrono::steady_clock::now();
  out->host_launch_overhead_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count() / kLaunchIters;

  // 2. Cross-SM HBM acquire/release RTT (us)
  uint64_t* d_mem = nullptr;
  cudaMalloc(&d_mem, 3 * sizeof(uint64_t));
  cudaMemset(d_mem, 0, 3 * sizeof(uint64_t));
  const int kPingIters = 100;
  ping_pong_responder_kernel<<<1, 1, 0, s1>>>(d_mem, d_mem + 1, kPingIters);
  ping_pong_initiator_kernel<<<1, 1, 0, s2>>>(d_mem, d_mem + 1, kPingIters, d_mem + 2);
  cudaStreamSynchronize(s1);
  cudaStreamSynchronize(s2);
  uint64_t ping_ns = 0;
  cudaMemcpy(&ping_ns, d_mem + 2, sizeof(uint64_t), cudaMemcpyDeviceToHost);
  out->hbm_sync_rtt_us = (static_cast<double>(ping_ns) / 1000.0) / kPingIters;

  // 3. cuStreamWriteValue64 & cuStreamWaitValue64 overhead (us)
  if (out->supports_stream_mem_ops) {
    cudaMemset(d_mem, 0, sizeof(uint64_t));
    auto w0 = std::chrono::steady_clock::now();
    for (int i = 1; i <= 200; ++i) {
      cuStreamWriteValue64(reinterpret_cast<CUstream>(s1),
                           reinterpret_cast<CUdeviceptr>(d_mem),
                           static_cast<cuuint64_t>(i),
                           CU_STREAM_WRITE_VALUE_DEFAULT);
    }
    cudaStreamSynchronize(s1);
    auto w1 = std::chrono::steady_clock::now();
    out->hw_write_value_us =
        std::chrono::duration<double, std::micro>(w1 - w0).count() / 200.0;

    auto wt0 = std::chrono::steady_clock::now();
    for (int i = 1; i <= 200; ++i) {
      cuStreamWaitValue64(reinterpret_cast<CUstream>(s1),
                          reinterpret_cast<CUdeviceptr>(d_mem),
                          200ULL,
                          CU_STREAM_WAIT_VALUE_GEQ);
    }
    cudaStreamSynchronize(s1);
    auto wt1 = std::chrono::steady_clock::now();
    out->hw_wait_value_us =
        std::chrono::duration<double, std::micro>(wt1 - wt0).count() / 200.0;
  }

  // 4. CDP2 Tail-Launch inter-CTA gap (us)
  uint64_t* d_gap = nullptr;
  cudaMalloc(&d_gap, sizeof(uint64_t));
  cudaMemset(d_gap, 0, sizeof(uint64_t));
  const int kCdpIters = 50;
  cdp_tail_probe_kernel<<<1, 1, 0, s1>>>(kCdpIters, 0ULL, d_gap);
  cudaStreamSynchronize(s1);
  uint64_t gap_ns = 0;
  cudaMemcpy(&gap_ns, d_gap, sizeof(uint64_t), cudaMemcpyDeviceToHost);
  out->cdp_tail_gap_us = (static_cast<double>(gap_ns) / 1000.0) / kCdpIters;
  cudaFree(d_gap);

  // 5. Mapped stop_flag yield drain latency (us)
  int32_t* h_flags = nullptr;
  int32_t* d_flags = nullptr;
  cudaHostAlloc(&h_flags, 2 * sizeof(int32_t), cudaHostAllocMapped);
  cudaHostGetDevicePointer(&d_flags, h_flags, 0);
  h_flags[0] = 0;
  h_flags[1] = 0;
  yield_probe_kernel<<<1, 1, 0, s1>>>(d_flags, d_flags + 1);
  while (__atomic_load_n(&h_flags[1], __ATOMIC_ACQUIRE) == 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(5));
  }
  auto y0 = std::chrono::steady_clock::now();
  __atomic_store_n(&h_flags[0], 1, __ATOMIC_RELEASE);
  cudaStreamSynchronize(s1);
  auto y1 = std::chrono::steady_clock::now();
  out->sync_yield_drain_us = std::chrono::duration<double, std::micro>(y1 - y0).count();
  cudaFreeHost(h_flags);

  cudaFree(d_mem);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s2);
  return 0;
}

}  // extern "C"
