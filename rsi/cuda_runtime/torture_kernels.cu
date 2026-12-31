// Real-GPU D1-D6 Torture Kernels & Sim-to-Real Silicon Calibration Micro-Benchmarks
// Build: nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_90 -rdc=true torture_kernels.cu -o libtorture_kernels.so -lcuda -lcudadevrt

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>

namespace cg = cooperative_groups;

// Binary ABI matched 1:1 with SiliconCalibrationOut in rsi/cuda_runtime/gpu_worker.py.
// Layout: 18 x int32_t (72 bytes, 8-byte aligned) followed by 9 x double (72 bytes).
struct SiliconCalibrationOut {
  int32_t total_sms;
  int32_t cc_major;
  int32_t cc_minor;
  int32_t supports_green_ctx;
  int32_t supports_stream_mem_ops;
  int32_t supports_coop_launch;
  int32_t green_ctx_blocks_device_sync;  // 1 = blocks, 0 = independent, -1 = untested
  int32_t rtt_mode;                      // 1 = coop_2sm, 2 = intra_cta_2warp, 0 = failed
  int32_t coop_sm0;
  int32_t coop_sm1;
  int32_t cross_stream_concurrent;       // 1 = co-resident, 0 = serialized/timeout, -1 = untested
  int32_t step_status_host_launch;       // 0 = ok, else cudaError_t / negative code
  int32_t step_status_coop_rtt;
  int32_t step_status_intra_cta_rtt;
  int32_t step_status_cross_stream;
  int32_t step_status_stream_mem_ops;
  int32_t step_status_cdp_tail;
  int32_t step_status_yield_drain;
  double host_launch_overhead_us;
  double hbm_sync_rtt_us;                // Primary RTT (coop_2sm if valid, else intra_cta_rtt_us)
  double coop_2sm_rtt_us;
  double intra_cta_rtt_us;
  double cross_stream_rtt_us;
  double hw_write_value_us;
  double hw_wait_value_us;
  double cdp_tail_gap_us;
  double sync_yield_drain_us;
};

struct alignas(128) PingPongBuf {
  alignas(128) uint64_t ping;
  alignas(128) uint64_t pong;
  alignas(128) uint64_t total_ns;
  alignas(128) int32_t timed_out;
  int32_t sm0;
  int32_t sm1;
  int32_t completed_iters;
};

__device__ __forceinline__ uint64_t gt_ns() {
  uint64_t ns;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(ns));
  return ns;
}

__device__ __forceinline__ uint32_t read_smid() {
  uint32_t smid = 0;
  asm volatile("mov.u32 %0, %smid;" : "=r"(smid));
  return smid;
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

__device__ __forceinline__ void st_rel_sys_i32(int32_t* p, int32_t v) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  __threadfence_system();
  atomicExch_system(p, v);
#endif
}

// Hard hardware safety cap for torture wait loops (15s >> 5s watchdog timeout)
// so killed/interrupted runs never leave infinite 100%-GPU zombie kernels.
constexpr uint64_t kTortureHardBailoutNs = 15000000000ULL;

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
    uint64_t wait_start = gt_ns();
    while (ld_acq_u64(wait_ack_ptr) < wait_target) {
      if ((gt_ns() - wait_start) > kTortureHardBailoutNs) break;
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
      uint64_t wait_start = gt_ns();
      while (atomicAdd(release_flag, 0U) == 0U) {
        if ((gt_ns() - wait_start) > kTortureHardBailoutNs) break;
#if __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
      }
    }
  }
  __syncthreads();
}

// -------------------- Silicon Calibration Kernels (All Self-Expiring via %globaltimer) --------------------
__global__ void empty_noop_kernel() {}

// 2a. Guaranteed Co-Resident 2-SM Cross-SM Ping-Pong via cudaLaunchCooperativeKernel(grid=2, block=1).
// Dynamic SMEM (~60% of per-SM opt-in smem) forces block 0 and block 1 onto 2 distinct SMs
// with zero cross-stream co-residency deadlock risk.
__global__ void coop_2sm_ping_pong_kernel(PingPongBuf* buf,
                                          int iters,
                                          uint64_t timeout_ns,
                                          int has_dyn_smem) {
  extern __shared__ unsigned char dyn_smem[];
  if (has_dyn_smem && threadIdx.x == 0) {
    dyn_smem[0] = static_cast<unsigned char>(blockIdx.x & 0xFF);
  }
  cg::grid_group grid = cg::this_grid();
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) buf->sm0 = static_cast<int32_t>(read_smid());
    if (blockIdx.x == 1) buf->sm1 = static_cast<int32_t>(read_smid());
  }
  grid.sync();
  if (threadIdx.x != 0) return;

  uint64_t t0 = gt_ns();
  int completed = 0;
  if (blockIdx.x == 0) {
    for (int i = 1; i <= iters; ++i) {
      st_rel_u64(&buf->ping, static_cast<uint64_t>(i));
      uint32_t spins = 0;
      bool ok = true;
      while (ld_acq_u64(&buf->pong) < static_cast<uint64_t>(i)) {
        if ((++spins & 63U) == 0U) {
          if (atomicAdd(&buf->timed_out, 0) != 0 || (gt_ns() - t0) > timeout_ns) {
            atomicExch(&buf->timed_out, 1);
            ok = false;
            break;
          }
        }
      }
      if (!ok) break;
      completed = i;
    }
    buf->total_ns = gt_ns() - t0;
    buf->completed_iters = completed;
  } else if (blockIdx.x == 1) {
    for (int i = 1; i <= iters; ++i) {
      uint32_t spins = 0;
      bool ok = true;
      while (ld_acq_u64(&buf->ping) < static_cast<uint64_t>(i)) {
        if ((++spins & 63U) == 0U) {
          if (atomicAdd(&buf->timed_out, 0) != 0 || (gt_ns() - t0) > timeout_ns) {
            atomicExch(&buf->timed_out, 1);
            ok = false;
            break;
          }
        }
      }
      if (!ok) break;
      st_rel_u64(&buf->pong, static_cast<uint64_t>(i));
    }
  }
}

// 2b. Guaranteed Co-Resident Intra-CTA 2-Warp Ping-Pong (<<<1, 64>>>: warp0 tid=0 vs warp1 tid=32).
// Works even on devices without cooperative launch and avoids intra-warp SIMT reconvergence hazards.
__global__ void intra_cta_ping_pong_kernel(PingPongBuf* buf, int iters, uint64_t timeout_ns) {
  __syncthreads();
  if (threadIdx.x != 0 && threadIdx.x != 32) return;

  uint64_t t0 = gt_ns();
  int completed = 0;
  if (threadIdx.x == 0) {
    for (int i = 1; i <= iters; ++i) {
      st_rel_u64(&buf->ping, static_cast<uint64_t>(i));
      uint32_t spins = 0;
      bool ok = true;
      while (ld_acq_u64(&buf->pong) < static_cast<uint64_t>(i)) {
        if ((++spins & 63U) == 0U) {
          if (atomicAdd(&buf->timed_out, 0) != 0 || (gt_ns() - t0) > timeout_ns) {
            atomicExch(&buf->timed_out, 1);
            ok = false;
            break;
          }
        }
      }
      if (!ok) break;
      completed = i;
    }
    buf->total_ns = gt_ns() - t0;
    buf->completed_iters = completed;
  } else {
    for (int i = 1; i <= iters; ++i) {
      uint32_t spins = 0;
      bool ok = true;
      while (ld_acq_u64(&buf->ping) < static_cast<uint64_t>(i)) {
        if ((++spins & 63U) == 0U) {
          if (atomicAdd(&buf->timed_out, 0) != 0 || (gt_ns() - t0) > timeout_ns) {
            atomicExch(&buf->timed_out, 1);
            ok = false;
            break;
          }
        }
      }
      if (!ok) break;
      st_rel_u64(&buf->pong, static_cast<uint64_t>(i));
    }
  }
}

// 2c. Strictly Bounded Cross-Stream Concurrency Diagnostic (exits in <= timeout_ns if serialized!).
__global__ void cross_stream_responder_kernel(PingPongBuf* buf, int iters, uint64_t timeout_ns) {
  if (threadIdx.x != 0) return;
  uint64_t t0 = gt_ns();
  for (int i = 1; i <= iters; ++i) {
    uint32_t spins = 0;
    while (ld_acq_u64(&buf->ping) < static_cast<uint64_t>(i)) {
      if ((++spins & 63U) == 0U) {
        if (atomicAdd(&buf->timed_out, 0) != 0 || (gt_ns() - t0) > timeout_ns) {
          atomicExch(&buf->timed_out, 1);
          return;
        }
      }
    }
    st_rel_u64(&buf->pong, static_cast<uint64_t>(i));
  }
}

__global__ void cross_stream_initiator_kernel(PingPongBuf* buf, int iters, uint64_t timeout_ns) {
  if (threadIdx.x != 0) return;
  if (atomicAdd(&buf->timed_out, 0) != 0) {
    buf->completed_iters = 0;
    buf->total_ns = 0;
    return;
  }
  uint64_t t0 = gt_ns();
  int completed = 0;
  for (int i = 1; i <= iters; ++i) {
    st_rel_u64(&buf->ping, static_cast<uint64_t>(i));
    uint32_t spins = 0;
    bool ok = true;
    while (ld_acq_u64(&buf->pong) < static_cast<uint64_t>(i)) {
      if ((++spins & 63U) == 0U) {
        if (atomicAdd(&buf->timed_out, 0) != 0 || (gt_ns() - t0) > timeout_ns) {
          atomicExch(&buf->timed_out, 1);
          ok = false;
          break;
        }
      }
    }
    if (!ok) break;
    completed = i;
  }
  buf->total_ns = gt_ns() - t0;
  buf->completed_iters = completed;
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
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 11060) && (__CUDA_ARCH__ >= 700)
    cdp_tail_probe_kernel<<<1, 1, 0, cudaStreamTailLaunch>>>(remaining - 1, exit_ns, gap_sum_ns);
#else
    (void)exit_ns;
#endif
  }
}

__global__ void yield_probe_kernel(const int32_t* host_stop_flag,
                                   int32_t* host_ready_flag,
                                   uint64_t timeout_ns) {
  if (threadIdx.x != 0) return;
  st_rel_sys_i32(host_ready_flag, 1);
  uint64_t t0 = gt_ns();
  while (ld_acq_sys_i32(host_stop_flag) == 0) {
    if ((gt_ns() - t0) > timeout_ns) break;
#if __CUDA_ARCH__ >= 700
    __nanosleep(50);
#endif
  }
}

namespace {
int ensure_device_ctx(int device_id) {
  cudaError_t cerr = cudaSetDevice(device_id);
  if (cerr != cudaSuccess) return static_cast<int>(cerr);
  // Materialize primary CUDA context before any Driver API calls (cuDevice*, cuStream*).
  cerr = cudaFree(0);
  if (cerr != cudaSuccess) return static_cast<int>(cerr);
  CUresult cu_res = cuInit(0);
  if (cu_res != CUDA_SUCCESS) return -100 - static_cast<int>(cu_res);
  return 0;
}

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
    cudaError_t err = cudaFuncSetAttribute(
        kernel_func, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(target));
    if (err != cudaSuccess) {
      cudaGetLastError();  // clear sticky error and fall back to default 48KB cap
      target = 48 * 1024;
    }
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

// -------------------- Per-Step Silicon Calibration Entry Points --------------------

int torture_cal_device_info(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(SiliconCalibrationOut));
  out->green_ctx_blocks_device_sync = -1;
  out->coop_sm0 = -1;
  out->coop_sm1 = -1;
  out->cross_stream_concurrent = -1;

  int rc = ensure_device_ctx(device_id);
  if (rc != 0) return rc;

  CUdevice cu_dev = 0;
  CUresult cu_res = cuDeviceGet(&cu_dev, device_id);
  if (cu_res != CUDA_SUCCESS) return -100 - static_cast<int>(cu_res);

  cuDeviceGetAttribute(&out->total_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cu_dev);
  cuDeviceGetAttribute(&out->cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev);
  cuDeviceGetAttribute(&out->cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev);
#ifdef CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1
  cuDeviceGetAttribute(
      &out->supports_stream_mem_ops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, cu_dev);
#else
  out->supports_stream_mem_ops = 0;
#endif
  cudaDeviceGetAttribute(&out->supports_coop_launch, cudaDevAttrCooperativeLaunch, device_id);
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
  out->supports_green_ctx = 1;
#else
  out->supports_green_ctx = 0;
#endif
  return 0;
}

int torture_cal_host_launch(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_host_launch = rc;
    return rc;
  }

  cudaStream_t s1 = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    out->step_status_host_launch = static_cast<int>(err);
    return static_cast<int>(err);
  }

  empty_noop_kernel<<<1, 1, 0, s1>>>();
  err = cudaStreamSynchronize(s1);
  if (err == cudaSuccess) {
    auto t0 = std::chrono::steady_clock::now();
    const int kLaunchIters = 200;
    for (int i = 0; i < kLaunchIters; ++i) {
      empty_noop_kernel<<<1, 1, 0, s1>>>();
    }
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaStreamSynchronize(s1);
    auto t1 = std::chrono::steady_clock::now();
    if (err == cudaSuccess) {
      out->host_launch_overhead_us =
          std::chrono::duration<double, std::micro>(t1 - t0).count() / kLaunchIters;
    }
  }
  cudaStreamDestroy(s1);
  out->step_status_host_launch = static_cast<int>(err);
  return static_cast<int>(err);
}

int torture_cal_coop_2sm_rtt(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_coop_rtt = rc;
    return rc;
  }

  int coop_ok = 0;
  int sms = 0;
  cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, device_id);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id);
  if (!coop_ok || sms < 2) {
    out->step_status_coop_rtt = -10;
    return -10;
  }

  cudaStream_t s1 = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    out->step_status_coop_rtt = static_cast<int>(err);
    return static_cast<int>(err);
  }

  PingPongBuf* d_buf = nullptr;
  err = cudaMalloc(&d_buf, sizeof(PingPongBuf));
  if (err != cudaSuccess) {
    cudaStreamDestroy(s1);
    out->step_status_coop_rtt = static_cast<int>(err);
    return static_cast<int>(err);
  }
  cudaMemset(d_buf, 0, sizeof(PingPongBuf));

  // Force 1 CTA/SM via dynamic SMEM so block 0 and block 1 land on 2 distinct SMs.
  size_t smem = choose_full_sm_smem_bytes(
      device_id, reinterpret_cast<const void*>(coop_2sm_ping_pong_kernel));
  int max_blocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks, coop_2sm_ping_pong_kernel, 1, smem);
  int has_dyn_smem = 1;
  if (max_blocks < 1) {
    smem = 0;
    has_dyn_smem = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, coop_2sm_ping_pong_kernel, 1, 0);
  }

  int iters = 200;
  uint64_t timeout_ns = 500000000ULL;  // 500 ms hardware %globaltimer bailout
  void* args[] = {&d_buf, &iters, &timeout_ns, &has_dyn_smem};
  err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(coop_2sm_ping_pong_kernel),
      dim3(2, 1, 1),
      dim3(1, 1, 1),
      args,
      smem,
      s1);
  if (err == cudaSuccess) err = cudaStreamSynchronize(s1);

  if (err == cudaSuccess) {
    PingPongBuf h_buf{};
    err = cudaMemcpy(&h_buf, d_buf, sizeof(PingPongBuf), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
      out->coop_sm0 = h_buf.sm0;
      out->coop_sm1 = h_buf.sm1;
      if (h_buf.timed_out == 0 && h_buf.completed_iters == iters) {
        out->coop_2sm_rtt_us = (static_cast<double>(h_buf.total_ns) / 1000.0) / iters;
        out->hbm_sync_rtt_us = out->coop_2sm_rtt_us;
        out->rtt_mode = 1;  // coop_2sm
        out->step_status_coop_rtt = 0;
      } else {
        out->step_status_coop_rtt = -2;  // hardware timeout bailout
      }
    } else {
      out->step_status_coop_rtt = static_cast<int>(err);
    }
  } else {
    cudaGetLastError();  // clear sticky error before fallback step
    out->step_status_coop_rtt = static_cast<int>(err);
  }

  cudaFree(d_buf);
  cudaStreamDestroy(s1);
  return out->step_status_coop_rtt;
}

int torture_cal_intra_cta_rtt(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_intra_cta_rtt = rc;
    return rc;
  }

  cudaStream_t s1 = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    out->step_status_intra_cta_rtt = static_cast<int>(err);
    return static_cast<int>(err);
  }

  PingPongBuf* d_buf = nullptr;
  err = cudaMalloc(&d_buf, sizeof(PingPongBuf));
  if (err != cudaSuccess) {
    cudaStreamDestroy(s1);
    out->step_status_intra_cta_rtt = static_cast<int>(err);
    return static_cast<int>(err);
  }
  cudaMemset(d_buf, 0, sizeof(PingPongBuf));

  const int kIters = 200;
  const uint64_t kTimeoutNs = 500000000ULL;  // 500 ms hardware %globaltimer bailout
  intra_cta_ping_pong_kernel<<<1, 64, 0, s1>>>(d_buf, kIters, kTimeoutNs);
  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaStreamSynchronize(s1);

  if (err == cudaSuccess) {
    PingPongBuf h_buf{};
    err = cudaMemcpy(&h_buf, d_buf, sizeof(PingPongBuf), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess && h_buf.timed_out == 0 && h_buf.completed_iters == kIters) {
      out->intra_cta_rtt_us = (static_cast<double>(h_buf.total_ns) / 1000.0) / kIters;
      if (out->rtt_mode == 0) {
        out->hbm_sync_rtt_us = out->intra_cta_rtt_us;
        out->rtt_mode = 2;  // intra_cta_2warp fallback
      }
      out->step_status_intra_cta_rtt = 0;
    } else if (err == cudaSuccess) {
      out->step_status_intra_cta_rtt = -2;
    } else {
      out->step_status_intra_cta_rtt = static_cast<int>(err);
    }
  } else {
    cudaGetLastError();
    out->step_status_intra_cta_rtt = static_cast<int>(err);
  }

  cudaFree(d_buf);
  cudaStreamDestroy(s1);
  return out->step_status_intra_cta_rtt;
}

int torture_cal_cross_stream_probe(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_cross_stream = rc;
    return rc;
  }

  int low_p = 0, high_p = 0;
  cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
  cudaStream_t s_hi = nullptr, s_lo = nullptr;
  cudaError_t err = cudaStreamCreateWithPriority(&s_hi, cudaStreamNonBlocking, high_p);
  if (err == cudaSuccess) {
    err = cudaStreamCreateWithPriority(&s_lo, cudaStreamNonBlocking, low_p);
  }
  if (err != cudaSuccess) {
    if (s_hi) cudaStreamDestroy(s_hi);
    if (s_lo) cudaStreamDestroy(s_lo);
    out->step_status_cross_stream = static_cast<int>(err);
    return static_cast<int>(err);
  }

  PingPongBuf* d_buf = nullptr;
  err = cudaMalloc(&d_buf, sizeof(PingPongBuf));
  if (err != cudaSuccess) {
    cudaStreamDestroy(s_hi);
    cudaStreamDestroy(s_lo);
    out->step_status_cross_stream = static_cast<int>(err);
    return static_cast<int>(err);
  }
  cudaMemset(d_buf, 0, sizeof(PingPongBuf));

  // Strictly bounded 200 ms hardware %globaltimer probe: never hangs even if streams serialize!
  const int kProbeIters = 50;
  const uint64_t kProbeTimeoutNs = 200000000ULL;  // 200 ms
  cross_stream_responder_kernel<<<1, 1, 0, s_hi>>>(d_buf, kProbeIters, kProbeTimeoutNs);
  err = cudaGetLastError();
  if (err == cudaSuccess) {
    cross_stream_initiator_kernel<<<1, 1, 0, s_lo>>>(d_buf, kProbeIters, kProbeTimeoutNs);
    err = cudaGetLastError();
  }
  if (err == cudaSuccess) err = cudaStreamSynchronize(s_hi);
  if (err == cudaSuccess) err = cudaStreamSynchronize(s_lo);

  if (err == cudaSuccess) {
    PingPongBuf h_buf{};
    err = cudaMemcpy(&h_buf, d_buf, sizeof(PingPongBuf), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
      if (h_buf.timed_out == 0 && h_buf.completed_iters == kProbeIters) {
        out->cross_stream_concurrent = 1;
        out->cross_stream_rtt_us = (static_cast<double>(h_buf.total_ns) / 1000.0) / kProbeIters;
      } else {
        out->cross_stream_concurrent = 0;
        out->cross_stream_rtt_us = 0.0;
      }
      out->step_status_cross_stream = 0;
    } else {
      out->step_status_cross_stream = static_cast<int>(err);
    }
  } else {
    cudaGetLastError();
    out->step_status_cross_stream = static_cast<int>(err);
  }

  cudaFree(d_buf);
  cudaStreamDestroy(s_hi);
  cudaStreamDestroy(s_lo);
  return out->step_status_cross_stream;
}

int torture_cal_stream_mem_ops(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_stream_mem_ops = rc;
    return rc;
  }
  if (!out->supports_stream_mem_ops) {
    out->step_status_stream_mem_ops = -10;  // not supported
    return 0;
  }

  cudaStream_t s1 = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    out->step_status_stream_mem_ops = static_cast<int>(err);
    return static_cast<int>(err);
  }

  uint64_t* d_val = nullptr;
  err = cudaMalloc(&d_val, sizeof(uint64_t));
  if (err != cudaSuccess) {
    cudaStreamDestroy(s1);
    out->step_status_stream_mem_ops = static_cast<int>(err);
    return static_cast<int>(err);
  }
  cudaMemset(d_val, 0, sizeof(uint64_t));

  CUresult cu_err = CUDA_SUCCESS;
  auto w0 = std::chrono::steady_clock::now();
  for (int i = 1; i <= 200; ++i) {
    cu_err = cuStreamWriteValue64(reinterpret_cast<CUstream>(s1),
                                  reinterpret_cast<CUdeviceptr>(d_val),
                                  static_cast<cuuint64_t>(i),
                                  CU_STREAM_WRITE_VALUE_DEFAULT);
    if (cu_err != CUDA_SUCCESS) break;
  }
  if (cu_err == CUDA_SUCCESS) err = cudaStreamSynchronize(s1);
  auto w1 = std::chrono::steady_clock::now();

  if (cu_err != CUDA_SUCCESS) {
    out->supports_stream_mem_ops = 0;
    out->step_status_stream_mem_ops = -100 - static_cast<int>(cu_err);
  } else if (err != cudaSuccess) {
    out->step_status_stream_mem_ops = static_cast<int>(err);
  } else {
    out->hw_write_value_us =
        std::chrono::duration<double, std::micro>(w1 - w0).count() / 200.0;
    // Verify write actually landed before issuing cuStreamWaitValue64 so wait can never hang!
    uint64_t readback = 0;
    err = cudaMemcpy(&readback, d_val, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess && readback == 200ULL) {
      auto wt0 = std::chrono::steady_clock::now();
      for (int i = 1; i <= 200; ++i) {
        cu_err = cuStreamWaitValue64(reinterpret_cast<CUstream>(s1),
                                     reinterpret_cast<CUdeviceptr>(d_val),
                                     200ULL,
                                     CU_STREAM_WAIT_VALUE_GEQ);
        if (cu_err != CUDA_SUCCESS) break;
      }
      if (cu_err == CUDA_SUCCESS) err = cudaStreamSynchronize(s1);
      auto wt1 = std::chrono::steady_clock::now();
      if (cu_err == CUDA_SUCCESS && err == cudaSuccess) {
        out->hw_wait_value_us =
            std::chrono::duration<double, std::micro>(wt1 - wt0).count() / 200.0;
        out->step_status_stream_mem_ops = 0;
      } else {
        out->step_status_stream_mem_ops =
            cu_err != CUDA_SUCCESS ? (-100 - static_cast<int>(cu_err)) : static_cast<int>(err);
      }
    } else {
      out->step_status_stream_mem_ops = err != cudaSuccess ? static_cast<int>(err) : -3;
    }
  }

  cudaFree(d_val);
  cudaStreamDestroy(s1);
  return out->step_status_stream_mem_ops;
}

int torture_cal_cdp_tail(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_cdp_tail = rc;
    return rc;
  }

  cudaStream_t s1 = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    out->step_status_cdp_tail = static_cast<int>(err);
    return static_cast<int>(err);
  }

  uint64_t* d_gap = nullptr;
  err = cudaMalloc(&d_gap, sizeof(uint64_t));
  if (err != cudaSuccess) {
    cudaStreamDestroy(s1);
    out->step_status_cdp_tail = static_cast<int>(err);
    return static_cast<int>(err);
  }
  cudaMemset(d_gap, 0, sizeof(uint64_t));

  const int kCdpIters = 50;
  cdp_tail_probe_kernel<<<1, 1, 0, s1>>>(kCdpIters, 0ULL, d_gap);
  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaStreamSynchronize(s1);
  if (err == cudaSuccess) {
    uint64_t gap_ns = 0;
    err = cudaMemcpy(&gap_ns, d_gap, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
      out->cdp_tail_gap_us = (static_cast<double>(gap_ns) / 1000.0) / kCdpIters;
    }
  } else {
    cudaGetLastError();
  }

  cudaFree(d_gap);
  cudaStreamDestroy(s1);
  out->step_status_cdp_tail = static_cast<int>(err);
  return static_cast<int>(err);
}

int torture_cal_yield_drain(int device_id, SiliconCalibrationOut* out) {
  if (!out) return -1;
  int rc = ensure_device_ctx(device_id);
  if (rc != 0) {
    out->step_status_yield_drain = rc;
    return rc;
  }

  cudaStream_t s1 = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  if (err != cudaSuccess) {
    out->step_status_yield_drain = static_cast<int>(err);
    return static_cast<int>(err);
  }

  // Separate stop_flag (index 0) and ready_flag (index 16) onto distinct 64B cache lines.
  int32_t* h_flags = nullptr;
  int32_t* d_flags = nullptr;
  err = cudaHostAlloc(&h_flags, 32 * sizeof(int32_t), cudaHostAllocMapped);
  if (err == cudaSuccess) err = cudaHostGetDevicePointer(&d_flags, h_flags, 0);
  if (err != cudaSuccess) {
    if (h_flags) cudaFreeHost(h_flags);
    cudaStreamDestroy(s1);
    out->step_status_yield_drain = static_cast<int>(err);
    return static_cast<int>(err);
  }
  std::memset(h_flags, 0, 32 * sizeof(int32_t));

  yield_probe_kernel<<<1, 1, 0, s1>>>(d_flags, d_flags + 16, 3000000000ULL);
  err = cudaGetLastError();
  if (err == cudaSuccess) {
    auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    bool ready = false;
    while (std::chrono::steady_clock::now() < ready_deadline) {
      if (__atomic_load_n(&h_flags[16], __ATOMIC_ACQUIRE) != 0) {
        ready = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(5));
    }
    auto y0 = std::chrono::steady_clock::now();
    __atomic_store_n(&h_flags[0], 1, __ATOMIC_RELEASE);
    err = cudaStreamSynchronize(s1);
    auto y1 = std::chrono::steady_clock::now();
    if (!ready) {
      out->step_status_yield_drain = -2;  // host ready wait timed out
    } else if (err == cudaSuccess) {
      out->sync_yield_drain_us = std::chrono::duration<double, std::micro>(y1 - y0).count();
      out->step_status_yield_drain = 0;
    } else {
      out->step_status_yield_drain = static_cast<int>(err);
    }
  } else {
    cudaGetLastError();
    out->step_status_yield_drain = static_cast<int>(err);
  }

  cudaFreeHost(h_flags);
  cudaStreamDestroy(s1);
  return out->step_status_yield_drain;
}

// Backwards-compatible all-in-one calibration entrypoint.
int torture_calibrate_silicon(int device_id, SiliconCalibrationOut* out) {
  int rc = torture_cal_device_info(device_id, out);
  if (rc != 0) return rc;
  torture_cal_host_launch(device_id, out);
  torture_cal_coop_2sm_rtt(device_id, out);
  torture_cal_intra_cta_rtt(device_id, out);
  torture_cal_cross_stream_probe(device_id, out);
  torture_cal_stream_mem_ops(device_id, out);
  torture_cal_cdp_tail(device_id, out);
  torture_cal_yield_drain(device_id, out);
  return (out->rtt_mode != 0 && out->step_status_host_launch == 0) ? 0 : -5;
}

}  // extern "C"
