import os

# 在初始化 CUDA 前设置，避免硬件队列冲突与同步 cudaFree 引发全设备阻塞
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")

import time
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# ==============================================================================
# 1. CUDA C++ 实现：Persistent Kernel (1 block, 256 threads) + HBM 同步原语
# ==============================================================================
cpp_source = r"""
#include <torch/extension.h>
#include <cstdint>

void start_persistent();
void stop_persistent();
uint64_t hbm_submit_task(torch::Tensor in_tensor, torch::Tensor out_tensor, float scale);
void hbm_wait_task(uint64_t target_seq);
"""

cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t err = (expr);                                                 \
    if (err != cudaSuccess) {                                                 \
      throw std::runtime_error(std::string("CUDA error: ") +                  \
                               cudaGetErrorString(err));                      \
    }                                                                         \
  } while (0)

constexpr uint64_t RING_SIZE = 32;
constexpr uint64_t RING_MASK = RING_SIZE - 1;

struct TaskCmd {
  const float* in_ptr;
  float* out_ptr;
  int64_t numel;
  float scale;
  uint64_t seq_id;
};

// 位于 HBM 的控制块：submit_seq 与 ack_seq 独立缓存行，避免伪共享
struct alignas(128) HbmControlBlock {
  alignas(128) uint64_t submit_seq;  // compute_stream 的 submit_kernel 写入
  alignas(128) uint64_t ack_seq;     // persistent_worker 完成任务后写入
  alignas(128) TaskCmd ring[RING_SIZE];
};

// 位于 Mapped Pinned Host Memory 的控制块：Host 侧零 CUDA API 阻塞完成启停握手
struct HostControlBlock {
  int32_t stop_flag;
  int32_t ready_flag;
};

// -------------------- 硬件级内存序与退让原语 (SM70+) --------------------
__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
  uint64_t val;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
#else
  val = atomicAdd(const_cast<unsigned long long*>(
                      reinterpret_cast<const unsigned long long*>(ptr)), 0ULL);
  __threadfence();
#endif
  return val;
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
  __threadfence();
  atomicExch(reinterpret_cast<unsigned long long*>(ptr),
             static_cast<unsigned long long>(val));
#endif
}

__device__ __forceinline__ int32_t ld_acquire_sys_i32(const int32_t* ptr) {
  int32_t val;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = atomicAdd_system(const_cast<int32_t*>(ptr), 0);
  __threadfence_system();
#endif
  return val;
}

__device__ __forceinline__ void st_release_sys_i32(int32_t* ptr, int32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ void gpu_nanosleep(unsigned int ns) {
#if __CUDA_ARCH__ >= 700
  __nanosleep(ns);
#endif
}

// -------------------- 1. 常驻 Persistent Kernel (1 block, 256 threads) --------------------
__global__ void __launch_bounds__(256, 1)
persistent_worker_kernel(HbmControlBlock* __restrict__ ctrl,
                         HostControlBlock* __restrict__ host_ctrl) {
  const int tid = threadIdx.x;
  __shared__ TaskCmd s_cmd;
  __shared__ int s_exit;

  // Startup Ready 握手：通知 Host 常驻 Kernel 已真实调度到 SM 上
  if (tid == 0) {
    st_release_sys_i32(&host_ctrl->ready_flag, 1);
  }

  uint64_t processed_seq = 0;

  while (true) {
    // 仅 tid == 0 轮询，其余 7 个 warp 停在硬件屏障 __syncthreads() 上不消耗发射槽位
    if (tid == 0) {
      int should_exit = 0;
      while (true) {
        uint64_t submitted = ld_acquire_gpu_u64(&ctrl->submit_seq);
        if (submitted > processed_seq) {
          uint64_t next_seq = processed_seq + 1;
          s_cmd = ctrl->ring[next_seq & RING_MASK];
          should_exit = 0;
          break;
        }
        if (ld_acquire_sys_i32(&host_ctrl->stop_flag) != 0) {
          should_exit = 1;
          break;
        }
        // 空闲休眠 ~1us，避免空转抢占 SM 调度器与 L2 带宽
        gpu_nanosleep(1000);
      }
      s_exit = should_exit;
    }
    __syncthreads();

    if (s_exit) {
      break;
    }

    // 256 个线程协同处理 HBM 中的 Tensor（示例计算：y = x * scale + 1.0）
    const float* in_ptr = s_cmd.in_ptr;
    float* out_ptr = s_cmd.out_ptr;
    const int64_t n = s_cmd.numel;
    const float scale = s_cmd.scale;

    for (int64_t idx = tid; idx < n; idx += blockDim.x) {
      out_ptr[idx] = in_ptr[idx] * scale + 1.0f;
    }

    // 关键内存序：各线程先刷新自身 HBM 写 -> 块内同步 -> tid==0 release 发布 ack_seq
    __threadfence();
    __syncthreads();

    processed_seq += 1;
    if (tid == 0) {
      st_release_gpu_u64(&ctrl->ack_seq, processed_seq);
    }
  }
}

// -------------------- 2. 主流派发 Kernel (1 block, 1 thread) --------------------
__global__ void hbm_submit_kernel(HbmControlBlock* __restrict__ ctrl,
                                  const HostControlBlock* __restrict__ host_ctrl,
                                  const float* in_ptr,
                                  float* out_ptr,
                                  int64_t numel,
                                  float scale,
                                  uint64_t seq_id) {
  // 背压保护：若环形队列满，等待 persistent kernel 消费空出槽位
  while (ld_acquire_gpu_u64(&ctrl->ack_seq) + RING_SIZE < seq_id) {
    if (ld_acquire_sys_i32(&host_ctrl->stop_flag) != 0) return;
    gpu_nanosleep(200);
  }

  TaskCmd& slot = ctrl->ring[seq_id & RING_MASK];
  slot.in_ptr = in_ptr;
  slot.out_ptr = out_ptr;
  slot.numel = numel;
  slot.scale = scale;
  slot.seq_id = seq_id;

  __threadfence();
  st_release_gpu_u64(&ctrl->submit_seq, seq_id);
}

// -------------------- 3. 主流等待 Kernel (1 block, 1 thread) --------------------
__global__ void hbm_wait_kernel(const HbmControlBlock* __restrict__ ctrl,
                                const HostControlBlock* __restrict__ host_ctrl,
                                uint64_t target_seq) {
  while (ld_acquire_gpu_u64(&ctrl->ack_seq) < target_seq) {
    if (ld_acquire_sys_i32(&host_ctrl->stop_flag) != 0) return;
    gpu_nanosleep(200);
  }
}

// -------------------- 运行时状态管理 --------------------
namespace {
cudaStream_t g_persist_stream = nullptr;
HbmControlBlock* g_ctrl_hbm = nullptr;
HostControlBlock* g_host_ctrl = nullptr;
HostControlBlock* g_dev_ctrl = nullptr;
uint64_t g_next_seq = 1;
bool g_running = false;
}  // namespace

void start_persistent() {
  if (g_running) return;

  // 1. 创建高优先级 Non-Blocking Stream（绕开 Legacy Default Stream 0）
  int low_prio = 0, high_prio = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
  CUDA_CHECK(cudaStreamCreateWithPriority(
      &g_persist_stream, cudaStreamNonBlocking, high_prio));

  // 2. 分配 HBM 控制块并清零
  CUDA_CHECK(cudaMalloc(&g_ctrl_hbm, sizeof(HbmControlBlock)));
  CUDA_CHECK(cudaMemsetAsync(g_ctrl_hbm, 0, sizeof(HbmControlBlock), g_persist_stream));
  CUDA_CHECK(cudaStreamSynchronize(g_persist_stream));

  // 3. 分配 Mapped Pinned Host Memory 用于零阻塞启停握手
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&g_host_ctrl),
                           sizeof(HostControlBlock), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(
      reinterpret_cast<void**>(&g_dev_ctrl), g_host_ctrl, 0));
  __atomic_store_n(&g_host_ctrl->stop_flag, 0, __ATOMIC_RELEASE);
  __atomic_store_n(&g_host_ctrl->ready_flag, 0, __ATOMIC_RELEASE);

  g_next_seq = 1;

  // 4. 启动常驻 Kernel：1 block, 256 threads
  persistent_worker_kernel<<<1, 256, 0, g_persist_stream>>>(g_ctrl_hbm, g_dev_ctrl);
  CUDA_CHECK(cudaGetLastError());

  // 5. 等待 Startup Ready 握手，确保常驻 Kernel 已稳稳落到 SM 上再返回
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (__atomic_load_n(&g_host_ctrl->ready_flag, __ATOMIC_ACQUIRE) == 0) {
    if (std::chrono::steady_clock::now() > deadline) {
      __atomic_store_n(&g_host_ctrl->stop_flag, 1, __ATOMIC_RELEASE);
      throw std::runtime_error(
          "Persistent kernel failed to start on SM within 2s. "
          "Check CUDA_LAUNCH_BLOCKING / CUDA_DEVICE_MAX_CONNECTIONS / SM occupancy.");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(10));
  }

  g_running = true;
}

void stop_persistent() {
  if (!g_running) return;

  __atomic_store_n(&g_host_ctrl->stop_flag, 1, __ATOMIC_RELEASE);
  CUDA_CHECK(cudaStreamSynchronize(g_persist_stream));

  CUDA_CHECK(cudaFreeHost(g_host_ctrl));
  CUDA_CHECK(cudaFree(g_ctrl_hbm));
  CUDA_CHECK(cudaStreamDestroy(g_persist_stream));

  g_host_ctrl = nullptr;
  g_dev_ctrl = nullptr;
  g_ctrl_hbm = nullptr;
  g_persist_stream = nullptr;
  g_running = false;
}

uint64_t hbm_submit_task(torch::Tensor in_tensor, torch::Tensor out_tensor, float scale) {
  TORCH_CHECK(g_running, "Persistent kernel is not running!");
  TORCH_CHECK(in_tensor.is_cuda() && out_tensor.is_cuda(), "Tensors must be on CUDA");
  TORCH_CHECK(in_tensor.is_contiguous() && out_tensor.is_contiguous(), "Tensors must be contiguous");
  TORCH_CHECK(in_tensor.scalar_type() == torch::kFloat32 &&
              out_tensor.scalar_type() == torch::kFloat32, "Only float32 supported in baseline");
  TORCH_CHECK(in_tensor.numel() == out_tensor.numel(), "Shape mismatch");

  cudaStream_t compute_stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(compute_stream != nullptr,
              "DO NOT run on Legacy Default Stream (stream 0)! Wrap model in torch.cuda.Stream().");

  uint64_t seq = g_next_seq++;
  hbm_submit_kernel<<<1, 1, 0, compute_stream>>>(
      g_ctrl_hbm, g_dev_ctrl,
      in_tensor.data_ptr<float>(), out_tensor.data_ptr<float>(),
      in_tensor.numel(), scale, seq);
  CUDA_CHECK(cudaGetLastError());
  return seq;
}

void hbm_wait_task(uint64_t target_seq) {
  TORCH_CHECK(g_running, "Persistent kernel is not running!");
  cudaStream_t compute_stream = at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(compute_stream != nullptr,
              "DO NOT run on Legacy Default Stream (stream 0)!");

  hbm_wait_kernel<<<1, 1, 0, compute_stream>>>(g_ctrl_hbm, g_dev_ctrl, target_seq);
  CUDA_CHECK(cudaGetLastError());
}
"""

ext = load_inline(
    name="persistent_hbm_sync_ext",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["start_persistent", "stop_persistent", "hbm_submit_task", "hbm_wait_task"],
    extra_cuda_cflags=["-O3", "-maxrregcount=32"],
    verbose=False,
)


# ==============================================================================
# 2. Python 侧封装：保活 Tensor 引用，防止 Caching Allocator 提前复用显存
# ==============================================================================
class HbmTaskHandle:
    def __init__(self, seq_id: int, in_tensor: torch.Tensor, out_tensor: torch.Tensor):
        self.seq_id = seq_id
        self._in_ref = in_tensor
        self._out_ref = out_tensor

    def wait(self) -> torch.Tensor:
        ext.hbm_wait_task(self.seq_id)
        out = self._out_ref
        self._in_ref = None
        self._out_ref = None
        return out


def submit_to_persistent(x: torch.Tensor, scale: float) -> HbmTaskHandle:
    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    seq_id = ext.hbm_submit_task(x_c, y, scale)
    return HbmTaskHandle(seq_id, x_c, y)


# ==============================================================================
# 3. PyTorch 模型协同示例：Layer1 -> HBM 派发 -> 与 Layer2 并发重叠 -> HBM 汇聚 -> Layer3
# ==============================================================================
class HybridModel(nn.Module):
    def __init__(self, dim: int = 2048):
        super().__init__()
        self.layer1 = nn.Linear(dim, dim)
        self.main_branch = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.layer3 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, use_persistent: bool = True) -> torch.Tensor:
        h1 = torch.relu(self.layer1(x))

        if use_persistent:
            task = submit_to_persistent(h1, scale=2.5)
            h_main = self.main_branch(h1)
            side_out = task.wait()
        else:
            h_main = self.main_branch(h1)
            side_out = h1 * 2.5 + 1.0

        return self.layer3(h_main + side_out)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda:0")

    model = HybridModel(dim=2048).to(device).eval()
    x = torch.randn(32, 2048, device=device, dtype=torch.float32)

    compute_stream = torch.cuda.Stream(device=device)

    # 启动常驻 Kernel 前先 Warmup，初始化 cuBLAS Handle 与显存缓存池
    with torch.no_grad(), torch.cuda.stream(compute_stream):
        for _ in range(3):
            ref_out = model(x, use_persistent=False)
    compute_stream.synchronize()

    print("Starting persistent kernel (1 block, 256 threads)...")
    ext.start_persistent()

    try:
        with torch.no_grad(), torch.cuda.stream(compute_stream):
            t0 = time.perf_counter()
            for _ in range(20):
                out = model(x, use_persistent=True)
            compute_stream.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000

        max_err = (out - ref_out).abs().max().item()
        print(f"20 steps finished in {elapsed_ms:.2f} ms | max abs error vs ref = {max_err:.6e}")
        assert torch.allclose(out, ref_out, atol=1e-4, rtol=1e-4), "Result mismatch!"
        print("SUCCESS: PyTorch model and persistent kernel synced cleanly via HBM!")
    finally:
        ext.stop_persistent()
        print("Persistent kernel stopped cleanly.")


if __name__ == "__main__":
    main()
