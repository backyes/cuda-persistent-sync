// Auto-generated LD_PRELOAD hook shim for Genome e1d8a39ab170 (h100_p1_zero_sm_tax_1t_variant)
// Enabled hooks:
//   sync_yield_hook = True (cudaDeviceSynchronize, cuCtxSynchronize, cudaFree)
//   coop_yield_hook = True (cudaLaunchCooperativeKernel, cuLaunchCooperativeKernel)
//   sm_count_hook   = False (cudaDeviceGetAttribute & cuDeviceGetAttribute MULTIPROCESSOR_COUNT)
//   stream0_policy  = none (cudaLaunchKernel NULL stream redirect)
// Build: gcc -shared -fPIC -O2 -Wall -Wextra -Werror hook_shim_e1d8a39ab170.c -ldl -o libhook_shim_e1d8a39ab170.so

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

#ifdef HAVE_CUDA_RUNTIME_H
#include <cuda_runtime.h>
#else
typedef int cudaError_t;
typedef int CUresult;
typedef int CUdevice;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* cudaStream_t;
typedef struct { unsigned int x, y, z; } dim3;
#endif

// CUDA ABI constants (stable across CUDA 10/11/12/13)
#define CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT 16
#define ENABLE_SYNC_YIELD_HOOK             1
#define ENABLE_COOP_YIELD_HOOK             1
#define ENABLE_SM_COUNT_HOOK               0
#define ENABLE_STREAM0_REDIRECT            0

// Weak bridge symbols exported by libcandidate_<gid>.so
extern void side_scheduler_yield_and_drain(void) __attribute__((weak));
extern void side_scheduler_rearm_if_needed(void) __attribute__((weak));
extern int side_scheduler_main_sm_count(void) __attribute__((weak));
extern void* side_scheduler_redirect_stream0(void) __attribute__((weak));

// Thread-local re-entrancy guard prevents infinite recursion when our runtime calls CUDA APIs
static __thread int t_in_side_hook = 0;

static void* resolve_next(const char* sym) {
    return dlsym(RTLD_NEXT, sym);
}

// -------------------- 1. Sync / Free Yield Interception --------------------
cudaError_t cudaDeviceSynchronize(void) {
    typedef cudaError_t (*fn_t)(void);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cudaDeviceSynchronize");
    if (!real_fn) return -1;

    if (ENABLE_SYNC_YIELD_HOOK && !t_in_side_hook && side_scheduler_yield_and_drain) {
        t_in_side_hook = 1;
        side_scheduler_yield_and_drain();
        cudaError_t err = real_fn();
        if (side_scheduler_rearm_if_needed) side_scheduler_rearm_if_needed();
        t_in_side_hook = 0;
        return err;
    }
    return real_fn();
}

CUresult cuCtxSynchronize(void) {
    typedef CUresult (*fn_t)(void);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cuCtxSynchronize");
    if (!real_fn) return -1;

    if (ENABLE_SYNC_YIELD_HOOK && !t_in_side_hook && side_scheduler_yield_and_drain) {
        t_in_side_hook = 1;
        side_scheduler_yield_and_drain();
        CUresult err = real_fn();
        if (side_scheduler_rearm_if_needed) side_scheduler_rearm_if_needed();
        t_in_side_hook = 0;
        return err;
    }
    return real_fn();
}

cudaError_t cudaFree(void* devPtr) {
    typedef cudaError_t (*fn_t)(void*);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cudaFree");
    if (!real_fn) return -1;

    if (ENABLE_SYNC_YIELD_HOOK && !t_in_side_hook && side_scheduler_yield_and_drain) {
        t_in_side_hook = 1;
        side_scheduler_yield_and_drain();
        cudaError_t err = real_fn(devPtr);
        if (side_scheduler_rearm_if_needed) side_scheduler_rearm_if_needed();
        t_in_side_hook = 0;
        return err;
    }
    return real_fn(devPtr);
}

// -------------------- 2. Cooperative Kernel Yield Interception --------------------
cudaError_t cudaLaunchCooperativeKernel(const void* func,
                                        dim3 gridDim,
                                        dim3 blockDim,
                                        void** args,
                                        size_t sharedMem,
                                        cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    typedef cudaError_t (*sync_t)(cudaStream_t);
    static fn_t real_fn = NULL;
    static sync_t real_sync = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cudaLaunchCooperativeKernel");
    if (!real_sync) real_sync = (sync_t)resolve_next("cudaStreamSynchronize");
    if (!real_fn) return -1;

    if (ENABLE_COOP_YIELD_HOOK && !t_in_side_hook && side_scheduler_yield_and_drain) {
        t_in_side_hook = 1;
        side_scheduler_yield_and_drain();
        cudaError_t err = real_fn(func, gridDim, blockDim, args, sharedMem, stream);
        if (err == 0 && real_sync) real_sync(stream);
        if (side_scheduler_rearm_if_needed) side_scheduler_rearm_if_needed();
        t_in_side_hook = 0;
        return err;
    }
    return real_fn(func, gridDim, blockDim, args, sharedMem, stream);
}

CUresult cuLaunchCooperativeKernel(CUfunction f,
                                   unsigned int gridDimX,
                                   unsigned int gridDimY,
                                   unsigned int gridDimZ,
                                   unsigned int blockDimX,
                                   unsigned int blockDimY,
                                   unsigned int blockDimZ,
                                   unsigned int sharedMemBytes,
                                   CUstream hStream,
                                   void** kernelParams) {
    typedef CUresult (*fn_t)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int,
                             unsigned int, CUstream, void**);
    typedef CUresult (*sync_t)(CUstream);
    static fn_t real_fn = NULL;
    static sync_t real_sync = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cuLaunchCooperativeKernel");
    if (!real_sync) real_sync = (sync_t)resolve_next("cuStreamSynchronize");
    if (!real_fn) return -1;

    if (ENABLE_COOP_YIELD_HOOK && !t_in_side_hook && side_scheduler_yield_and_drain) {
        t_in_side_hook = 1;
        side_scheduler_yield_and_drain();
        CUresult err = real_fn(f, gridDimX, gridDimY, gridDimZ,
                               blockDimX, blockDimY, blockDimZ,
                               sharedMemBytes, hStream, kernelParams);
        if (err == 0 && real_sync) real_sync(hStream);
        if (side_scheduler_rearm_if_needed) side_scheduler_rearm_if_needed();
        t_in_side_hook = 0;
        return err;
    }
    return real_fn(f, gridDimX, gridDimY, gridDimZ,
                   blockDimX, blockDimY, blockDimZ,
                   sharedMemBytes, hStream, kernelParams);
}

// -------------------- 3. SM-Count Virtualization Hook (Green Context Safety) --------------------
cudaError_t cudaDeviceGetAttribute(int* value, int attr, int device) {
    typedef cudaError_t (*fn_t)(int*, int, int);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cudaDeviceGetAttribute");
    if (!real_fn) return -1;

    cudaError_t err = real_fn(value, attr, device);
    if (err == 0 && ENABLE_SM_COUNT_HOOK && !t_in_side_hook &&
        attr == CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT && value && side_scheduler_main_sm_count) {
        int v_sms = side_scheduler_main_sm_count();
        if (v_sms > 0) *value = v_sms;
    }
    return err;
}

CUresult cuDeviceGetAttribute(int* pi, int attrib, CUdevice dev) {
    typedef CUresult (*fn_t)(int*, int, CUdevice);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cuDeviceGetAttribute");
    if (!real_fn) return -1;

    CUresult err = real_fn(pi, attrib, dev);
    if (err == 0 && ENABLE_SM_COUNT_HOOK && !t_in_side_hook &&
        attrib == CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT && pi && side_scheduler_main_sm_count) {
        int v_sms = side_scheduler_main_sm_count();
        if (v_sms > 0) *pi = v_sms;
    }
    return err;
}

#ifdef HAVE_CUDA_RUNTIME_H
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* prop, int device) {
    typedef cudaError_t (*fn_t)(struct cudaDeviceProp*, int);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cudaGetDeviceProperties");
    if (!real_fn) return -1;

    cudaError_t err = real_fn(prop, device);
    if (err == 0 && ENABLE_SM_COUNT_HOOK && !t_in_side_hook && prop && side_scheduler_main_sm_count) {
        int v_sms = side_scheduler_main_sm_count();
        if (v_sms > 0) prop->multiProcessorCount = v_sms;
    }
    return err;
}
#endif

// -------------------- 4. Legacy Stream 0 Transparent Redirection --------------------
cudaError_t cudaLaunchKernel(const void* func,
                             dim3 gridDim,
                             dim3 blockDim,
                             void** args,
                             size_t sharedMem,
                             cudaStream_t stream) {
    typedef cudaError_t (*fn_t)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static fn_t real_fn = NULL;
    if (!real_fn) real_fn = (fn_t)resolve_next("cudaLaunchKernel");
    if (!real_fn) return -1;

    if (ENABLE_STREAM0_REDIRECT && !t_in_side_hook && stream == NULL && side_scheduler_redirect_stream0) {
        void* redir = side_scheduler_redirect_stream0();
        if (redir != NULL) {
            stream = (cudaStream_t)redir;
        }
    }
    return real_fn(func, gridDim, blockDim, args, sharedMem, stream);
}
