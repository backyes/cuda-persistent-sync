# One-command build & verification Makefile for NVIDIA GPU hosts
CUDA_ARCH ?= sm_90
GPU_PROFILE ?= hopper_h20
NVCC ?= nvcc
GCC ?= gcc
PYTHON ?= python3

.PHONY: help build-torture calibrate run-rsi-cuda test-cpu

help:
	@echo "Targets:"
	@echo "  make build-torture   - Build libtorture_kernels.so with nvcc (CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  make calibrate       - Run Sim-to-Real silicon calibration on GPU 0 (GPU_PROFILE=$(GPU_PROFILE))"
	@echo "  make run-rsi-cuda    - Run v2 RSI loop directly on real GPU silicon"
	@echo "  make test-cpu        - Run full CPU unit + gcc hook-shim verification suite"

build-torture:
	$(NVCC) -shared -Xcompiler -fPIC -O3 -arch=$(CUDA_ARCH) -rdc=true \
		torture_kernels.cu -o libtorture_kernels.so -lcuda -lcudadevrt

calibrate:
	cd ../.. && $(PYTHON) -m rsi.run_rsi --backend cuda --gpu $(GPU_PROFILE) --calibrate

run-rsi-cuda:
	cd ../.. && $(PYTHON) -m rsi.run_rsi --backend cuda --gpu $(GPU_PROFILE) --generations 20 --meta-interval 5 --output-dir outputs/cuda_silicon_run

test-cpu:
	cd ../.. && $(PYTHON) -m unittest discover -s tests -v
