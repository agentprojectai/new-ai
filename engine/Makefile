CXX ?= g++
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),arm64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -march=native
endif

CXXFLAGS := -O3 -std=c++17 -fopenmp -pthread $(ARCH_FLAGS) -Wall -Wextra

all: bench_kernels

bench_kernels: bench_kernels.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

ternawave_infer: ternawave_infer.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f bench_kernels ternawave_infer
