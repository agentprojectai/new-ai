CXX ?= g++
CXXFLAGS = -O3 -std=c++17 -DNDEBUG
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),aarch64)
  CXXFLAGS += -march=armv8.2-a+dotprod+i8mm
else
  CXXFLAGS += -march=native
endif

slm_bench: main.cpp
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

clean:
	rm -f slm_bench

.PHONY: clean
