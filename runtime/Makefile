CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -pedantic
LDFLAGS ?= -lm

# On ARM64, -O3 enables NEON auto-vectorization. You can also add:
#   CFLAGS += -march=armv8-a+simd
# Native/tuned build:
#   make NATIVE=1
ifdef NATIVE
CFLAGS += -march=native -mtune=native
endif

all: tdr_infer

tdr_infer: tdr_infer.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f tdr_infer

.PHONY: all clean
