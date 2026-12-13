# VLD Genomic-Algebra — Portable POSIX Makefile (Linux / macOS / MinGW)
CC ?= gcc
CFLAGS_COMMON = -std=c11 -O3 -Wall -Wextra -Werror -fwrapv
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_M),x86_64)
  CFLAGS_SCALAR = $(CFLAGS_COMMON) -mgeneral-regs-only
  CFLAGS_AVX2   = $(CFLAGS_COMMON) -mavx2 -mno-80387
else
  CFLAGS_SCALAR = $(CFLAGS_COMMON)
  CFLAGS_AVX2   = $(CFLAGS_COMMON)
endif

SRCS = gtn_runtime.c
HDRS = gtn_platform.h gtn_crypto.h gtn_codecs.h gtn_eg2_infer.h

.PHONY: all clean audit

all: gtn_runtime gtn_runtime_scalar

gtn_runtime: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS_AVX2) -o $@ $(SRCS)

gtn_runtime_scalar: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS_SCALAR) -o $@ $(SRCS)

audit: $(SRCS) $(HDRS)
	$(CC) $(CFLAGS_AVX2) -c -o gtn_runtime_avx2.o $(SRCS)
	objdump -d gtn_runtime_avx2.o > gtn_runtime_avx2.disasm.txt
	python3 audit_disasm.py gtn_runtime_avx2.disasm.txt --json-out disasm_audit_receipt.json
	$(CC) $(CFLAGS_SCALAR) -c -o gtn_runtime_scalar.o $(SRCS)
	objdump -d gtn_runtime_scalar.o > gtn_runtime_scalar.disasm.txt
	python3 audit_disasm.py gtn_runtime_scalar.disasm.txt
	rm -f gtn_runtime_avx2.o gtn_runtime_scalar.o gtn_runtime_avx2.disasm.txt gtn_runtime_scalar.disasm.txt

clean:
	rm -f gtn_runtime gtn_runtime_scalar gtn_runtime.exe gtn_runtime_scalar.exe *.o *.obj *.disasm.txt
