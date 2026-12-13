/*
 * VLD Genomic-Algebra — Zero-Float Cross-Platform OS & SIMD Layer
 * Supports Windows (MSVC cl.exe /O2 /arch:AVX2) and POSIX (gcc/clang).
 * Strictly ZERO floating-point types or instructions.
 */
#ifndef GTN_PLATFORM_H
#define GTN_PLATFORM_H

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define GTN_INLINE static __forceinline
#define GTN_NOINLINE __declspec(noinline)
#else
#define GTN_INLINE static inline
#define GTN_NOINLINE __attribute__((noinline))
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define GTN_HAS_AVX2 1
#define GTN_BACKEND_NAME "AVX2_INT_ONLY"
#else
#define GTN_HAS_AVX2 0
#define GTN_BACKEND_NAME "SCALAR_INT_ONLY"
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef struct {
    uint8_t *data;
    size_t size;
    HANDLE h_file;
    HANDLE h_map;
} GtnMappedFile;

static int gtn_mmap_open(const char *path, int writable_cow, GtnMappedFile *out) {
    memset(out, 0, sizeof(*out));
    out->h_file = CreateFileA(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (out->h_file == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "CreateFileA(%s) failed: err=%lu\n", path, (unsigned long)GetLastError());
        return 0;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(out->h_file, &fsz) || fsz.QuadPart <= 0) {
        fprintf(stderr, "GetFileSizeEx(%s) failed or empty file.\n", path);
        CloseHandle(out->h_file);
        out->h_file = INVALID_HANDLE_VALUE;
        return 0;
    }
    out->size = (size_t)fsz.QuadPart;
    DWORD prot = writable_cow ? PAGE_WRITECOPY : PAGE_READONLY;
    out->h_map = CreateFileMappingA(out->h_file, NULL, prot, 0, 0, NULL);
    if (out->h_map == NULL) {
        fprintf(stderr, "CreateFileMappingA(%s) failed: err=%lu\n", path, (unsigned long)GetLastError());
        CloseHandle(out->h_file);
        out->h_file = INVALID_HANDLE_VALUE;
        return 0;
    }
    DWORD access = writable_cow ? FILE_MAP_COPY : FILE_MAP_READ;
    void *view = MapViewOfFile(out->h_map, access, 0, 0, 0);
    if (view == NULL) {
        fprintf(stderr, "MapViewOfFile(%s) failed: err=%lu\n", path, (unsigned long)GetLastError());
        CloseHandle(out->h_map);
        CloseHandle(out->h_file);
        out->h_map = NULL;
        out->h_file = INVALID_HANDLE_VALUE;
        return 0;
    }
    out->data = (uint8_t *)view;
    return 1;
}

static void gtn_mmap_close(GtnMappedFile *mf) {
    if (mf->data != NULL) {
        UnmapViewOfFile(mf->data);
        mf->data = NULL;
    }
    if (mf->h_map != NULL) {
        CloseHandle(mf->h_map);
        mf->h_map = NULL;
    }
    if (mf->h_file != NULL && mf->h_file != INVALID_HANDLE_VALUE) {
        CloseHandle(mf->h_file);
        mf->h_file = INVALID_HANDLE_VALUE;
    }
    mf->size = 0;
}

static uint64_t gtn_monotonic_us(void) {
    static uint64_t freq = 0ULL;
    if (freq == 0ULL) {
        LARGE_INTEGER lf;
        QueryPerformanceFrequency(&lf);
        freq = (lf.QuadPart > 0) ? (uint64_t)lf.QuadPart : 1000000ULL;
    }
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    uint64_t t = (uint64_t)cnt.QuadPart;
    return (t / freq) * 1000000ULL + ((t % freq) * 1000000ULL) / freq;
}

#else /* POSIX */

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint8_t *data;
    size_t size;
} GtnMappedFile;

static int gtn_mmap_open(const char *path, int writable_cow, GtnMappedFile *out) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", path, strerror(errno));
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        fprintf(stderr, "fstat(%s) failed or empty file.\n", path);
        close(fd);
        return 0;
    }
    size_t fsize = (size_t)st.st_size;
    int prot = writable_cow ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void *mapped = mmap(NULL, fsize, prot, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "mmap(%s) failed: %s\n", path, strerror(errno));
        return 0;
    }
    out->data = (uint8_t *)mapped;
    out->size = fsize;
    return 1;
}

static void gtn_mmap_close(GtnMappedFile *mf) {
    if (mf->data != NULL && mf->size > 0) {
        munmap(mf->data, mf->size);
    }
    mf->data = NULL;
    mf->size = 0;
}

static uint64_t gtn_monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

#endif /* _WIN32 */

/* Portable Little-Endian Unaligned Load/Store Helpers */
GTN_INLINE uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

GTN_INLINE uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

GTN_INLINE int32_t rd_i32(const uint8_t *p) {
    return (int32_t)rd_u32(p);
}

GTN_INLINE uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}

GTN_INLINE void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

GTN_INLINE void wr_i32(uint8_t *p, int32_t v) {
    wr_u32(p, (uint32_t)v);
}

#endif /* GTN_PLATFORM_H */
