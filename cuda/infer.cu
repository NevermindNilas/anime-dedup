// DedupNet v3 inference: one frame in, one decision out, one kernel launch.
//
// The whole call (area downscale to working resolution, the network, the decision, the update of the reference frame) is
// a single persistent kernel with one block per SM. Layers are separated by a grid barrier (an atomic counter in global
// memory) instead of kernel launches; the launch is cooperative, so all blocks are guaranteed to be resident.
//   - convolutions: implicit GEMM, pixels x (9 Cin) times weights, m16n8k16 fp16 tensor-core products accumulated in fp32.
//     Activations go through a shared-memory tile with ldmatrix; weights are stored in the register-fragment order of the
//     product and are read straight from global memory (all warps of an SM read the same lines, so they hit in L1).
//   - the first convolution forms its nine channels from two 8-bit frames on the fly.
//   - the reference (last kept frame) lives in one of two device slots and is switched by the kernel itself, so frames can be
//     queued without waiting for the decision of the previous one.
//   - the last block writes {logit, sequence number} as one 8-byte store to mapped host memory; the host spins on it.
#include "common.cuh"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>
#include <immintrin.h>

namespace {

constexpr int MAX_LAYERS = 36;
constexpr int WARPS = 8, THREADS = WARPS * 32;
constexpr int RESULTS = 256;                      // ring of host results
constexpr int MAX_C = 128;

struct Layer {
    const half* in;                               // [Hi, Wi, Cin]; null: the two 8-bit frames
    half* out;                                    // [Ho, Wo, Cout]
    const uint4* w;                               // packed weights
    const float* bias;
    const half* add;                              // residual, shape of out
    float* psum;                                  // partial channel sums per task (last layer only)
    short Hi, Wi, Ho, Wo;
    short Cin, Cout;
    short nty, ntx;                               // tiles per column / row
    short stride, slices;                         // slices of 32 output channels (the last one may have 16)
    int tasks;
};

struct Head {
    const half* f;                                // features [H, W, C]
    const float *psum, *ctx_b, *cell_w, *fc1_b, *fc2_w;
    const half *ctx_w, *fc1_w;
    float *pmax, *pcell, *cellmap;                // partial results per block
    float cell_b, fc2_b;
    int H, W, C, tiles, hidden, has_ctx;
};

struct State { int ref; int pad[3]; };

struct Source {                                   // the input frame; strides in elements
    const void* p;
    long long sc, sy;
    int sx, H, W, dtype;                          // dtype 0: u8, 1: fp16, 2: fp32 (floats are 0..1)
    int mode;                                     // 0: general, else integer factor with the planar fast path
};

struct Args {
    Layer layer[MAX_LAYERS];
    Head head;
    Source src;
    uchar4* slot[4];
    State* state;
    unsigned* counter;
    volatile unsigned long long* result;
    int n_layers, H, W;
    int dst, ref;                                 // -1: taken from the state
    int net;                                      // 0: only prepare the frame
    unsigned seq;
};
static_assert(sizeof(Args) <= 4096, "kernel parameters");

// ---- device helpers -------------------------------------------------------------------------------------------------

struct Frag4 { unsigned a, b, c, d; };

__device__ __forceinline__ Frag4 ldm4(const void* s) {
    Frag4 r;
    unsigned addr = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r.a), "=r"(r.b), "=r"(r.c), "=r"(r.d) : "r"(addr));
    return r;
}

__device__ __forceinline__ void mma(float* c, const Frag4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.a), "r"(a.b), "r"(a.c), "r"(a.d), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds(const void* p) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((unsigned)__cvta_generic_to_shared(p)));
    return r;
}

// 16 bytes global -> shared without waiting; from L2 (never a stale L1 line). bytes 0: zero fill
__device__ __forceinline__ void cp16(void* d, const void* s, unsigned bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::); }
__device__ __forceinline__ void cp_wait(int newer) {        // everything but the `newer` most recent groups has arrived
    if (newer <= 0) asm volatile("cp.async.wait_group 0;" ::);
    else if (newer == 1) asm volatile("cp.async.wait_group 1;" ::);
    else if (newer == 2) asm volatile("cp.async.wait_group 2;" ::);
    else asm volatile("cp.async.wait_group 3;" ::);

}


__device__ __forceinline__ half2 u2h2(unsigned v) { half2 h; memcpy(&h, &v, 4); return h; }
__device__ __forceinline__ unsigned h22u(half2 v) { unsigned u; memcpy(&u, &v, 4); return u; }

#ifdef DD_PROF                                    // SM clock of every block at each arrival (even) and release (odd)
__device__ long long prof_buf[128 * 128];
#define PROF(i) do { if ((threadIdx.x) == 0) prof_buf[blockIdx.x * 128 + (i)] = clock64(); } while (0)
#else
#define PROF(i) do {} while (0)
#endif

struct Barrier {
    unsigned* counter;
    unsigned target;
    unsigned n;
    __device__ __forceinline__ void arrive() {
        __syncthreads();
        target += n;
        if (threadIdx.x == 0) { __threadfence(); atomicAdd(counter, 1u); }
    }
    __device__ __forceinline__ void wait() {
        if (threadIdx.x == 0) while ((int)(*(volatile unsigned*)counter - target) < 0) {}
        __syncthreads();
    }
    __device__ __forceinline__ void sync() { arrive(); wait(); }
};

// ---- frame preparation ----------------------------------------------------------------------------------------------

__device__ __forceinline__ unsigned level(float v, bool unit) {
    if (unit) v *= 255.0f;
    return (unsigned)(int)fminf(fmaxf(rintf(v), 0.0f), 255.0f);
}

// any size and layout: windows of an adaptive average pool, [floor(i n / m), ceil((i + 1) n / m)); WY x WX pixels if > 0
template <typename T, int WY, int WX>
__device__ __forceinline__ void prep_window(const Args& a, uchar4* dst) {
    const Source& s = a.src;
    long long total = (long long)a.H * a.W;
    int i0 = (int)(total * blockIdx.x / gridDim.x), i1 = (int)(total * (blockIdx.x + 1) / gridDim.x);
    for (int i = i0 + threadIdx.x; i < i1; i += THREADS) {
        int y = i / a.W, x = i - y * a.W;
        int y0 = (int)((unsigned)(y * s.H) / (unsigned)a.H), x0 = (int)((unsigned)(x * s.W) / (unsigned)a.W);
        const T* p = (const T*)s.p + y0 * s.sy + (long long)x0 * s.sx;
        unsigned px = 0;
        if constexpr (WY > 0) {
            T v[3][WY][WX];                       // all loads first: they overlap
            for (int c = 0; c < 3; c++)
                for (int j = 0; j < WY; j++)
                    for (int k = 0; k < WX; k++) v[c][j][k] = p[c * s.sc + j * s.sy + k * s.sx];
            for (int c = 0; c < 3; c++) {
                float t = 0;
                for (int j = 0; j < WY; j++)
                    for (int k = 0; k < WX; k++) t += (float)v[c][j][k];
                px |= level(t * (1.0f / (WY * WX)), sizeof(T) != 1) << (8 * c);
            }
        } else {
            int y1 = (int)(((unsigned)((y + 1) * s.H) + a.H - 1) / (unsigned)a.H), x1 = (int)(((unsigned)((x + 1) * s.W) + a.W - 1) / (unsigned)a.W);
            for (int c = 0; c < 3; c++) {
                float t = 0;
                for (int j = 0; j < y1 - y0; j++)
                    for (int k = 0; k < x1 - x0; k++) t += (float)p[c * s.sc + j * s.sy + (long long)k * s.sx];
                t = t / (float)(y1 - y0) / (float)(x1 - x0);
                px |= level(t, sizeof(T) != 1) << (8 * c);
            }
        }
        ((unsigned*)dst)[i] = px;
    }
}

template <typename T>
__device__ __forceinline__ void prep_any(const Args& a, uchar4* dst) {
    switch (a.src.mode) {
        case 11: prep_window<T, 1, 1>(a, dst); break;
        case 12: prep_window<T, 2, 2>(a, dst); break;
        default: prep_window<T, 0, 0>(a, dst);
    }
}

// planar frames with an integer factor F: 16-byte loads
template <typename T, int F>
__device__ __forceinline__ void prep_box(const Args& a, uchar4* dst) {
    const Source& s = a.src;
    constexpr int NS = 16 / sizeof(T), NO = NS / F;       // source and output pixels per load
    int rl = a.W / NO;
    long long total = (long long)a.H * rl;
    int i0 = (int)(total * blockIdx.x / gridDim.x), i1 = (int)(total * (blockIdx.x + 1) / gridDim.x);
    for (int i = i0 + threadIdx.x; i < i1; i += THREADS) {
        int y = i / rl, r = i - y * rl;
        const T* p = (const T*)s.p + (long long)y * F * s.sy + (long long)r * NS;
        unsigned px[NO];
        for (int k = 0; k < NO; k++) px[k] = 0;
        uint4 all[3][F];
        for (int c = 0; c < 3; c++)
            for (int j = 0; j < F; j++) all[c][j] = *(const uint4*)(p + c * s.sc + j * s.sy);
        for (int c = 0; c < 3; c++) {
            const uint4* v = all[c];
            for (int k = 0; k < NO; k++) {
                float t = 0;
                int ti = 0;
                for (int j = 0; j < F; j++)
                    for (int q = 0; q < F; q++) {
                        int e = k * F + q;
                        if constexpr (sizeof(T) == 1) {
                            unsigned wd = e / 4 == 0 ? v[j].x : e / 4 == 1 ? v[j].y : e / 4 == 2 ? v[j].z : v[j].w;
                            ti += (wd >> (8 * (e & 3))) & 255;
                        } else {
                            unsigned wd = e / 2 == 0 ? v[j].x : e / 2 == 1 ? v[j].y : e / 2 == 2 ? v[j].z : v[j].w;
                            half2 h = u2h2(wd);
                            t += __half2float(e & 1 ? h.y : h.x);
                        }
                    }
                if constexpr (sizeof(T) == 1) t = (float)ti;
                px[k] |= level(t * (1.0f / (F * F)), sizeof(T) != 1) << (8 * c);
            }
        }
        unsigned* o = (unsigned*)dst + (long long)y * a.W + r * NO;
        if constexpr (NO == 8) { *(uint4*)o = make_uint4(px[0], px[1], px[2], px[3]); *(uint4*)(o + 4) = make_uint4(px[4], px[5], px[6], px[7]); }
        else if constexpr (NO == 4) *(uint4*)o = make_uint4(px[0], px[1], px[2], px[3]);
        else *(uint2*)o = make_uint2(px[0], px[1]);
    }
}

// ---- convolutions ---------------------------------------------------------------------------------------------------

struct Tile { int M, ww, oy0, ox0, ch0, rowbytes, pxbytes, stepx, nkx, nc, gap1, gap2; };

// Layout of an activation tile in shared memory. The rows of one ldmatrix come from consecutive output pixels; if those were a
// multiple of 128 bytes apart (Cin = 64, 128) all of them would sit in the same banks and every load would take 8 times as
// long. So consecutive output pixels are an odd number of 16-byte slots apart, also across tile rows where that is possible.
__host__ __device__ __forceinline__ void layout(Tile& T, bool stem, int Cin, int stride, int cols) {
    int row;
    T.gap1 = T.gap2 = 0;                          // extra bytes before the 2nd and 3rd kernel column
    if (stem) { T.pxbytes = 64; T.stepx = 80; T.nkx = 1; T.nc = 2; row = T.ww * 80; }
    else {
        T.pxbytes = Cin * 2; T.nkx = 3; T.nc = Cin / 16; T.gap2 = 16;
        if (stride == 1) { T.gap1 = 16; T.stepx = T.pxbytes + 16; row = cols * T.stepx; }
        else { T.stepx = 2 * T.pxbytes + 16; row = cols * T.pxbytes + (cols >> 1) * 16; }
    }
    int want = T.ww * (T.stepx / 16);
    int pad = stride == 1 ? (want - row / 16) & 7 : (want / 2 - row / 16) & 3;
    T.rowbytes = row + pad * 16;
}

// Weights stream through a ring of RING chunks of STEPS steps (one step: 16 input channels at one kernel position). The stream
// runs across tasks and layers: when the last chunks of a task are in, the ring goes on with the task this block does next, so
// that the L2 is busy while the tensor cores are and a layer only starts with its activations missing.
constexpr int STEPS = 12, RING = 3, WORDS = STEPS * 64, PARTS = WORDS / THREADS;      // 16-byte words per chunk, PARTS per thread; slices of 16 channels take twice the steps

struct Weights { const uint4* w; int total, chunks; };      // of one task

struct Stream {
    uint4* ring;
    Weights cur, next;
    bool same;                                    // the next task uses the same weights and the ring holds them all
    int base, issued;                             // ring slot of chunk 0; chunks requested so far, counted from chunk 0 of cur

    __device__ __forceinline__ const uint4* slot(int c) const { return ring + ((base + c) % RING) * WORDS; }
    // this thread's part k (of PARTS) of chunk c of the stream (c >= cur.chunks: of the next task)
    __device__ __forceinline__ void copy(int c, int k) {
        const uint4* w = cur.w;
        int total = cur.total, i = threadIdx.x + k * THREADS;
        uint4* d = ring + ((base + c) % RING) * WORDS;
        if (c >= cur.chunks) { c -= cur.chunks; w = next.w; total = next.total; }
        if (c * WORDS + i < total) cp16(d + i, w + c * WORDS + i);
    }
    __device__ __forceinline__ int limit(int upto) const { return same ? min(upto, cur.chunks) : upto; }
    __device__ __forceinline__ void fill(int upto) {              // every chunk is one copy group
        upto = limit(upto);
        for (; issued < upto; issued++) { for (int k = 0; k < PARTS; k++) copy(issued, k); cp_commit(); }
    }
    // the last barrier of the current task has passed: all its slots are free
    __device__ __forceinline__ void advance() {
        if (same) return;
        fill(cur.chunks + RING);
        base += cur.chunks; issued = min(RING, next.chunks);
        cur = next;
    }
};

// U units of 16 pixels (0: only takes part in the streaming), NB blocks of 8 output channels
template <int U, int NB>
__device__ __forceinline__ void conv_loop(float (&acc)[U ? U : 1][NB][4], const char* const (&base)[U ? U : 1], Stream& S, const Tile& T, int newer) {
    const int nc = T.nc, nkx = T.nkx;
    constexpr int NW = NB / 2, CS = STEPS * 2 / NW;
    const int steps = 3 * nkx * nc, chunks = S.cur.chunks;
    const int lane = threadIdx.x & 31;
    int c = 0, x = 0, off = 0, row = 0;
    const int gap1 = T.gap1, gap2 = T.gap2, rowbytes = T.rowbytes;
    for (int ch = 0; ch < chunks; ch++) {
        cp_wait(ch ? S.issued - ch - 1 : newer);
        __syncthreads();
        PROF(40 + min(ch, 20));
        // chunk ch - 1 was last read before this barrier: its slot is refilled while the products of chunk ch are under way
        const bool refill = ch >= 1 && S.issued < S.limit(ch + RING);
        int part = 0;
        if constexpr (U > 0) {
            // Two register sets for activations and weights. Everything that is not a product (loads of the next step, addresses,
            // the refill of the ring) sits between products: the tensor core takes 16 cycles per product and sub-core, and two warps
            // that do their bookkeeping after the last product of a step fall into lockstep and leave it idle meanwhile.
            const uint4* q = S.slot(ch) + lane;
            const int n = min(CS, steps - ch * CS);
            Frag4 a[2][U];
            uint4 b[2][NW];
            for (int u = 0; u < U; u++) a[0][u] = ldm4(base[u] + off);
            for (int j = 0; j < NW; j++) b[0][j] = lds(q + 32 * j);
            q += 32 * NW;
            auto advance = [&]() {
                const bool cn = ++c == nc, xn = cn && x + 1 == nkx;
                row += xn ? rowbytes : 0;
                off = xn ? row : off + 32 + (cn ? (x ? gap2 : gap1) : 0);
                x = xn ? 0 : x + (cn ? 1 : 0);
                c = cn ? 0 : c;
            };
            auto step = [&](int k, bool more) {   // products of set k, the next step goes into the other set
                for (int j = 0; j < NW; j++)
                    for (int u = 0; u < U; u++) {
                        mma(acc[u][2 * j], a[k][u], b[k][j].x, b[k][j].y);
                        if (j == 0 && u == 0) advance();
                        if (more && j == NW - 1 && u == U - 1) for (int i = 0; i < NW; i++) b[k ^ 1][i] = lds(q + 32 * i);
                        if (more && j == 0) a[k ^ 1][u] = ldm4(base[u] + off);
                        mma(acc[u][2 * j + 1], a[k][u], b[k][j].z, b[k][j].w);
                    }
                q += 32 * NW;
            };
            int s = 0;
#pragma unroll 1                                  // unrolled, the compiler would hoist all weight loads of the chunk to its start
            for (; s + 2 < n; s += 2) {
                step(0, true);
                if (refill && part < PARTS) S.copy(S.issued, part++);
                step(1, true);
            }
            step(0, s + 1 < n);
            if (s + 1 < n) step(1, false);
        }
        if (refill) {
            for (; part < PARTS; part++) S.copy(S.issued, part);
            cp_commit();
            S.issued++;
        }
    }
}

template <int U, int NB>
__device__ __forceinline__ void conv_warp(const Layer& L, const Tile& T, char* sm, const half* res, Stream& S, int newer) {
    const int lane = threadIdx.x & 31, g = lane >> 2, r = lane & 3, warp = threadIdx.x >> 5;
    const char* base[U ? U : 1];
    for (int u = 0; u < U; u++) {
        int i = (warp + u * WARPS) * 16 + (lane & 15);
        if (i >= T.M) i = max(i - 16, 0) < T.M ? max(i - 16, 0) : T.M - 1;      // unused rows of the last unit: any valid address, but in other banks
        int y = i / T.ww, x = i - y * T.ww;
        base[u] = sm + y * L.stride * T.rowbytes + x * T.stepx + (lane >> 4) * 16;
    }
    float acc[U ? U : 1][NB][4];
    for (int u = 0; u < U; u++)
        for (int j = 0; j < NB; j++)
            for (int k = 0; k < 4; k++) acc[u][j][k] = 0.0f;
    float2 bias[NB];
    for (int j = 0; j < NB; j++) bias[j] = *(const float2*)(L.bias + T.ch0 + 8 * j + 2 * r);
    conv_loop<U, NB>(acc, base, S, T, newer);
    __syncthreads(); PROF(61);
    float part[NB][2];
    for (int j = 0; j < NB; j++) part[j][0] = part[j][1] = 0.0f;
    for (int u = 0; u < U; u++)
        for (int h = 0; h < 2; h++) {
            int i = (warp + u * WARPS) * 16 + g + 8 * h;
            if (i >= T.M) continue;
            int y = i / T.ww, x = i - y * T.ww;
            half* o = L.out + ((size_t)(T.oy0 + y) * L.Wo + T.ox0 + x) * L.Cout + T.ch0 + 2 * r;
            for (int j = 0; j < NB; j++) {
                float v0 = acc[u][j][2 * h] + bias[j].x, v1 = acc[u][j][2 * h + 1] + bias[j].y;
                if (L.add) { half2 q = *(const half2*)(res + i * 8 * NB + 8 * j + 2 * r); v0 += __half2float(q.x); v1 += __half2float(q.y); }
                half2 q = __floats2half2_rn(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
                *(half2*)(o + 8 * j) = q;
                part[j][0] += __half2float(q.x); part[j][1] += __half2float(q.y);
            }
        }
    if (L.psum) {                                 // channel sums over the tile, in a fixed order
        __syncthreads();
        float* sums = (float*)sm;
        for (int j = 0; j < NB; j++) { sums[threadIdx.x * 2 * NB + 2 * j] = part[j][0]; sums[threadIdx.x * 2 * NB + 2 * j + 1] = part[j][1]; }
    }
}

// activations of the tile (one pixel of halo, zeros outside the image) into shared memory
__device__ __forceinline__ void load_tile(const Layer& L, const Tile& T, char* sm, int iy0, int ix0, int rows, int cols) {
    int per = L.Cin / 8, rl = cols * per, total = rows * rl;
    for (int i = threadIdx.x; i < total; i += THREADS) {
        int r = i / rl, u = i - r * rl, q = u / per;
        int y = iy0 + r, x = ix0 + q;
        bool in = (unsigned)y < (unsigned)L.Hi && (unsigned)x < (unsigned)L.Wi;
        int at = r * T.rowbytes + u * 16 + (L.stride == 1 ? q : q >> 1) * 16;
        cp16(sm + at, in ? L.in + ((size_t)y * L.Wi + x) * L.Cin + (u - q * per) * 8 : L.in, in ? 16 : 0);
    }
}

// residual of the tile's output pixels and channels: [M][channels of the slice]
__device__ __forceinline__ void load_residual(const Layer& L, const Tile& T, half* res, int channels) {
    int per = channels / 8;
    for (int i = threadIdx.x; i < T.M * per; i += THREADS) {
        int k = i / per, y = k / T.ww, x = k - y * T.ww;
        cp16(res + i * 8, L.add + ((size_t)(T.oy0 + y) * L.Wo + T.ox0 + x) * L.Cout + T.ch0 + (i - k * per) * 8);
    }
}

// First convolution: the frames' pixels around the tile, then per input row and OUTPUT column the 27 inputs of one kernel
// row, padded to 32: [rows][ww][32]. Rows of a frame are copied in aligned groups of four pixels.
struct Raw { int rows, groups, y0, x0; };

__device__ __forceinline__ int raw_group(const Args& a, const Raw& R, int r) { return ((R.y0 + r) * a.W + R.x0) >> 2; }      // may be negative

__device__ __forceinline__ void load_raw(const Args& a, const Raw& R, const uchar4* A, const uchar4* B, uint4* raw) {
    int n = R.rows * R.groups, last = (a.H * a.W + 3) >> 2;
    for (int i = threadIdx.x; i < 2 * n; i += THREADS) {
        int k = i % n, r = k / R.groups, q = raw_group(a, R, r) + k - r * R.groups;
        bool in = q >= 0 && q < last;
        const uint4* f = (const uint4*)(i < n ? A : B);
        cp16(raw + i, f + (in ? q : 0), in ? 16 : 0);
    }
}

__device__ __forceinline__ void form_stem(const Args& a, const Raw& R, const uint4* raw, char* sm, const Tile& T) {
    const int ww = T.ww;
    int total = R.rows * ww, n = R.rows * R.groups;
    for (int i = threadIdx.x; i < total; i += THREADS) {
        int r = i / ww, q = i - r * ww, y = R.y0 + r;
        int at = r * R.groups * 4 + (((y * a.W + R.x0) & 3) + 2 * q);
        const uchar4 *pa = (const uchar4*)raw + at, *pb = (const uchar4*)(raw + n) + at;
        half v[32];
        for (int k = 27; k < 32; k++) v[k] = __float2half(0.0f);
        for (int k = 0; k < 3; k++) {
            int x = R.x0 + 2 * q + k;
            bool in = (unsigned)y < (unsigned)a.H && (unsigned)x < (unsigned)a.W;
            uchar4 ca = pa[k], cb = pb[k];
            int va[3] = {ca.x, ca.y, ca.z}, vb[3] = {cb.x, cb.y, cb.z};
            for (int c = 0; c < 3; c++) {
                float e = in ? (float)va[c] * (1.0f / 256) : 0.0f, d = in ? (float)(vb[c] - va[c]) * (1.0f / 256) : 0.0f;
                v[9 * k + c] = __float2half(e);
                v[9 * k + 3 + c] = __float2half(d);
                v[9 * k + 6 + c] = __float2half(fabsf(d));
            }
        }
        uint4* o = (uint4*)(sm + r * T.rowbytes + q * T.stepx);
        for (int k = 0; k < 4; k++) {
            unsigned z[4];
            for (int j = 0; j < 4; j++) z[j] = h22u(__halves2half2(v[8 * k + 2 * j], v[8 * k + 2 * j + 1]));
            o[k] = make_uint4(z[0], z[1], z[2], z[3]);
        }
    }
}

__device__ __forceinline__ Weights task_weights(const Layer& L, int task) {
    int sl = task / (L.nty * L.ntx), nc = L.in ? 3 * (L.Cin / 16) : 2;
    int words = 3 * nc * (L.Cout - sl * 32 < 32 ? 32 : 64);
    return {L.w + (size_t)sl * 3 * nc * 64, words, (words + WORDS - 1) / WORDS};
}

__device__ __forceinline__ void conv_task(const Args& a, const Layer& L, int task, char* sm, const uchar4* A, const uchar4* B, Stream& S) {
    int tiles = L.nty * L.ntx;
    int sl = task / tiles, t = task - sl * tiles;
    int ty = t / L.ntx, tx = t - ty * L.ntx;
    PROF(39);
    Tile T;
    T.oy0 = ty * L.Ho / L.nty; T.ox0 = tx * L.Wo / L.ntx;
    int hh = (ty + 1) * L.Ho / L.nty - T.oy0;
    T.ww = (tx + 1) * L.Wo / L.ntx - T.ox0;
    T.M = hh * T.ww;
    T.ch0 = sl * 32;
    const bool narrow = L.Cout - T.ch0 < 32;
    const int rows = (hh - 1) * L.stride + 3, cols = (T.ww - 1) * L.stride + 3;
    layout(T, !L.in, L.Cin, L.stride, cols);
    // shared memory: weight ring, tile, then residual or raw pixels
    char* tile = sm + RING * WORDS * 16;
    char* extra = tile + rows * T.rowbytes;
    if (L.in) {
        load_tile(L, T, tile, T.oy0 * L.stride - 1, T.ox0 * L.stride - 1, rows, cols);
        if (L.add) load_residual(L, T, (half*)extra, narrow ? 16 : 32);
        cp_commit();
    } else {
        Raw R = {rows, (cols + 6) >> 2, 2 * T.oy0 - 1, 2 * T.ox0 - 1};
        load_raw(a, R, A, B, (uint4*)extra);
        cp_commit();
        cp_wait(0);
        __syncthreads();
        form_stem(a, R, (const uint4*)extra, tile, T);
    }
    int had = S.issued;
    S.fill(RING);
    const int newer = had ? S.issued - had : S.issued - 1;      // copy groups after both the tile and chunk 0
    int warp = threadIdx.x >> 5, units = (T.M + 15) / 16, mine = max(units - warp + WARPS - 1, 0) / WARPS;
    const half* res = (const half*)extra;
    if (narrow) {
        switch (mine) {
            case 0: conv_warp<0, 2>(L, T, tile, res, S, newer); break;
            case 1: conv_warp<1, 2>(L, T, tile, res, S, newer); break;
            case 2: conv_warp<2, 2>(L, T, tile, res, S, newer); break;
            case 3: conv_warp<3, 2>(L, T, tile, res, S, newer); break;
            default: conv_warp<4, 2>(L, T, tile, res, S, newer);
        }
    } else {
        switch (mine) {
            case 0: conv_warp<0, 4>(L, T, tile, res, S, newer); break;
            case 1: conv_warp<1, 4>(L, T, tile, res, S, newer); break;
            default: conv_warp<2, 4>(L, T, tile, res, S, newer);
        }
    }
    __syncthreads(); PROF(62);
    S.advance();
    if (L.psum) {
        const float* sums = (const float*)tile;
        int per = narrow ? 4 : 8;
        if ((int)threadIdx.x < 4 * per) {
            int c = threadIdx.x, j = c / 8, r = (c & 7) >> 1;
            float s = 0;
            for (int wp = 0; wp < WARPS; wp++)
                for (int g = 0; g < 8; g++) s += sums[(wp * 32 + g * 4 + r) * per + 2 * j + (c & 1)];
            L.psum[(size_t)(T.ch0 + c) * tiles + t] = s;
        }
        __syncthreads();
    }
}

// ---- head -----------------------------------------------------------------------------------------------------------

// Dense layers read fp16 weights in the order the threads use them: [round][row][part], 8 weights each (see pack_dense).
__host__ __device__ __forceinline__ int dense_parts(int rows) { return THREADS / rows > 1 ? THREADS / rows : 1; }
__host__ __device__ __forceinline__ int dense_rounds(int rows, int cols) { int p = dense_parts(rows), u = (cols + 7) / 8; return (u + p - 1) / p; }
__host__ __device__ __forceinline__ int dense_bytes(int rows, int cols) { return dense_rounds(rows, cols) * rows * dense_parts(rows) * 16; }

struct HeadMem {                                  // shared memory of the head
    float *m, *ctx, *cell_w, *ctx_b, *mx, *cs, *g, *hid, *part, *fc1_b, *fc2_w, *psum;
    char *feat, *W, *last;
    int bytes;
    __host__ __device__ __forceinline__ HeadMem(const Head& h, char* sm, int blocks) {
        const int C = h.C, H = (h.hidden + 15) / 16 * 16;
        float* p = (float*)sm;
        m = p; p += C; ctx = p; p += C; cell_w = p; p += C; ctx_b = p; p += C;
        mx = p; p += 2 * WARPS * C;
        cs = p; p += 4 * WARPS > 2 * blocks ? 4 * WARPS : (2 * blocks + 3) / 4 * 4;
        g = p; p += dense_rounds(h.hidden, 2 * C + 2) * dense_parts(h.hidden) * 8;
        hid = p; p += H; part = p; p += THREADS; fc1_b = p; p += H; fc2_w = p; p += H;
        feat = (char*)p; p += (h.H * h.W / blocks + 1) * C / 2;
        last = (char*)p;                          // the last layers' weights replace the partial sums and the ctx weights
        psum = p; p += (C * h.tiles + 3) / 4 * 4;
        W = (char*)p;
        int a = h.has_ctx ? dense_bytes(C, C) : 0, b = dense_bytes(h.hidden, 2 * C + 2);
        a += (int)(W - last);
        bytes = (int)(last - sm) + (a > b ? a : b);
    }
};

__device__ __forceinline__ void cp_range(void* d, const void* s, int bytes) {
    for (int i = threadIdx.x * 16; i < bytes; i += THREADS * 16) cp16((char*)d + i, (const char*)s + i);
}

__device__ __forceinline__ void dense(const char* W, const float* v, int rows, int cols, const float* bias, float* part, float* out) {
    const int id = threadIdx.x, parts = dense_parts(rows), n = dense_rounds(rows, cols), used = rows * parts;
    if (id < used) {
        const int q = id % parts;
        float s = 0;
        for (int i = 0; i < n && (i * parts + q) * 8 < cols; i++) {
            uint4 w = lds(W + (i * used + id) * 16);
            const float* x = v + (i * parts + q) * 8;
            uint4 a = lds(x), b = lds(x + 4);
            half2 h0 = u2h2(w.x), h1 = u2h2(w.y), h2 = u2h2(w.z), h3 = u2h2(w.w);
            s += __half2float(h0.x) * __uint_as_float(a.x) + __half2float(h0.y) * __uint_as_float(a.y) + __half2float(h1.x) * __uint_as_float(a.z) + __half2float(h1.y) * __uint_as_float(a.w)
               + __half2float(h2.x) * __uint_as_float(b.x) + __half2float(h2.y) * __uint_as_float(b.y) + __half2float(h3.x) * __uint_as_float(b.z) + __half2float(h3.y) * __uint_as_float(b.w);
        }
        part[id] = s;
    }
    __syncthreads();
    if (id < rows) {
        float s = bias[id];
        for (int k = 0; k < parts; k++) s += part[id * parts + k];
        out[id] = s;
    }
    __syncthreads();
}

// before the last convolution has finished everywhere: the constant data
__device__ __forceinline__ void head_prefetch(const Head& h, char* sm) {
    HeadMem M(h, sm, gridDim.x);
    if (h.has_ctx) { cp_range(M.W, h.ctx_w, dense_bytes(h.C, h.C)); cp_range(M.ctx_b, h.ctx_b, h.C * 4); }
    cp_range(M.cell_w, h.cell_w, h.C * 4);
}

// context shift, cell map and this block's share of the pooling
__device__ __forceinline__ void head_cells(const Head& h, char* sm) {
    HeadMem M(h, sm, gridDim.x);
    const int C = h.C, id = threadIdx.x, P = h.H * h.W;
    const int i0 = (int)((long long)P * blockIdx.x / gridDim.x), i1 = (int)((long long)P * (blockIdx.x + 1) / gridDim.x);
    cp_range(M.psum, h.psum, C * h.tiles * 4);
    cp_range(M.feat, h.f + (size_t)i0 * C, (i1 - i0) * C * 2);
    cp_commit();
    cp_wait(0);
    __syncthreads();
    for (int k = id; k < C; k += THREADS) {
        float s = 0;
        for (int i = 0; i < h.tiles; i++) s += M.psum[k * h.tiles + i];
        M.m[k] = s / (float)P;
    }
    __syncthreads();
    if (h.has_ctx) dense(M.W, M.m, C, C, M.ctx_b, M.part, M.ctx);
    else { if (id < C) M.ctx[id] = 0.0f; __syncthreads(); }
    if (blockIdx.x == 0) {                        // fetch the last layers' weights
        cp_range(M.last, h.fc1_w, dense_bytes(h.hidden, 2 * C + 2));
        cp_range(M.fc1_b, h.fc1_b, h.hidden * 4);
        cp_range(M.fc2_w, h.fc2_w, h.hidden * 4);
        cp_commit();
    }
    // each half warp holds one pixel: lane j has channels 8j .. 8j+7
    const int hw = id >> 4, j = id & 15;
    float mv[8], cv[8], wv[8];
    const bool on = j * 8 < C;
    for (int k = 0; k < 8; k++) { mv[k] = 0.0f; cv[k] = on ? M.ctx[j * 8 + k] : 0.0f; wv[k] = on ? M.cell_w[j * 8 + k] : 0.0f; }
    float cmax = -INFINITY, csum = 0;
    for (int i = i0 + hw; i < i1; i += 2 * WARPS) {
        float s = 0;
        if (on) {
            uint4 v = lds(M.feat + ((i - i0) * C + j * 8) * 2);
            unsigned z[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; k++) {
                half2 q = u2h2(z[k]);
                float a = __half2float(q.x) + cv[2 * k], b = __half2float(q.y) + cv[2 * k + 1];
                if (h.has_ctx) { a = fmaxf(a, 0.0f); b = fmaxf(b, 0.0f); }
                mv[2 * k] = fmaxf(mv[2 * k], a); mv[2 * k + 1] = fmaxf(mv[2 * k + 1], b);
                s += a * wv[2 * k] + b * wv[2 * k + 1];
            }
        }
        for (int d = 8; d; d >>= 1) s += __shfl_xor_sync(0xffffu << (id & 16), s, d);      // over the 16 lanes of the half warp
        s += h.cell_b;
        if (j == 0) h.cellmap[i] = s;
        cmax = fmaxf(cmax, s); csum += s;
    }
    if (on) for (int k = 0; k < 8; k++) M.mx[hw * C + j * 8 + k] = mv[k];
    if (j == 0) { M.cs[2 * hw] = cmax; M.cs[2 * hw + 1] = csum; }
    __syncthreads();
    if (id < C) {
        float v = 0;
        for (int q = 0; q < 2 * WARPS; q++) v = fmaxf(v, M.mx[q * C + id]);
        atomicMax((unsigned*)h.pmax + id, __float_as_uint(v));      // v >= 0: ordered like its bits
    }
    if (id == 0) {
        float a = -INFINITY, b = 0;
        for (int q = 0; q < 2 * WARPS; q++) { a = fmaxf(a, M.cs[2 * q]); b += M.cs[2 * q + 1]; }
        *(float2*)(h.pcell + 2 * blockIdx.x) = make_float2(a, b);
    }
}

__device__ __forceinline__ float head_final(const Head& h, char* sm) {               // block 0; valid in thread 0
    HeadMem M(h, sm, gridDim.x);
    const int C = h.C, id = threadIdx.x;
    if (id < C) {
        float v = h.pmax[id];
        h.pmax[id] = 0.0f;                        // for the next launch
        M.g[id] = v;
        M.g[C + id] = M.m[id];
    }
    for (int i = id; i < (int)gridDim.x; i += THREADS) *(float2*)(M.cs + 2 * i) = *(const float2*)(h.pcell + 2 * i);
    cp_wait(0);
    __syncthreads();
    if (id == 0) {
        float a = -INFINITY, b = 0;
        for (int i = 0; i < (int)gridDim.x; i++) { a = fmaxf(a, M.cs[2 * i]); b += M.cs[2 * i + 1]; }
        M.g[2 * C] = a; M.g[2 * C + 1] = b / (float)(h.H * h.W);
        for (int k = 2 * C + 2; k < dense_rounds(h.hidden, 2 * C + 2) * dense_parts(h.hidden) * 8; k++) M.g[k] = 0.0f;
    }
    __syncthreads();
    dense(M.last, M.g, h.hidden, 2 * C + 2, M.fc1_b, M.part, M.hid);
    float s = h.fc2_b;
    if (id == 0) for (int i = 0; i < h.hidden; i++) s += M.fc2_w[i] * fmaxf(M.hid[i], 0.0f);
    return s;
}

extern __shared__ __align__(16) char smem[];



__global__ void __launch_bounds__(THREADS, 1) detect(const __grid_constant__ Args a) {
    Barrier bar{a.counter, 0, gridDim.x};
    int ref = a.ref >= 0 ? a.ref : a.state->ref;
    int dst = a.dst >= 0 ? a.dst : 1 - ref;
    const uchar4 *A = a.slot[ref], *B = a.slot[dst];
    PROF(0);
    if (a.src.p) {
        uchar4* o = a.slot[dst];
        switch (a.src.mode) {
            case 2: if (a.src.dtype == 0) prep_box<unsigned char, 2>(a, o); else prep_box<half, 2>(a, o); break;
            case 4: if (a.src.dtype == 0) prep_box<unsigned char, 4>(a, o); else prep_box<half, 4>(a, o); break;
            default:
                if (a.src.dtype == 0) prep_any<unsigned char>(a, o);
                else if (a.src.dtype == 1) prep_any<half>(a, o);
                else prep_any<float>(a, o);
        }
        __syncthreads(); PROF(1);
        if (a.net) bar.sync();
    }
    PROF(2);
    float logit = INFINITY;
    if (a.net) {
        Stream S;
        S.ring = (uint4*)smem; S.base = S.issued = 0;
        S.cur = {nullptr, 0, 0};
        for (int l = 0; l < a.n_layers; l++) {
            const Layer& L = a.layer[l];
            for (int t = blockIdx.x; t < L.tasks; t += gridDim.x) {
                if (!S.cur.w) { S.cur = task_weights(L, t); S.issued = 0; }
                S.next = {nullptr, 0, 0};
                if (t + (int)gridDim.x < L.tasks) S.next = task_weights(L, t + gridDim.x);
                else if (l + 1 < a.n_layers && (int)blockIdx.x < a.layer[l + 1].tasks) S.next = task_weights(a.layer[l + 1], blockIdx.x);
                S.same = S.next.w == S.cur.w && S.cur.chunks <= RING;
                conv_task(a, L, t, smem, A, B, S);
            }
            if (l == a.n_layers - 1) head_prefetch(a.head, smem);
            PROF(3 + 2 * l);
            bar.sync();
            PROF(4 + 2 * l);
        }
        head_cells(a.head, smem);
    }
    PROF(3 + 2 * a.n_layers);
    bar.arrive();
    if (blockIdx.x) return;
    bar.wait();
    PROF(4 + 2 * a.n_layers);
    if (a.net) logit = head_final(a.head, smem);
    if (threadIdx.x == 0) {
        PROF(5 + 2 * a.n_layers);
        *a.counter = 0;
        if (a.dst < 0 && logit > 0.0f) a.state->ref = dst;
        unsigned bits; memcpy(&bits, &logit, 4);
        *a.result = ((unsigned long long)a.seq << 32) | bits;
    }
}

// ---- host -----------------------------------------------------------------------------------------------------------

struct Conv { int cin, cout, stride; const uint4* w; const float* bias; int add_from; };   // add_from: layer whose INPUT is added, or -1

struct Net {
    std::vector<Conv> convs;
    int width[4], blocks[3], hidden, has_ctx, blocks_n, sms;
    void* mem = nullptr;                          // all weights in one allocation
    Head head{};
    size_t bytes = 0;
};

struct Plan {
    Net* net;
    Args args;
    void* mem = nullptr;
    unsigned long long* host = nullptr;           // results
    unsigned long long* host_dev = nullptr;
    int shared = 0;
    int feat_h, feat_w;
    int win_h = 0, win_w = 0, win = 0;            // window class of the last source size
};

struct Arena {                                    // two passes: size, then addresses
    char* base = nullptr;
    size_t off = 0;
    template <typename T> T* take(size_t n) { off = (off + 255) & ~size_t(255); T* p = (T*)(base + off); off += n * sizeof(T); return p; }
};

half h16(float v) { return __float2half(v); }

// weights [Cout][ky][kx][cin] -> [slice of 32][k step][2][lane][16 bytes]
void pack(const float* w, int cout, int kx, int cin, std::vector<half>& out) {
    int slices = (cout + 31) / 32, nc = cin / 16;
    for (int s = 0; s < slices; s++) {
        int nw = cout - 32 * s >= 32 ? 2 : 1;
        size_t at = (size_t)s * 3 * kx * nc * 64 * 8;
        out.resize(at + (size_t)3 * kx * nc * 32 * nw * 8);
        half* o = out.data() + at;
        for (int k = 0; k < 3 * kx; k++)
            for (int c = 0; c < nc; c++)
                for (int j = 0; j < nw; j++)
                    for (int lane = 0; lane < 32; lane++)
                        for (int b = 0; b < 2; b++) {                       // two blocks of 8 channels
                            int n = 32 * s + 16 * j + 8 * b + (lane >> 2);
                            for (int e = 0; e < 4; e++) {
                                int kk = 2 * (lane & 3) + (e & 1) + 8 * (e >> 1);
                                *o++ = h16(w[((size_t)n * 3 * kx + k) * cin + c * 16 + kk]);
                            }
                        }
    }
}

void pack_dense(const float* w, int rows, int cols, std::vector<half>& out) {
    int parts = dense_parts(rows), n = dense_rounds(rows, cols);
    out.assign((size_t)n * rows * parts * 8, h16(0.0f));
    for (int i = 0; i < n; i++)
        for (int r = 0; r < rows; r++)
            for (int q = 0; q < parts; q++)
                for (int k = 0; k < 8; k++) {
                    int c = (i * parts + q) * 8 + k;
                    if (c < cols) out[(((size_t)i * rows + r) * parts + q) * 8 + k] = h16(w[(size_t)r * cols + c]);
                }
}

void set_tiles(Layer& L, int nty, int ntx) {
    L.nty = nty; L.ntx = ntx; L.tasks = nty * ntx * L.slices;
}

int tile_shared(const Layer& L) {
    int hh = ceil_div(L.Ho, L.nty), ww = ceil_div(L.Wo, L.ntx);
    int rows = (hh - 1) * L.stride + 3, cols = (ww - 1) * L.stride + 3;
    int n = 0;
    for (int w = std::max(ww - 1, 1); w <= ww; w++) { Tile T; T.ww = w; layout(T, !L.in, L.Cin, L.stride, (w - 1) * L.stride + 3); n = std::max(n, rows * T.rowbytes); }
    n += !L.in ? 2 * rows * ((cols + 6) / 4) * 16 : L.add ? hh * ww * 64 : 0;
    if (L.psum) n = std::max(n, THREADS * 8 * 4);
    return RING * WORDS * 16 + n;
}

// Tile grid: smallest estimated time of the slowest SM. Costs in units of one m16n8k16 product per sub-core.
void choose_tiles(Layer& L, int sms, int max_shared) {
    double best = 1e30;
    int by = 1, bx = 1;
    bool narrow = L.Cout < 32;
    int cap = narrow ? 16 * WARPS * 4 : 16 * WARPS * 2;
    if (L.Cout % 32 && L.Cout > 32) cap = 16 * WARPS * 2;
    int steps = L.in ? 9 * (L.Cin / 16) : 6;
    for (int ny = 1; ny <= L.Ho; ny++)
        for (int nx = 1; nx <= L.Wo; nx++) {
            int hh = ceil_div(L.Ho, ny), ww = ceil_div(L.Wo, nx);
            if (hh * ww > cap) continue;
            if (hh * ww < 16) break;
            Layer t = L;
            set_tiles(t, ny, nx);
            int sh = tile_shared(t);
            if (sh > max_shared) continue;
            int units = ceil_div(hh * ww, 16), per_core = ceil_div(units, 4);
            double compute = per_core * (narrow ? 2 : 4) * 16.0 * steps * 1.15;
            double load = sh / 24.0 + 600 + units * (narrow ? 1 : 2) * 16;                 // tile load, write back, fixed cost per task
            double rounds = ceil_div(t.tasks, sms);
            double c = rounds * (compute + load);
            if (c < best) { best = c; by = ny; bx = nx; }
        }
    set_tiles(L, by, bx);
}

}  // namespace

// ---- entry points ---------------------------------------------------------------------------------------------------

// p: all parameters as float32, in network order: per convolution the effective weights [Cout][3][3][Cin] and bias [Cout]
// (first one: 9 input channels A rgb, 8 (B-A) rgb, 8 |B-A| rgb in units of 1), then ctx weight [C][C] and bias [C] (if has_ctx),
// cell weight [C] and bias, fc1 weight [hidden][2C+2] and bias, fc2 weight [hidden] and bias.
DD_API void* dd_infer_net(const int* width, const int* blocks, int hidden, int has_ctx, float diff_gain, const float* p, long long n_floats) {
    Net* n = new Net;
    memcpy(n->width, width, 16); memcpy(n->blocks, blocks, 12);
    n->hidden = hidden; n->has_ctx = has_ctx;
    int dev; DD_CHECK(cudaGetDevice(&dev));
    DD_CHECK(cudaDeviceGetAttribute(&n->sms, cudaDevAttrMultiProcessorCount, dev));
    struct Shape { int cin, cout, stride, add; };
    std::vector<Shape> shapes;
    shapes.push_back({9, width[0], 2, 0});
    shapes.push_back({width[0], width[1], 2, 0});
    for (int s = 0; s < 3; s++) {
        if (s) shapes.push_back({width[s], width[s + 1], 2, 0});
        for (int b = 0; b < blocks[s]; b++) { shapes.push_back({width[s + 1], width[s + 1], 1, 0}); shapes.push_back({width[s + 1], width[s + 1], 1, 1}); }
    }
    if ((int)shapes.size() > MAX_LAYERS || hidden > THREADS) { std::fprintf(stderr, "dd_infer_net: network too large\n"); delete n; return nullptr; }
    for (int s = 0; s < 4; s++) if (width[s] % 16 || width[s] > MAX_C || width[s] < 16) { std::fprintf(stderr, "dd_infer_net: unsupported width\n"); delete n; return nullptr; }
    const float* p0 = p;
    std::vector<std::vector<half>> packed;
    std::vector<const float*> biases;
    for (size_t i = 0; i < shapes.size(); i++) {
        auto s = shapes[i];
        std::vector<half> o;
        if (i == 0) {
            // rows of 27 inputs padded to 32; the kernel feeds level / 256, so the scale 1 / 255 is folded in here
            std::vector<float> w((size_t)s.cout * 3 * 32, 0.0f);
            for (int c = 0; c < s.cout; c++)
                for (int y = 0; y < 3; y++)
                    for (int x = 0; x < 27; x++) w[((size_t)c * 3 + y) * 32 + x] = p[((size_t)c * 3 + y) * 27 + x] * (256.0f / 255.0f) * (x % 9 < 3 ? 1.0f : diff_gain);
            pack(w.data(), s.cout, 1, 32, o);
        } else pack(p, s.cout, 3, s.cin, o);
        packed.push_back(std::move(o));
        p += (size_t)s.cout * 9 * s.cin;
        biases.push_back(p);
        p += s.cout;
    }
    const int C = width[3];
    const float *ctx_w = nullptr, *ctx_b = nullptr;
    if (has_ctx) { ctx_w = p; p += C * C; ctx_b = p; p += C; }
    const float* cell_w = p; p += C;
    n->head.cell_b = *p++;
    const float* fc1_w = p; p += (size_t)hidden * (2 * C + 2);
    const float* fc1_b = p; p += hidden;
    const float* fc2_w = p; p += hidden;
    n->head.fc2_b = *p++;
    if (p - p0 != n_floats) { std::fprintf(stderr, "dd_infer_net: expected %lld floats, got %lld\n", (long long)(p - p0), n_floats); delete n; return nullptr; }
    std::vector<half> ctx, fc1;
    if (has_ctx) pack_dense(ctx_w, C, C, ctx);
    pack_dense(fc1_w, hidden, 2 * C + 2, fc1);
    std::vector<char> staging;
    for (int pass = 0; pass < 2; pass++) {
        Arena A;
        A.base = (char*)n->mem;
        n->convs.clear();
        auto put = [&](const void* src, size_t bytes) {
            char* d = A.take<char>(bytes);
            if (pass) memcpy(staging.data() + (d - (char*)n->mem), src, bytes);
            return d;
        };
        for (size_t i = 0; i < shapes.size(); i++) {
            const uint4* w = (const uint4*)put(packed[i].data(), packed[i].size() * 2);
            const float* b = (const float*)put(biases[i], shapes[i].cout * 4);
            n->convs.push_back({shapes[i].cin, shapes[i].cout, shapes[i].stride, w, b, shapes[i].add});
        }
        if (has_ctx) { n->head.ctx_w = (const half*)put(ctx.data(), ctx.size() * 2); n->head.ctx_b = (const float*)put(ctx_b, C * 4); }
        n->head.cell_w = (const float*)put(cell_w, C * 4);
        n->head.fc1_w = (const half*)put(fc1.data(), fc1.size() * 2);
        n->head.fc1_b = (const float*)put(fc1_b, hidden * 4);
        n->head.fc2_w = (const float*)put(fc2_w, hidden * 4);
        if (!pass) { n->bytes = A.off; staging.assign(A.off, 0); DD_CHECK(cudaMalloc(&n->mem, A.off)); }
    }
    DD_CHECK(cudaMemcpy(n->mem, staging.data(), n->bytes, cudaMemcpyHostToDevice));
    n->head.C = C; n->head.hidden = hidden; n->head.has_ctx = has_ctx;
    return n;
}

DD_API void dd_infer_net_free(void* net) {
    Net* n = (Net*)net;
    if (!n) return;
    DD_CHECK(cudaFree(n->mem));
    delete n;
}

// One plan per working resolution: buffers, tile grids, reference slots. tiles: optional {nty, ntx} per layer (0: automatic).
DD_API void* dd_infer_plan(void* net, int H, int W, const int* tiles) {
    Net* n = (Net*)net;
    Plan* p = new Plan;
    p->net = n;
    Args& a = p->args;
    memset((void*)&a, 0, sizeof(a));
    a.H = H; a.W = W; a.n_layers = (int)n->convs.size(); a.head = n->head;
    int dev, MAX_SHARED;
    DD_CHECK(cudaGetDevice(&dev));
    DD_CHECK(cudaDeviceGetAttribute(&MAX_SHARED, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    size_t bytes = 0;
    for (int pass = 0; pass < 2; pass++) {
        Arena A;
        A.base = (char*)p->mem;
        for (int i = 0; i < 4; i++) a.slot[i] = A.take<uchar4>((size_t)H * W);
        const half* x = nullptr;
        const half* skip = nullptr;
        int h = H, w = W;
        // activations are reused: a layer only needs its input, its residual and its output
        half* buf[3];
        size_t largest[3] = {0, 0, 0};
        {
            int hh = H, ww = W;
            for (int i = 0; i < a.n_layers; i++) {
                if (n->convs[i].stride == 2) { hh = ceil_div(hh, 2); ww = ceil_div(ww, 2); }
                size_t s = (size_t)hh * ww * n->convs[i].cout;
                largest[i % 3] = std::max(largest[i % 3], s);
            }
        }
        for (int i = 0; i < 3; i++) buf[i] = A.take<half>(largest[i]);
        for (int i = 0; i < a.n_layers; i++) {
            const Conv& c = n->convs[i];
            Layer& L = a.layer[i];
            L.Hi = h; L.Wi = w;
            if (c.stride == 2) { h = ceil_div(h, 2); w = ceil_div(w, 2); }
            L.Ho = h; L.Wo = w; L.Cin = c.cin; L.Cout = c.cout; L.stride = c.stride; L.slices = (c.cout + 31) / 32;
            L.w = c.w; L.bias = c.bias;
            L.in = x;
            L.add = c.add_from ? skip : nullptr;
            L.out = buf[i % 3];
            skip = x;                              // the input of this layer is the residual of the next one
            if (!pass) L.in = i ? (const half*)16 : nullptr;
            if (i == a.n_layers - 1) L.psum = (float*)16;
            if (!pass) {
                if (tiles && tiles[2 * i]) set_tiles(L, tiles[2 * i], tiles[2 * i + 1]);
                else choose_tiles(L, n->sms, MAX_SHARED);
            }
            p->shared = std::max(p->shared, tile_shared(L));
            if (i == a.n_layers - 1) L.psum = A.take<float>((size_t)L.nty * L.ntx * L.Cout);
            x = L.out;
        }
        Head& hd = a.head;
        const Layer& last = a.layer[a.n_layers - 1];
        hd.f = last.out; hd.psum = last.psum; hd.H = h; hd.W = w; hd.tiles = last.nty * last.ntx;
        hd.pmax = A.take<float>(hd.C);
        hd.pcell = A.take<float>((size_t)n->sms * 2);
        hd.cellmap = A.take<float>((size_t)h * w);
        a.state = A.take<State>(1);
        a.counter = A.take<unsigned>(64);
        if (!pass) { bytes = A.off + 256; DD_CHECK(cudaMalloc(&p->mem, bytes)); }
    }
    p->feat_h = a.head.H; p->feat_w = a.head.W;
    p->shared = std::max(p->shared, HeadMem(a.head, nullptr, n->sms).bytes);
    if (p->shared > MAX_SHARED) { std::fprintf(stderr, "dd_infer_plan: %d bytes of shared memory needed\n", p->shared); cudaFree(p->mem); delete p; return nullptr; }
    DD_CHECK(cudaMemset(p->mem, 0, bytes));
    DD_CHECK(cudaHostAlloc((void**)&p->host, RESULTS * 8, cudaHostAllocMapped));
    memset(p->host, 0, RESULTS * 8);
    DD_CHECK(cudaHostGetDevicePointer((void**)&p->host_dev, p->host, 0));
    DD_CHECK(cudaFuncSetAttribute(detect, cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_SHARED));
    return p;
}

DD_API void dd_infer_plan_free(void* plan) {
    Plan* p = (Plan*)plan;
    if (!p) return;
    DD_CHECK(cudaDeviceSynchronize());
    DD_CHECK(cudaFree(p->mem));
    DD_CHECK(cudaFreeHost(p->host));
    delete p;
}

// Queue one call. src: the frame (null: slot dst already holds it). sc, sy, sx: channel, row and pixel stride in elements.
// dst, ref: slots 0..3, or -1 for the automatic pair (slots 0 and 1; the kernel keeps the last kept frame as reference).
// net 0: only prepare the frame (dst -1: and make it the reference). seq must be > 0 and identifies the result.
DD_API void dd_infer_run(void* plan, const void* src, long long sc, long long sy, int sx, int H, int W, int dtype, int dst, int ref, int net, unsigned seq, cudaStream_t stream) {
    Plan* p = (Plan*)plan;
    Args a = p->args;
    a.src = {src, sc, sy, sx, H, W, dtype, 0};
    if (sx == 1 && H % a.H == 0 && W % a.W == 0 && H / a.H == W / a.W && dtype <= 1) {
        int f = H / a.H, sz = dtype ? 2 : 1;
        if ((f == 2 || f == 4) && (((uintptr_t)src | (uintptr_t)(sc * sz) | (uintptr_t)(sy * sz)) & 15) == 0 && W % 16 == 0) a.src.mode = f;
    }
    if (!a.src.mode) {
        // every window of an adaptive pool has 2 x 2 pixels for factors 4/3 (720p), 3/2 and 2, and 1 x 1 without scaling
        auto window = [](int n, int m) {
            int w = -1;
            for (int i = 0; i < m; i++) { int k = (int)(((long long)(i + 1) * n + m - 1) / m - (long long)i * n / m); if (w < 0) w = k; else if (w != k) return 0; }
            return w;
        };
        if (p->win_h != H || p->win_w != W) { p->win_h = H; p->win_w = W; int wy = window(H, a.H), wx = window(W, a.W); p->win = wy == wx && (wy == 1 || wy == 2) ? 10 + wy : 0; }
        a.src.mode = p->win;
    }
    a.dst = dst; a.ref = ref; a.net = net; a.seq = seq;
    a.result = p->host_dev + seq % RESULTS;
    void* argv[] = {&a};
    DD_CHECK(cudaLaunchCooperativeKernel((const void*)detect, dim3(p->net->sms), dim3(THREADS), argv, p->shared, stream));
}

// Wait for call seq (spins) and return its logit; NaN after two seconds without an answer.
DD_API float dd_infer_wait(void* plan, unsigned seq) {
    Plan* p = (Plan*)plan;
    volatile unsigned long long* r = p->host + seq % RESULTS;
    unsigned long long v;
    long long spins = 0;
    while ((unsigned)((v = *r) >> 32) != seq) {
        _mm_pause();
        if (++spins > 200000000LL) return NAN;
    }
    float f; unsigned bits = (unsigned)v; memcpy(&f, &bits, 4);
    return f;
}

DD_API int dd_infer_ready(void* plan, unsigned seq) { return (unsigned)(*(volatile unsigned long long*)(((Plan*)plan)->host + seq % RESULTS) >> 32) == seq; }

// For tests and tools: 0..3 frame slots, 4 cell map, 5 features, 16+i output of layer i (buffers are reused by later layers).
DD_API void* dd_infer_buffer(void* plan, int what, int* dims) {
    Plan* p = (Plan*)plan;
    Args& a = p->args;
    if (what < 4) { dims[0] = a.H; dims[1] = a.W; dims[2] = 4; return a.slot[what]; }
    if (what == 4) { dims[0] = a.head.H; dims[1] = a.head.W; dims[2] = 1; return a.head.cellmap; }
    int i = what == 5 ? a.n_layers - 1 : what - 16;
    if (i < 0 || i >= a.n_layers) return nullptr;
    dims[0] = a.layer[i].Ho; dims[1] = a.layer[i].Wo; dims[2] = a.layer[i].Cout;
    return a.layer[i].out;
}

// current reference slot of the automatic pair (waits for the device)
DD_API int dd_infer_ref(void* plan) { State s; DD_CHECK(cudaDeviceSynchronize()); DD_CHECK(cudaMemcpy(&s, ((Plan*)plan)->args.state, sizeof(s), cudaMemcpyDeviceToHost)); return s.ref; }

DD_API int dd_infer_info(void* plan, int* out) {                                      // per layer: Ho Wo Cin Cout stride nty ntx tasks; returns layers
    Args& a = ((Plan*)plan)->args;
    for (int i = 0; i < a.n_layers; i++) {
        const Layer& L = a.layer[i];
        int v[8] = {L.Ho, L.Wo, L.Cin, L.Cout, L.stride, L.nty, L.ntx, L.tasks};
        memcpy(out + 8 * i, v, 32);
    }
    return a.n_layers;
}

DD_API void dd_infer_read(const void* src, void* dst, long long bytes) { DD_CHECK(cudaDeviceSynchronize()); DD_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }

#ifdef DD_PROF
DD_API void dd_infer_prof(long long* out) { DD_CHECK(cudaDeviceSynchronize()); DD_CHECK(cudaMemcpyFromSymbol(out, prof_buf, sizeof(long long) * 128 * 128)); }
#endif
