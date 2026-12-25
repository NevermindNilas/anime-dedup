// 3x3 convolutions (padding 1, stride 1 or 2) and their input gradients for DedupNet v3: fp16 NHWC, implicit GEMM on tensor cores.
//
//   forward / stride-1 backward   One thread block computes a tile of (MB*WM) x 16 output pixels, all output channels. The halo-extended input tile
//                                 is copied to shared memory once; GEMM rows are output pixels, k = (ky, kx, channel), and ldmatrix picks each
//                                 8-channel row of a patch straight out of the tile, so patches are never materialized.
//   stride-2 backward             An input pixel sees 1, 2, 2 or 4 kernel positions depending on its parity: four GEMMs with their own k extent run on
//                                 the same gradient tile, no zeros are multiplied.
//
// Weights are first rewritten by a tiny kernel into the register layout of the mma B operand ("fragments", one 16-byte vector per lane) in a scratch
// buffer that belongs to the stream. Every warp streams its fragments from L1/L2, one or two steps ahead of their use; they never occupy shared memory.
// Bias and residual are the start value of the fp32 accumulators; the ReLU mask is reduced to one bit per element when it is read.
//
// Reading the ReLU mask of dx as fp16 activations is up to 40% of the memory traffic of a backward pass. The *_bits entry points avoid it: the forward
// pass has its input x in shared memory anyway and also writes x > 0 as one bit per element, the backward pass reads those bits.
#include "common.cuh"
#include <map>
#include <mutex>
#include <type_traits>

#define DEV __device__ __forceinline__

// ------------------------------------------------------------------------------------------------ device primitives
DEV uint32_t shared_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16-byte asynchronous copy global -> shared; bytes = 0 writes zeros (padding)
DEV void cp16(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int LEFT> DEV void cp_wait_group() { asm volatile("cp.async.wait_group %0;" ::"n"(LEFT) : "memory"); }
DEV void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }

DEV void ldm4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
// C(16x8, f32) += A(16x16, f16) * B(16x8, f16)
DEV void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Inside each group of 4 lanes: lane t holds pair t of the 8-wide blocks 0..3  <->  lane t holds the whole block t. Its own inverse.
DEV void quad_transpose(uint32_t (&e)[4], int t) {
    uint32_t o[4];
    for (int i = 0; i < 4; i++) o[i] = e[i];
#pragma unroll
    for (int r = 1; r < 4; r++) {
        int j = t ^ r;
        uint32_t v = j < 2 ? (j == 0 ? e[0] : e[1]) : (j == 2 ? e[2] : e[3]);
        v = __shfl_xor_sync(0xffffffffu, v, r);
        if (j == 0) o[0] = v; else if (j == 1) o[1] = v; else if (j == 2) o[2] = v; else o[3] = v;
    }
    for (int i = 0; i < 4; i++) e[i] = o[i];
}

DEV void unpack(uint32_t v, float& a, float& b) {
    half2 h = *reinterpret_cast<half2*>(&v);
    a = __low2float(h); b = __high2float(h);
}
DEV uint32_t pack(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
DEV uint32_t positive_bits(uint4 v) {           // one bit per fp16 element > 0
    uint32_t r = 0, w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t lo = w[i] & 0xffffu, hi = w[i] >> 16;
        r |= (uint32_t)(lo - 1u < 0x7c00u) << (2 * i) | (uint32_t)(hi - 1u < 0x7c00u) << (2 * i + 1);       // 0x0001..0x7c00: positive, not NaN
    }
    return r;
}
DEV uint4 keep_bits(const uint32_t (&e)[4], uint32_t bits) {
    uint32_t r[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t m = (bits >> (2 * i) & 1u ? 0xffffu : 0u) | (bits >> (2 * i + 1) & 1u ? 0xffff0000u : 0u);
        r[i] = e[i] & m;
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}

// ------------------------------------------------------------------------------------------------ weight fragments
// frag[column group of NB*8][channel group of 16*GS][ky*3+kx][k step of 16 channels, GS per group][NB/2][lane]: uint4 = B operand of two neighbouring 8-column blocks.
// swap = 0: B[k][n] = w[n][ky][kx][k]; swap = 1 (backward): B[k][n] = w[k][2-ky][2-kx][n]
__global__ void frag_k(const half* __restrict__ w, uint4* __restrict__ frag, int CA, int CN, int CIN, int NB, int GS, int swap, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int lane = i & 31, r = i >> 5, half_nb = NB / 2, groups = CA / (16 * GS);
    int p = r % half_nb; r /= half_nb;
    int s = r % GS; r /= GS;
    int kp = r % 9; r /= 9;
    s += r % groups * GS;
    int wn = r / groups, t = lane & 3, g = lane >> 2;
    half v[8];
    for (int b = 0; b < 2; b++)
        for (int q = 0; q < 4; q++) {
            int n = wn * NB * 8 + (2 * p + b) * 8 + g;
            int k = s * 16 + (q >> 1) * 8 + 2 * t + (q & 1);
            v[4 * b + q] = swap ? w[(k * 9 + 8 - kp) * CIN + n] : w[(n * 9 + kp) * CIN + k];
        }
    frag[i] = *reinterpret_cast<uint4*>(v);
}

template <int NB> struct Frag { uint4 v[NB / 2]; };
template <int NB> DEV Frag<NB> load_frag(const uint4* p) {
    Frag<NB> f;
#pragma unroll
    for (int i = 0; i < NB / 2; i++)
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f.v[i].x), "=r"(f.v[i].y), "=r"(f.v[i].z), "=r"(f.v[i].w) : "l"(p + i * 32));
    __syncwarp();          // orders memory: keeps the assembler from sinking the prefetch down to its use
    return f;
}
template <int NB> DEV void mma_row(float (&c)[NB][4], const uint32_t (&a)[4], const Frag<NB>& f) {
#pragma unroll
    for (int i = 0; i < NB / 2; i++) {
        mma(c[2 * i], a, f.v[i].x, f.v[i].y);
        mma(c[2 * i + 1], a, f.v[i].z, f.v[i].w);
    }
}

// Copy a halo-extended tile of TH x TW pixels whose corner is pixel (y0, x0) of image n to shared memory, zeros outside of the image.
// Layout [TH][C/8][TW] of 8-channel vectors: the 8 rows that an ldmatrix gathers come from neighbouring pixels, so they must sit side by side to
// touch different memory banks (pixels stored as [TW][C] would put all of them into the same 4 banks and serialize every load). At stride 2 the
// GEMM rows are 2 pixels apart, therefore even columns are stored first, then the odd ones.
template <int TW, int S> DEV constexpr int column(int tx) { return S == 1 ? tx : (tx & 1) * ((TW + 1) / 2) + tx / 2; }
template <int TH, int TW, int C, int S, int G = C> DEV void load_tile(uint32_t sm, const half* x, int n, int y0, int x0, int H, int W, int c0 = 0) {
    constexpr int V = G / 8, TOTAL = TH * TW * V;
    const half* img = x + (size_t)n * H * W * C;
    for (int i = threadIdx.x; i < TOTAL; i += blockDim.x) {
        int px = i / V, c = i - px * V, ty = px / TW, tx = px - ty * TW, yy = y0 + ty, xx = x0 + tx;
        bool in = (unsigned)yy < (unsigned)H && (unsigned)xx < (unsigned)W;
        cp16(sm + ((ty * V + c) * TW + column<TW, S>(tx)) * 16, img + (in ? (size_t)(yy * W + xx) * C + c0 + c * 8 : 0), in ? 16 : 0);
    }
}

// ------------------------------------------------------------------------------------------------ forward, and backward at stride 1
// G: channels per group. The k loop runs over channel groups; with G < CI the tile holds only two groups at a time (one in use, the next one arriving),
// which leaves more of the L1 to the weights.
template <int CI, int CO, int S, int MB, int WM, int NB, int G>
__global__ void conv_k(const half* __restrict__ x, half* __restrict__ y, const uint4* __restrict__ frag, const float* __restrict__ bias,
                       const half* __restrict__ add, const half* __restrict__ mask, const uint8_t* __restrict__ mbits, uint8_t* __restrict__ xbits, int relu,
                       int H, int W, int OH, int OW) {
    constexpr int TW = 16, TH = MB * WM, IW = S * (TW - 1) + 3, IH = S * (TH - 1) + 3, STEPS = G / 16, GROUPS = CI / G;
    constexpr int ROWB = IW * G * 2, VECB = IW * 16;               // bytes from one tile row / one group of 8 channels to the next
    extern __shared__ __align__(16) char smem[];
    const uint32_t sm = shared_addr(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp % WM, wn = warp / WM, t = lane & 3, g = lane >> 2;
    const int n = blockIdx.z, oy0 = blockIdx.y * TH, ox0 = blockIdx.x * TW;

    auto load_group = [&](int gi) { load_tile<IH, IW, CI, S, G>(sm + (gi & 1) * IH * ROWB, x, n, oy0 * S - 1, ox0 * S - 1, H, W, gi * G); cp_commit(); };
    load_group(0);

    // Every lane owns 16-byte vectors of the output: NB = 4: rows g and g+8, columns t*8..; NB = 2: row g + 8*(t/2), columns (t%2)*8..
    const int vx = ox0 + (NB == 4 ? g : g + 8 * (t >> 1)), vc = wn * NB * 8 + (NB == 4 ? t : (t & 1)) * 8;
    auto vec_index = [&](int m, int h) { return ((size_t)(n * OH + oy0 + wm * MB + m) * OW + vx + 8 * h) * CO + vc; };
    auto vec_inside = [&](int m, int h) { return oy0 + wm * MB + m < OH && vx + 8 * h < OW; };

    float acc[MB][NB][4];
    {
        float b[NB][2];
#pragma unroll
        for (int j = 0; j < NB; j++) {
            b[j][0] = bias ? bias[wn * NB * 8 + j * 8 + 2 * t] : 0.f;
            b[j][1] = bias ? bias[wn * NB * 8 + j * 8 + 2 * t + 1] : 0.f;
        }
#pragma unroll
        for (int m = 0; m < MB; m++)
#pragma unroll
            for (int j = 0; j < NB; j++) { acc[m][j][0] = acc[m][j][2] = b[j][0]; acc[m][j][1] = acc[m][j][3] = b[j][1]; }
    }
    if (add) {
        uint4 v[MB][NB / 2];
#pragma unroll
        for (int m = 0; m < MB; m++)
#pragma unroll
            for (int h = 0; h < NB / 2; h++) v[m][h] = vec_inside(m, h) ? *reinterpret_cast<const uint4*>(add + vec_index(m, h)) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int m = 0; m < MB; m++)
#pragma unroll
            for (int h = 0; h < NB / 2; h++) {
                uint32_t e[4] = {v[m][h].x, v[m][h].y, v[m][h].z, v[m][h].w};
                quad_transpose(e, t);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float p, q; unpack(e[j], p, q);
                    float(&c)[4] = acc[m][j % NB];
                    const int r = NB == 4 ? h : j / NB;
                    c[2 * r] += p; c[2 * r + 1] += q;
                }
            }
    }
    uint32_t bits[MB] = {};
    if (mask) {
#pragma unroll
        for (int m = 0; m < MB; m++)
#pragma unroll
            for (int h = 0; h < NB / 2; h++)
                if (vec_inside(m, h)) bits[m] |= positive_bits(*reinterpret_cast<const uint4*>(mask + vec_index(m, h))) << (8 * h);
    } else if (mbits) {
#pragma unroll
        for (int m = 0; m < MB; m++)
#pragma unroll
            for (int h = 0; h < NB / 2; h++)
                if (vec_inside(m, h)) bits[m] |= (uint32_t)mbits[vec_index(m, h) / 8] << (8 * h);
    }

    const uint32_t base = sm + wm * MB * S * ROWB + (lane & 15) * 16 + (lane >> 4) * VECB;
    const uint4* f = frag + (size_t)wn * 9 * (CI / 16) * (NB / 2) * 32 + lane;
    constexpr int FS = (NB / 2) * 32, TOTAL = 9 * CI / 16;
    int left = TOTAL - 2;                                           // steps whose weights are still to be requested; always 2 steps ahead
    Frag<NB> cur = load_frag<NB>(f), next = load_frag<NB>(f + FS);
    f += 2 * FS;
    const int rows = OH - (oy0 + wm * MB);                          // rows of this warp inside the image; at the bottom edge a warp may skip half or all
    auto run_group = [&](int gi, auto rows_) {
#pragma unroll 1
        for (int kp = 0; kp < 9; kp++) {
            const uint32_t pa = base + (gi & 1) * IH * ROWB + (kp / 3) * ROWB + column<IW, S>(kp % 3) * 16;
#pragma unroll
            for (int s = 0; s < STEPS; s++) {
                Frag<NB> after = next;
                if (left > 0) after = load_frag<NB>(f);
                f += FS; left--;
#pragma unroll
                for (int m = 0; m < decltype(rows_)::value; m++) {
                    uint32_t a[4];
                    ldm4(a, pa + m * S * ROWB + s * 2 * VECB);
                    mma_row<NB>(acc[m], a, cur);
                }
                cur = next; next = after;
            }
        }
    };
#pragma unroll 1
    for (int gi = 0; gi < GROUPS; gi++) {
        if (gi + 1 < GROUPS) {
            if (gi) __syncthreads();                                // everybody is done with the buffer that is overwritten now
            load_group(gi + 1);
            cp_wait_group<1>();
        } else {
            cp_wait_group<0>();
        }
        __syncthreads();
        if (xbits) {                                                // the S*TH x S*16 input pixels that belong to this tile
            constexpr int V = G / 8, COLS = S * TW, NV = S * TH * COLS * V;
            for (int i = threadIdx.x; i < NV; i += blockDim.x) {
                const int px = i / V, v = i - px * V, ty = px / COLS, tx = px - ty * COLS, yy = oy0 * S + ty, xx = ox0 * S + tx;
                if (yy >= H || xx >= W) continue;
                const uint4* q = reinterpret_cast<const uint4*>(smem + (gi & 1) * IH * ROWB) + ((ty + 1) * V + v) * IW + column<IW, S>(tx + 1);
                xbits[((size_t)(n * H + yy) * W + xx) * (CI / 8) + gi * V + v] = (uint8_t)positive_bits(*q);
            }
        }
        if (rows > MB / 2) run_group(gi, std::integral_constant<int, MB>());
        else if (rows > 0) run_group(gi, std::integral_constant<int, MB / 2>());
    }

#pragma unroll
    for (int m = 0; m < MB; m++)
#pragma unroll
        for (int h = 0; h < NB / 2; h++) {
            uint32_t e[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float(&c)[4] = acc[m][j % NB];
                const int r = NB == 4 ? h : j / NB;
                float p = c[2 * r], q = c[2 * r + 1];
                if (relu) { p = p < 0.f ? 0.f : p; q = q < 0.f ? 0.f : q; }       // lets NaN through like torch
                e[j] = pack(p, q);
            }
            quad_transpose(e, t);
            uint4 v = make_uint4(e[0], e[1], e[2], e[3]);
            if (mask || mbits) v = keep_bits(e, bits[m] >> (8 * h));
            if (vec_inside(m, h)) *reinterpret_cast<uint4*>(y + vec_index(m, h)) = v;
        }
}

// ------------------------------------------------------------------------------------------------ backward at stride 2
// CI: channels of the gradient g (the conv's Cout), CO: channels of dx (the conv's Cin). Cells (e, f) of g -> pixels (2e+a, 2f+b) of dx:
//   row 2e   = g[e] w[ky=1];  row 2e+1 = g[e] w[ky=2] + g[e+1] w[ky=0];  the same for columns.  In the flipped weights of frag_k: ky' = 2 - ky.
template <int CI, int CO, int MB, int WM, int NB>
__global__ void back2_k(const half* __restrict__ gin, half* __restrict__ dx, const uint4* __restrict__ frag, const half* __restrict__ mask,
                        const uint8_t* __restrict__ mbits, const half* __restrict__ add, int H, int W, int GH, int GW) {
    constexpr int TW = 16, TH = MB * WM, IW = TW + 1, IH = TH + 1, STEPS = CI / 16;
    constexpr int ROWB = IW * CI * 2, VECB = IW * 16;
    extern __shared__ __align__(16) char smem[];
    const uint32_t sm = shared_addr(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp % WM, wn = warp / WM, t = lane & 3, g = lane >> 2;
    const int n = blockIdx.z, e0 = blockIdx.y * TH, f0 = blockIdx.x * TW;
    load_tile<IH, IW, CI, 1>(sm, gin, n, e0, f0, GH, GW);

    // 16-byte vectors of dx owned by a lane, for cell row m, half row h (cells g or g+8) and, when NB = 4, column parity b. NB = 2: b = t / 2.
    const int vc = wn * NB * 8 + (NB == 4 ? t : (t & 1)) * 8;
    auto vx = [&](int h, int b) { return 2 * (f0 + g + 8 * h) + (NB == 4 ? b : (t >> 1)); };
    auto vy = [&](int a, int m) { return 2 * (e0 + wm * MB + m) + a; };
    auto index = [&](int a, int m, int h, int b) { return ((size_t)(n * H + vy(a, m)) * W + vx(h, b)) * CO + vc; };
    auto inside = [&](int a, int m, int h, int b) { return vy(a, m) < H && vx(h, b) < W; };

    uint32_t bits[2][MB] = {};                                      // NB/2 * 2 vectors per (a, m)
    if (mask) {
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int m = 0; m < MB; m++)
#pragma unroll
                for (int q = 0; q < NB; q++)
                    if (inside(a, m, q & 1, q >> 1)) bits[a][m] |= positive_bits(*reinterpret_cast<const uint4*>(mask + index(a, m, q & 1, q >> 1))) << (8 * q);
    } else if (mbits) {
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int m = 0; m < MB; m++)
#pragma unroll
                for (int q = 0; q < NB; q++)
                    if (inside(a, m, q & 1, q >> 1)) bits[a][m] |= (uint32_t)mbits[index(a, m, q & 1, q >> 1) / 8] << (8 * q);
    }
    cp_wait();
    __syncthreads();
    if (e0 + wm * MB >= GH) return;                                 // no barrier follows

    const uint32_t base = sm + wm * MB * ROWB + (lane & 15) * 16 + (lane >> 4) * VECB;
    const uint4* f = frag + (size_t)wn * 9 * STEPS * (NB / 2) * 32 + lane;
    auto fpos = [&](int ky, int kx) { return f + ((2 - ky) * 3 + (2 - kx)) * STEPS * (NB / 2) * 32; };
#pragma unroll
    for (int a = 0; a < 2; a++) {
        float acc[2][MB][NB][4] = {};
        if (add) {
#pragma unroll
            for (int m = 0; m < MB; m++)
#pragma unroll
                for (int q = 0; q < NB; q++) {
                    uint4 v = inside(a, m, q & 1, q >> 1) ? *reinterpret_cast<const uint4*>(add + index(a, m, q & 1, q >> 1)) : make_uint4(0, 0, 0, 0);
                    uint32_t e[4] = {v.x, v.y, v.z, v.w};
                    quad_transpose(e, t);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        float(&c)[4] = acc[NB == 4 ? q >> 1 : j / NB][m][j % NB];
                        unpack(e[j], c[2 * (q & 1)], c[2 * (q & 1) + 1]);
                    }
                }
        }
        // (g row e + dy) x (column parity b, g column f + dc): b = 0: kx = 1, dc = 0;  b = 1: kx = 2, dc = 0 and kx = 0, dc = 1
        const int UNITS = 3 * (a + 1);
        auto kpos = [&](int u) { int ky = a ? 2 - 2 * (u / 3) : 1, kx = u % 3 == 0 ? 1 : u % 3 == 1 ? 2 : 0; return fpos(ky, kx); };
        Frag<NB> cur = load_frag<NB>(kpos(0));
#pragma unroll
        for (int u = 0; u < UNITS; u++) {
            const int b = u % 3 ? 1 : 0;
            const uint32_t pa = base + (u / 3) * ROWB + (u % 3 == 2 ? 16 : 0);
#pragma unroll
            for (int s = 0; s < STEPS; s++) {
                Frag<NB> next = cur;
                if (s + 1 < STEPS) next = load_frag<NB>(kpos(u) + (s + 1) * (NB / 2) * 32);
                else if (u + 1 < UNITS) next = load_frag<NB>(kpos(u + 1));
#pragma unroll
                for (int m = 0; m < MB; m++) {
                    uint32_t x[4];
                    ldm4(x, pa + m * ROWB + s * 2 * VECB);
                    mma_row<NB>(acc[b][m], x, cur);
                }
                cur = next;
            }
        }
#pragma unroll
        for (int m = 0; m < MB; m++)
#pragma unroll
            for (int q = 0; q < NB; q++) {
                uint32_t e[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float(&c)[4] = acc[NB == 4 ? q >> 1 : j / NB][m][j % NB];
                    e[j] = pack(c[2 * (q & 1)], c[2 * (q & 1) + 1]);
                }
                quad_transpose(e, t);
                uint4 v = make_uint4(e[0], e[1], e[2], e[3]);
                if (mask || mbits) v = keep_bits(e, bits[a][m] >> (8 * q));
                if (inside(a, m, q & 1, q >> 1)) *reinterpret_cast<uint4*>(dx + index(a, m, q & 1, q >> 1)) = v;
            }
    }
}

// ------------------------------------------------------------------------------------------------ host side
// The weight kernel and the conv kernel that reads its result are enqueued as a pair: two host threads on one stream (ctypes releases the GIL) could
// otherwise interleave them, and one conv would run with the weights of the other.
static std::mutex enqueue_pair;

// Fragment buffer of a stream: work of one stream runs in order, so one buffer per stream is enough. Allocated on first use, never freed.
static uint4* frag_buffer(cudaStream_t stream) {
    static std::mutex mu;
    static std::map<cudaStream_t, uint4*> bufs;
    std::lock_guard<std::mutex> lock(mu);
    uint4*& p = bufs[stream];
    if (!p) DD_CHECK(cudaMalloc((void**)&p, (size_t)9 * 192 * 192 * 2));
    return p;
}

static const uint4* make_frag(const half* w, int CA, int CN, int CIN, int NB, int G, int swap, cudaStream_t stream) {
    uint4* p = frag_buffer(stream);
    int total = 9 * CA * CN / 8;
    frag_k<<<ceil_div(total, 256), 256, 0, stream>>>(w, p, CA, CN, CIN, NB, G / 16, swap, total);
    return p;
}

template <class F> static void allow_smem(F* f, int bytes) {
    if (bytes > 48 * 1024) DD_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

template <int CI, int CO, int S, int MB, int WM, int G = CI>
static void run_conv(const half* x, half* y, const half* w, const float* bias, const half* add, const half* mask, const uint8_t* mbits, uint8_t* xbits,
                     int relu, int swap, int N, int H, int W,                     cudaStream_t stream) {
    constexpr int NB = CO % 32 ? 2 : 4, WN = CO / (NB * 8), TH = MB * WM;
    constexpr int SM = (S * (TH - 1) + 3) * (S * 15 + 3) * (G < CI ? 2 * G : CI) * 2;
    const uint4* frag = make_frag(w, CI, CO, swap ? CO : CI, NB, G, swap, stream);
    const int OH = ceil_div(H, S), OW = ceil_div(W, S);
    auto* k = conv_k<CI, CO, S, MB, WM, NB, G>;
    allow_smem(k, SM);
    k<<<dim3(ceil_div(OW, 16), ceil_div(OH, TH), N), 32 * WM * WN, SM, stream>>>(x, y, frag, bias, add, mask, mbits, xbits, relu, H, W, OH, OW);
}

template <int CI, int CO, int MB, int WM>
static void run_back2(const half* g, half* dx, const half* w, const half* mask, const uint8_t* mbits, const half* add, int N, int H, int W, cudaStream_t stream) {
    constexpr int NB = CO % 32 ? 2 : 4, WN = CO / (NB * 8), TH = MB * WM;
    constexpr int SM = (TH + 1) * 17 * CI * 2;
    const uint4* frag = make_frag(w, CI, CO, CO, NB, CI, 1, stream);
    const int GH = ceil_div(H, 2), GW = ceil_div(W, 2);
    auto* k = back2_k<CI, CO, MB, WM, NB>;
    allow_smem(k, SM);
    k<<<dim3(ceil_div(GW, 16), ceil_div(GH, TH), N), 32 * WM * WN, SM, stream>>>(g, dx, frag, mask, mbits, add, H, W, GH, GW);
}

// Tile shapes. Stride-1 convs keep the channel count: X(C, MB, WM, G of the forward kernel, MB, WM, G of the backward kernel).
// Stride-2 convs go from CIN to COUT: X(CIN, COUT, MB, WM, G of the forward kernel, MB, WM of the backward kernel).
#define STRIDE1(X) X(16, 2, 4, 16, 2, 4, 16) X(32, 2, 4, 32, 2, 4, 32) X(48, 4, 2, 48, 4, 2, 48) X(64, 4, 2, 64, 4, 2, 64) X(96, 3, 2, 32, 3, 2, 32) X(112, 3, 2, 112, 3, 2, 112) X(128, 3, 2, 32, 3, 2, 32)
#define STRIDE2(X)                                                                                                                              \
    X(16, 16, 2, 4, 16, 2, 2) X(16, 32, 2, 4, 16, 2, 2) X(16, 48, 2, 4, 16, 2, 2) X(16, 64, 2, 2, 16, 2, 2)                                     \
    X(32, 32, 2, 2, 16, 2, 2) X(32, 48, 2, 2, 16, 2, 2) X(32, 64, 2, 2, 16, 2, 2) X(32, 96, 2, 2, 16, 2, 2)                                     \
    X(48, 64, 3, 2, 16, 4, 1) X(48, 96, 3, 2, 16, 4, 1) X(48, 128, 3, 2, 16, 4, 1)                                                              \
    X(64, 64, 3, 2, 16, 2, 2) X(64, 96, 3, 2, 16, 2, 2) X(64, 112, 3, 2, 16, 2, 2) X(64, 128, 3, 2, 16, 2, 2) X(96, 96, 3, 2, 16, 2, 2) X(96, 128, 3, 2, 16, 2, 2)

static void forward(const half* x, half* y, const half* w, const float* bias, const half* add, int relu, uint8_t* xbits, int N, int H, int W, int Cin, int Cout,
                    int stride, cudaStream_t stream) {
    std::lock_guard<std::mutex> pair(enqueue_pair);
#define X(C, MB, WM, G, MB2, WM2, G2) \
    if (stride == 1 && Cin == C && Cout == C) return run_conv<C, C, 1, MB, WM, G>(x, y, w, bias, add, nullptr, nullptr, xbits, relu, 0, N, H, W, stream);
    STRIDE1(X)
#undef X
#define X(A, B, MB, WM, G, MB2, WM2) \
    if (stride == 2 && Cin == A && Cout == B) return run_conv<A, B, 2, MB, WM, G>(x, y, w, bias, add, nullptr, nullptr, xbits, relu, 0, N, H, W, stream);
    STRIDE2(X)
#undef X
    std::fprintf(stderr, "dd_conv_fwd: no kernel for %d -> %d channels, stride %d\n", Cin, Cout, stride);
}

static void backward(const half* g, half* dx, const half* w, const half* mask, const uint8_t* mbits, const half* add, int N, int H, int W, int Cin, int Cout,
                     int stride, cudaStream_t stream) {
    std::lock_guard<std::mutex> pair(enqueue_pair);
#define X(C, MB, WM, G, MB2, WM2, G2) \
    if (stride == 1 && Cin == C && Cout == C) return run_conv<C, C, 1, MB2, WM2, G2>(g, dx, w, nullptr, add, mask, mbits, nullptr, 0, 1, N, H, W, stream);
    STRIDE1(X)
#undef X
#define X(A, B, MB, WM, G, MB2, WM2) \
    if (stride == 2 && Cin == A && Cout == B) return run_back2<B, A, MB2, WM2>(g, dx, w, mask, mbits, add, N, H, W, stream);
    STRIDE2(X)
#undef X
    std::fprintf(stderr, "dd_conv_bwd: no kernel for %d -> %d channels, stride %d\n", Cin, Cout, stride);
}

// y = act(conv(x) + bias + add); bias and add may be null
DD_API void dd_conv_fwd(const half* x, half* y, const half* w, const float* bias, const half* add, int relu, int N, int H, int W, int Cin, int Cout, int stride,
                        cudaStream_t stream) {
    forward(x, y, w, bias, add, relu, nullptr, N, H, W, Cin, Cout, stride, stream);
}

// dx = (conv^T(g) + add) * (mask > 0); H, W: size of dx; mask and add may be null
DD_API void dd_conv_bwd(const half* g, half* dx, const half* w, const half* mask, const half* add, int N, int H, int W, int Cin, int Cout, int stride,
                        cudaStream_t stream) {
    backward(g, dx, w, mask, nullptr, add, N, H, W, Cin, Cout, stride, stream);
}

// The same pair with the ReLU mask as bits: the forward pass also writes xbits [N][H][W][Cin/8], bit c%8 of byte c/8 = (x[..., c] > 0), which is the mask
// that the backward pass of the same layer needs (x is a ReLU output). xbits may be null in both.
DD_API void dd_conv_fwd_bits(const half* x, half* y, const half* w, const float* bias, const half* add, int relu, uint8_t* xbits, int N, int H, int W, int Cin,
                             int Cout, int stride, cudaStream_t stream) {
    forward(x, y, w, bias, add, relu, xbits, N, H, W, Cin, Cout, stride, stream);
}
DD_API void dd_conv_bwd_bits(const half* g, half* dx, const half* w, const uint8_t* xbits, const half* add, int N, int H, int W, int Cin, int Cout, int stride,
                             cudaStream_t stream) {
    backward(g, dx, w, nullptr, xbits, add, N, H, W, Cin, Cout, stride, stream);
}
