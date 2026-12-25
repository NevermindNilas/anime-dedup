// Weight gradients of the 3x3 convolutions, and the first convolution (forward + weight gradient) that reads the frame pool.
//
// dw = G^T * patches(X) is one GEMM whose long dimension K runs over all output pixels. Every image is cut into vertical
// strips of TW output columns; all strips laid end to end form one tall virtual image, and each block walks down an equal
// share of it. A block keeps a ring of x rows in shared memory, so an x row is read once per strip whatever the kernel
// height, and the 9 shifted copies of x that the patches consist of are only 9 different ldmatrix addresses.
// Partial sums stay in registers (fp32) and are written once per block; a small second kernel adds them up in a fixed order.
#include "common.cuh"

namespace {

#define DD_INL __device__ __forceinline__

// ---------------------------------------------------------------- tensor core primitives
DD_INL void mma16816(float *c, const uint32_t *a, const uint32_t *b)          // C[16x8] += A[16x16] * B[16x8]
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DD_INL float lo(uint32_t v) { return __low2float(*(__half2 *)&v); }
DD_INL float hi(uint32_t v) { return __high2float(*(__half2 *)&v); }
DD_INL void ldm4t(uint32_t *r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16.trans {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DD_INL void ldm4(uint32_t *r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DD_INL void ldm2t(uint32_t *r, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16.trans {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DD_INL uint32_t saddr(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DD_INL void cp16(uint32_t dst, const void *src, int bytes)                     // asynchronous 16-byte copy; bytes = 0 writes zeros and never touches src
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
DD_INL void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int LEFT> DD_INL void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(LEFT)); }

// Block shape: MT = output channels and CT = input channels per block, MA = groups of 16 output channels per warp,
// KS = groups of warps that share the rows of a step, S = output rows per step, BPS = blocks per SM.
template <int MT_, int MA_, int CT_, int KS_, int S_, int BPS_> struct Cfg {
    static constexpr int MT = MT_, MA = MA_, CT = CT_, KS = KS_, S = S_, BPS = BPS_;
    static constexpr int MG = MT / (16 * MA), CG = CT / 8, WARPS = MG * CG * KS, THREADS = 32 * WARPS;
};


template <class C, int STR, int TW> struct Geo {
    static constexpr int PX = STR * TW + (STR == 1 ? 2 : 1);                  // x pixels per strip row
    static constexpr int XR = STR * C::S, R = 4 * XR;                         // x rows per step; ring: two steps in use, one being loaded, one spare
    static constexpr int XROW = PX * C::CT * 2, GSTEP = C::S * TW * C::MT * 2; // bytes
    static constexpr int XS = (R + 1) * XROW, SM_LOOP = XS + 2 * GSTEP;
    static constexpr int SM_SUM = C::KS / 2 * (C::WARPS / C::KS) * 32 * C::MA * 38 * 4;
    static constexpr int SMEM = SM_LOOP > SM_SUM ? SM_LOOP : SM_SUM;
    static constexpr int KSTEPS = C::S * TW / 16;
    static constexpr int UX = XR * PX * C::CG, UG = C::S * TW * C::MT / 8;    // 16-byte copies per step
    static constexpr int NX = (UX + C::THREADS - 1) / C::THREADS, NG = (UG + C::THREADS - 1) / C::THREADS;
    static_assert(C::S * TW % 16 == 0 && KSTEPS % C::KS == 0 && (R & (R - 1)) == 0, "step shape");
};

// Adds the partial sums of the G warp groups of a block into group 0, pairwise through shared memory (buf: G/2 * WPG * 32 * F floats).
template <int G, int WPG, int F> DD_INL void sum_groups(float *v, float *buf, int wid, int lane)
{
    const int gr = wid / WPG, w = wid % WPG;
#pragma unroll
    for (int h = G / 2; h > 0; h >>= 1) {
        __syncthreads();
        if (gr >= h && gr < 2 * h)
#pragma unroll
            for (int i = 0; i < F; i++) buf[(((gr - h) * WPG + w) * F + i) * 32 + lane] = v[i];
        __syncthreads();
        if (gr < h)
#pragma unroll
            for (int i = 0; i < F; i++) v[i] += buf[((gr * WPG + w) * F + i) * 32 + lane];
    }
}

// Shared memory has 32 banks of 4 bytes, and an ldmatrix row is 16 bytes: the rows of one instruction must lie 16 bytes apart
// or they queue for the same banks. So a ring row is stored as [group of 8 channels][column], and for stride 2 all even
// columns come before the odd ones (a tap dx reads every second column).
template <int STR, int TW> DD_INL int col_slot(int px) { return STR == 1 ? px : (px & 1) ? TW + 1 + (px >> 1) : px >> 1; }

struct Pos { int n, xs, y; };                                                 // image, strip, first output row of a step

template <class C, int STR, int TW>
__global__ __launch_bounds__(C::THREADS, C::BPS) void wgrad_k(const __half *__restrict__ x, const __half *__restrict__ g,
        float *__restrict__ part, int N, int H, int W, int Cin, int Cout, int SX, int steps, int PB, int TC)
{
    using D = Geo<C, STR, TW>;
    constexpr int MT = C::MT, MA = C::MA, CT = C::CT, KS = C::KS, S = C::S, MG = C::MG, CG = C::CG, THREADS = C::THREADS;
    constexpr int PX = D::PX, XR = D::XR, R = D::R, XROW = D::XROW, NU = D::NX + D::NG;
    constexpr int KT = D::KSTEPS / KS, UPK = KT > 2 ? (NU + KT / 2 - 1) / (KT / 2) : NU;   // copies per k-step
    extern __shared__ __align__(16) char sm_[];                               // [R rows of x][one zero row][2 steps of g]
    const uint32_t xsm = saddr(sm_), gsm = xsm + D::XS;

    const int Ho = (H + STR - 1) / STR, Wo = (W + STR - 1) / STR, SS = (Ho + S - 1) / S;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int tile = blockIdx.x % TC, pb = blockIdx.x / TC;
    const int mt = (tile / (Cin / CT)) * MT, ct = (tile % (Cin / CT)) * CT;
    const int s0 = (int)((long long)steps * pb / PB), s1 = (int)((long long)steps * (pb + 1) / PB);
    const int cg = wid % CG, mg = (wid / CG) % MG, ks = wid / (CG * MG);

    float sum[MA * 38];                                                       // per 16 output channels: 9 taps x 4, bias x 2
    float (*acc)[9][4] = (float (*)[9][4])sum, (*accb)[2] = (float (*)[2])(sum + MA * 36);
#pragma unroll
    for (int m = 0; m < MA; m++) {
#pragma unroll
        for (int o = 0; o < 36; o++) acc[m][o / 4][o % 4] = 0.f;
        accb[m][0] = accb[m][1] = 0.f;
    }

    auto next = [&](Pos p) {
        p.y += S;
        if (p.y >= Ho) { p.y = 0; if (++p.xs == SX) p.xs = 0, p.n++; }
        return p;
    };
    auto xbase = [&](Pos p) { return (const char *)x + ((size_t)((p.n * H + STR * p.y)) * W + STR * TW * p.xs) * (Cin * 2); };
    auto copy_x = [&](Pos p, const char *base, int row, int px, int c8, uint32_t dst) {
        const int xx = STR * TW * p.xs + px - 1;
        const bool ok = p.n < N && STR * p.y + row < H && (unsigned)xx < (unsigned)W;
        cp16(dst + (c8 * PX + col_slot<STR, TW>(px)) * 16, base + ((row * W + px - 1) * Cin + ct + c8 * 8) * 2, ok ? 16 : 0);
    };
    // Copy u (of NX + NG) of this thread for step st at p. For stride 1 the ring runs one row ahead (a step needs the row below
    // it): its last row is the first row of the next step, at q.
    auto load = [&](Pos p, Pos q, int st, int u) {
        const int i = tid + (u < D::NX ? u : u - D::NX) * THREADS;
        if (u < D::NX) {
            const int c8 = i % CG, px = i / CG % PX, j = i / (CG * PX);
            if (u == D::NX - 1 && i >= D::UX) return;
            const bool ahead = STR == 1 && j == XR - 1;
            const Pos f = ahead ? q : p;
            copy_x(f, xbase(f), STR == 1 ? (ahead ? 0 : j + 1) : j, px, c8, xsm + ((st & 3) * XR + j) * XROW);
        } else {
            const int m8 = i % (MT / 8), k = i / (MT / 8), row = p.y + k / TW, col = TW * p.xs + k % TW;
            if (u == D::NX + D::NG - 1 && i >= D::UG) return;
            const bool ok = p.n < N && row < Ho && col < Wo;
            cp16(gsm + (st & 1) * D::GSTEP + (m8 * S * TW + k) * 16, g + (((size_t)(p.n * Ho + row)) * Wo + col) * Cout + mt + m8 * 8, ok ? 16 : 0);
        }
    };

    if (s0 < s1) {
        Pos p;
        { const int s = s0 / SS; p = {s / SX, s % SX, (s0 - s * SS) * S}; }
        Pos q = next(p);
        for (int i = tid; i < XROW / 4; i += THREADS) ((uint32_t *)(sm_ + R * XROW))[i] = 0;
        {                                                                     // rows above the first step: the end of the previous ring slot
            constexpr int HR = STR == 1 ? 2 : 1;
            const char *bp = xbase(p);
            for (int i = tid; i < HR * PX * CG; i += THREADS) {
                const int c8 = i % CG, px = i / CG % PX, j = i / (CG * PX), row = j - 1;
                if (p.y + row < 0) continue;
                copy_x(p, bp, row, px, c8, xsm + (((s0 - 1) & 3) * XR + XR - HR + j) * XROW);
            }
        }
#pragma unroll
        for (int u = 0; u < NU; u++) load(p, q, s0, u);
        for (int st = s0; st < s1; st++) {
            const Pos q2 = next(q);
            cp_commit();
            cp_wait<0>();
            __syncthreads();                                                  // step st is in place, and nobody needs step st - 2 any more
            const uint32_t gst = gsm + (st & 1) * D::GSTEP;
#pragma unroll
            for (int t0 = 0; t0 < D::KSTEPS; t0 += KS) {
                if (st + 1 < s1)                                              // the copies for the next step, spread over the first k-steps
#pragma unroll
                    for (int u = t0 / KS * UPK; u < NU && u < (t0 / KS + 1) * UPK; u++) load(q, q2, st + 1, u);
                // A = g^T: matrix i of ldmatrix.x4 covers rows k = 8*(i/2).., channels 8*(i%2)..; B = x, matrix i covers k = 8*i..
                const int t = t0 + ks, ka = (lane & 7) + ((lane >> 4) << 3), ma = (lane >> 3) & 1;
                const int qb = t * 16 + (lane & 15), rb = qb / TW, cb = qb % TW;
                const uint32_t col = xsm + (cg * PX + cb) * 16;
                uint32_t a[MA][4], b[2][3][2];                                // the B fragments of the next kernel row load while this one multiplies
                auto load_b = [&](int dy) {
                    const int w = STR * rb + dy - 1;
                    const bool ok = (unsigned)(STR * p.y + w) < (unsigned)H;
                    const uint32_t row = col + (ok ? (uint32_t)(w - (STR == 1) + XR * st) & (R - 1) : R) * XROW;
#pragma unroll
                    for (int dx = 0; dx < 3; dx++) ldm2t(b[dy & 1][dx], row + col_slot<STR, TW>(dx) * 16);
                };
#pragma unroll
                for (int m = 0; m < MA; m++) ldm4t(a[m], gst + (((mg * MA + m) * 2 + ma) * (S * TW) + t * 16 + ka) * 16);
                load_b(0);
#pragma unroll
                for (int dy = 0; dy < 3; dy++) {
                    if (dy < 2) load_b(dy + 1);
#pragma unroll
                    for (int dx = 0; dx < 3; dx++)
#pragma unroll
                        for (int m = 0; m < MA; m++) mma16816(acc[m][dy * 3 + dx], a[m], b[dy & 1][dx]);
                }
                // bias gradient: the CG warps that hold the same A fragments share the additions
#pragma unroll
                for (int i = 0; i < MA * 2; i++)
                    if (i % CG == cg && ct == 0) accb[i / 2][i % 2] += (lo(a[i / 2][i % 2]) + hi(a[i / 2][i % 2])) + (lo(a[i / 2][i % 2 + 2]) + hi(a[i / 2][i % 2 + 2]));
            }
            p = q; q = q2;
        }
    }
    if (KS > 1) sum_groups<KS, MG * CG, MA * 38>(sum, (float *)sm_, wid, lane);
    if (ks) return;
    // partial sums, in the layout of the result
    const int E = Cout * 9 * Cin;
    float *out = part + (size_t)pb * (E + Cout);
    for (int m = 0; m < MA; m++)
        for (int h = 0; h < 2; h++) {
            const int co = mt + (mg * MA + m) * 16 + h * 8 + (lane >> 2);
            for (int o = 0; o < 9; o++) {
                float2 *d = (float2 *)(out + ((size_t)co * 9 + o) * Cin + ct + cg * 8 + (lane & 3) * 2);
                *d = make_float2(acc[m][o][2 * h], acc[m][o][2 * h + 1]);
            }
            if (ct == 0 && (m * 2 + h) % CG == cg) {
                float s = accb[m][h];
                s += __shfl_xor_sync(~0u, s, 1);
                s += __shfl_xor_sync(~0u, s, 2);
                if ((lane & 3) == 0) out[E + co] = s;
            }
        }
}

// ---------------------------------------------------------------- first convolution, reading the frame pool
// The 9 input channels are computed when a pixel enters shared memory. An output pixel's 3 x 9 inputs of one row are kept
// together, padded to 32 halves, so the 81 taps are 12 blocks of 8 columns (instead of 18 with 16 channels per pixel).
template <int COUT_, int S_, int TW_, int BPS_> struct StemCfg {
    static constexpr int COUT = COUT_, S = S_, BPS = BPS_, TW = TW_, WARPS = 8, THREADS = 256;
    static constexpr int ROW = TW * 64, XR = 2 * S;                           // bytes per row [group of 8 inputs][output column]; input rows per step
    static constexpr int NC = XR * TW / THREADS, KT = S * TW / 16 / WARPS;    // cells per thread and step, runs of 16 output pixels per warp and step
    static constexpr int HALO = 2 * XR * ROW, ZERO = HALO + 3 * ROW, G = ZERO + ROW;   // [2 steps of rows][last rows of 3 steps][zero row][g or output]
    static constexpr int GSTEP = S * TW * COUT * 2, UG = GSTEP / 16, NG = (UG + THREADS - 1) / THREADS;
    static constexpr int SM_FWD = G + WARPS * 16 * COUT * 2, SM_LOOP = G + 2 * GSTEP;
    static constexpr int F = COUT / 16 * 50, SM_SUM = WARPS / 2 * 32 * F * 4, SM_GRAD = SM_LOOP > SM_SUM ? SM_LOOP : SM_SUM;
    static_assert(TW % 16 == 0 && S * TW / 16 % WARPS == 0 && XR * TW % THREADS == 0, "step shape");
};

DD_INL uint32_t pack2(float a, float b)
{
    const __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t *)&h;
}
// 3 pixels of both frames -> 27 halves (dx, channel) + 5 zeros, written as 4 x 16 bytes, PITCH apart. The gradient kernel keeps the
// integers A, B - A, |B - A| (exact in fp16) and scales its sums at the end; the forward kernel needs the scaled values.
template <bool RAW, int PITCH> DD_INL void put_cell(char *dst, const uint32_t *pa, const uint32_t *pb)
{
    float v[32];
#pragma unroll
    for (int dx = 0; dx < 3; dx++)
#pragma unroll
        for (int c = 0; c < 3; c++) {
            const int a = (pa[dx] >> (8 * c)) & 255, b = (pb[dx] >> (8 * c)) & 255;
            const float d = (float)(b - a) * (RAW ? 1.f : 8.f / 255.f);
            v[dx * 9 + c] = (float)a * (RAW ? 1.f : 1.f / 255.f), v[dx * 9 + 3 + c] = d, v[dx * 9 + 6 + c] = fabsf(d);
        }
#pragma unroll
    for (int i = 27; i < 32; i++) v[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++)
        *(uint4 *)(dst + i * PITCH) = make_uint4(pack2(v[8 * i], v[8 * i + 1]), pack2(v[8 * i + 2], v[8 * i + 3]), pack2(v[8 * i + 4], v[8 * i + 5]), pack2(v[8 * i + 6], v[8 * i + 7]));
}

// GRAD = false: y = relu(conv(x) + bias), gw = weights.  GRAD = true: gw = g, partial sums into part.
template <class C, bool GRAD>
__global__ __launch_bounds__(C::THREADS, C::BPS) void stem_k(const uint32_t *__restrict__ pool, const int *__restrict__ desc, const __half *__restrict__ gw,
        const float *__restrict__ bias, __half *__restrict__ y, float *__restrict__ part, int N, int H, int W, int SX, int steps, int PB)
{
    constexpr int S = C::S, TW = C::TW, COUT = C::COUT, MA = COUT / 16, NB = COUT / 8;
    extern __shared__ __align__(16) char sm_[];
    const uint32_t sm = saddr(sm_);
    const int Ho = (H + 1) / 2, Wo = (W + 1) / 2, SS = (Ho + S - 1) / S;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, pb = blockIdx.x;
    const int s0 = (int)((long long)steps * pb / PB), s1 = (int)((long long)steps * (pb + 1) / PB);
    const int gid = lane >> 2, qid = lane & 3;

    float sum[GRAD ? MA * 50 : 1];                                            // gradient: per 16 output channels 12 column blocks x 4, bias x 2
    uint32_t wf[GRAD ? 1 : 6][NB][2];                                         // forward: the weights stay in registers, as B fragments
    float bi[NB][2];
    if (GRAD) {
#pragma unroll
        for (int i = 0; i < (GRAD ? MA * 50 : 1); i++) sum[i] = 0.f;
    } else {
#pragma unroll
        for (int n = 0; n < NB; n++) {
            bi[n][0] = bias[n * 8 + qid * 2], bi[n][1] = bias[n * 8 + qid * 2 + 1];
#pragma unroll
            for (int kk = 0; kk < (GRAD ? 1 : 6); kk++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k = (kk & 1) * 16 + h * 8 + qid * 2;
                    const __half *w = gw + (n * 8 + gid) * 81 + (kk >> 1) * 27 + k;
                    __half2 v = {};
                    if (k < 27) v.x = w[0];
                    if (k + 1 < 27) v.y = w[1];
                    wf[kk][n][h] = *(uint32_t *)&v;
                }
        }
    }
    auto next = [&](Pos p) {
        p.y += S;
        if (p.y >= Ho) { p.y = 0; if (++p.xs == SX) p.xs = 0, p.n++; }
        return p;
    };
    auto fetch = [&](Pos p, int row, int xo, uint32_t *pa, uint32_t *pc) {    // pixels (row, 2 xo - 1 .. 2 xo + 1) of both frames, 0 outside
        const int yi = 2 * p.y + row;
        const bool ok = p.n < N && yi >= 0 && yi < H;
        int sa = 0, sb = 0, fl = 0;
        if (ok) {
            const int4 d = *(const int4 *)(desc + p.n * 8);
            fl = d.w, sa = fl & 4 ? d.y : d.x, sb = fl & 4 ? d.x : d.y;
        }
        const size_t r = (size_t)(fl & 2 ? H - 1 - yi : yi) * W, fs = (size_t)H * W;
        const uint32_t *ra = pool + sa * fs + r, *rb = pool + sb * fs + r;
#pragma unroll
        for (int dx = 0; dx < 3; dx++) {
            const int xi = 2 * (TW * p.xs + xo) + dx - 1, xf = fl & 1 ? W - 1 - xi : xi;
            const bool in = ok && (unsigned)xi < (unsigned)W;
            pa[dx] = in ? ra[xf] : 0u, pc[dx] = in ? rb[xf] : 0u;
        }
    };
    auto load_g = [&](Pos p, int st) {
#pragma unroll
        for (int u = 0; u < C::NG; u++) {
            const int i = tid + u * C::THREADS, m8 = i % NB, q = i / NB, row = p.y + q / TW, xo = TW * p.xs + q % TW;   // stored [m8][q]
            if (i >= C::UG) break;
            const bool ok = p.n < N && row < Ho && xo < Wo;
            cp16(sm + C::G + (st & 1) * C::GSTEP + (m8 * S * TW + q) * 16, ok ? gw + (((size_t)p.n * Ho + row) * Wo + xo) * COUT + m8 * 8 : gw, ok ? 16 : 0);
        }
    };

    if (s0 < s1) {
        Pos p;
        { const int s = s0 / SS; p = {s / SX, s % SX, (s0 - s * SS) * S}; }
        uint32_t ra[C::NC][3], rb[C::NC][3];
        for (int i = tid; i < C::ROW / 4; i += C::THREADS) ((uint32_t *)(sm_ + C::ZERO))[i] = 0;
        if (tid < TW && p.y > 0) {
            fetch(p, -1, tid, ra[0], rb[0]);
            put_cell<GRAD, TW * 16>(sm_ + C::HALO + (s0 + 2) % 3 * C::ROW + tid * 16, ra[0], rb[0]);
        }
#pragma unroll
        for (int u = 0; u < C::NC; u++) fetch(p, tid / TW + u * (C::THREADS / TW), tid % TW, ra[u], rb[u]);
        if (GRAD) load_g(p, s0);
        for (int st = s0; st < s1; st++) {
#pragma unroll
            for (int u = 0; u < C::NC; u++) {                                 // the pixels fetched during the previous step
                const int row = tid / TW + u * (C::THREADS / TW), xo = tid % TW;
                put_cell<GRAD, TW * 16>(sm_ + ((st & 1) * C::XR + row) * C::ROW + xo * 16, ra[u], rb[u]);
                if (row == C::XR - 1) put_cell<GRAD, TW * 16>(sm_ + C::HALO + st % 3 * C::ROW + xo * 16, ra[u], rb[u]);   // others may still read the row of step st - 2
            }
            const Pos q = next(p);
            if (st + 1 < s1) {
#pragma unroll
                for (int u = 0; u < C::NC; u++) fetch(q, tid / TW + u * (C::THREADS / TW), tid % TW, ra[u], rb[u]);
            }
            if (GRAD) { cp_commit(); cp_wait<0>(); }
            __syncthreads();
            if (GRAD && st + 1 < s1) load_g(q, st + 1);
#pragma unroll
            for (int kt = 0; kt < C::KT; kt++) {
                const int q16 = kt * C::WARPS + wid, r = q16 / (TW / 16), c0 = q16 % (TW / 16) * 16;   // output row and first column of this warp
                uint32_t row[3];
#pragma unroll
                for (int dy = 0; dy < 3; dy++) {
                    const int w = 2 * r + dy - 1;
                    row[dy] = sm + (w >= 0 ? ((st & 1) * C::XR + w) * C::ROW : p.y ? C::HALO + (st + 2) % 3 * C::ROW : C::ZERO);
                }
                if (GRAD) {
                    uint32_t a[MA][4], b[2];
                    const int k = (lane & 7) + ((lane >> 4) << 3), ma = (lane >> 3) & 1;
#pragma unroll
                    for (int m = 0; m < MA; m++) {
                        ldm4t(a[m], sm + C::G + (st & 1) * C::GSTEP + ((m * 2 + ma) * (S * TW) + r * TW + c0 + k) * 16);
                        float *sb = sum + MA * 48 + m * 2;
#pragma unroll
                        for (int h = 0; h < 2; h++) sb[h] += (lo(a[m][h]) + hi(a[m][h])) + (lo(a[m][h + 2]) + hi(a[m][h + 2]));
                    }
#pragma unroll
                    for (int o = 0; o < 12; o++) {
                        ldm2t(b, row[o >> 2] + ((o & 3) * TW + c0 + (lane & 15)) * 16);
#pragma unroll
                        for (int m = 0; m < MA; m++) mma16816(sum + (m * 12 + o) * 4, a[m], b);
                    }
                } else {
                    float c[NB][4];
#pragma unroll
                    for (int i = 0; i < NB * 4; i++) c[i / 4][i % 4] = bi[i / 4][i & 1];
                    const uint32_t cell = (c0 + (lane & 15) + (lane >> 4) * TW) * 16;
#pragma unroll
                    for (int kk = 0; kk < 6; kk++) {
                        uint32_t a[4];
                        ldm4(a, row[kk >> 1] + cell + (kk & 1) * 2 * TW * 16);
#pragma unroll
                        for (int n = 0; n < NB; n++) mma16816(c[n], a, wf[GRAD ? 0 : kk][n]);
                    }
                    char *buf = sm_ + C::G + wid * (16 * COUT * 2);
#pragma unroll
                    for (int n = 0; n < NB; n++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
                            *(uint32_t *)(buf + (((gid + h * 8) * COUT) + n * 8 + qid * 2) * 2) = pack2(fmaxf(c[n][2 * h], 0.f), fmaxf(c[n][2 * h + 1], 0.f));
                    __syncwarp();
#pragma unroll
                    for (int u = 0; u < MA; u++) {
                        const int i = u * 32 + lane, px = i / NB, xo = TW * p.xs + c0 + px;
                        const uint4 v = ((const uint4 *)buf)[i];
                        if (p.y + r < Ho && xo < Wo) *(uint4 *)(y + (((size_t)p.n * Ho + p.y + r) * Wo + xo) * COUT + i % NB * 8) = v;
                    }
                    __syncwarp();
                }
            }
            p = q;
        }
    }
    if (GRAD) {
        sum_groups<C::WARPS, 1, (GRAD ? MA * 50 : 1)>(sum, (float *)sm_, wid, lane);
        if (wid) return;
#pragma unroll
        for (int m = 0; m < MA; m++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int co = m * 16 + h * 8 + gid;
#pragma unroll
                for (int o = 0; o < 12; o++)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const int k = (o & 3) * 8 + qid * 2 + j;
                        if (k < 27) part[(size_t)pb * (COUT * 82) + co * 81 + (o >> 2) * 27 + k] = sum[(m * 12 + o) * 4 + 2 * h + j] * (k % 9 < 3 ? 1.f / 255.f : 8.f / 255.f);
                    }
                float s = sum[MA * 48 + m * 2 + h];
                s += __shfl_xor_sync(~0u, s, 1);
                s += __shfl_xor_sync(~0u, s, 2);
                if (qid == 0) part[(size_t)pb * (COUT * 82) + COUT * 81 + co] = s;
            }
    }
}

// Adds up the P partial results [p][E weights, C biases], always in the same order: warp w takes its share of the p, warp 0
// adds the 8 shares. Launched with the shared memory size of the kernel before it, so the SMs need no reconfiguration.
__global__ void __launch_bounds__(256) reduce_k(const float *__restrict__ part, float *__restrict__ dw, float *__restrict__ db, int P, int E, int C)
{
    extern __shared__ float4 sh[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, e = blockIdx.x * 128 + lane * 4, T = E + C;
    const int p1 = P * (w + 1) / 8;
    float s[4] = {};
    if (e < T)
        for (int p = P * w / 8; p < p1;) {
            constexpr int U = 4;
            float4 t[U];
#pragma unroll
            for (int i = 0; i < U; i++) t[i] = p + i < p1 ? *(const float4 *)(part + (size_t)(p + i) * T + e) : make_float4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < U; i++) s[0] += t[i].x, s[1] += t[i].y, s[2] += t[i].z, s[3] += t[i].w;
            p += U;
        }
    sh[w * 32 + lane] = make_float4(s[0], s[1], s[2], s[3]);
    __syncthreads();
    if (w || e >= T) return;
#pragma unroll
    for (int i = 1; i < 8; i++) {
        const float4 v = sh[i * 32 + lane];
        s[0] += v.x, s[1] += v.y, s[2] += v.z, s[3] += v.w;
    }
    *(float4 *)(e < E ? dw + e : db + (e - E)) = make_float4(s[0], s[1], s[2], s[3]);
}

// ---------------------------------------------------------------- host side
int sm_count()
{
    static int sms[16] = {};
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) return 82;
    if (!sms[d] && cudaDeviceGetAttribute(&sms[d], cudaDevAttrMultiProcessorCount, d) != cudaSuccess) sms[d] = 82;
    return sms[d];
}
constexpr int WAVES = 1;                                                      // gradient blocks per free slot on the GPU: more waves balance better but write more partial sums
constexpr int MAX_K = 16384;                                                  // longest K range of one fp32 accumulator (the tensor core truncates)

struct Plan { int SX, steps, TC, PB; };
template <class C, int STR, int TW> Plan make_plan(int N, int H, int W, int Cin, int Cout)
{
    const int Ho = ceil_div(H, STR), Wo = ceil_div(W, STR);
    Plan p;
    p.SX = ceil_div(Wo, TW);
    p.steps = N * p.SX * ceil_div(Ho, C::S);
    p.TC = (Cout / C::MT) * (Cin / C::CT);
    p.PB = WAVES * C::BPS * sm_count() / p.TC;                                 // rounded down: a few blocks more would cost a whole wave
    if (p.PB < 1) p.PB = 1;
    const int need = ceil_div(p.steps, (int)((long long)MAX_K * C::KS / (C::S * TW)));
    if (p.PB < need) p.PB *= ceil_div(need, p.PB);
    if (p.PB > p.steps) p.PB = p.steps;
    return p;
}

struct Args { const __half *x, *g; float *dw, *db; int N, H, W, Cin, Cout; float *scratch; cudaStream_t st; };

template <class C, int STR, int TW> size_t run(const Args *a, int N, int H, int W, int Cin, int Cout)
{
    const Plan p = make_plan<C, STR, TW>(N, H, W, Cin, Cout);
    const size_t E = (size_t)Cout * 9 * Cin, bytes = (E + Cout) * p.PB * sizeof(float);
    if (!a) return bytes;
    constexpr int SM = Geo<C, STR, TW>::SMEM;
    static_assert(SM <= 98304, "shared memory");
    static const cudaError_t red = cudaFuncSetAttribute(reduce_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    DD_CHECK(red);
    static const cudaError_t once = cudaFuncSetAttribute(wgrad_k<C, STR, TW>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    DD_CHECK(once);
    wgrad_k<C, STR, TW><<<p.PB * p.TC, C::THREADS, SM, a->st>>>(a->x, a->g, a->scratch, N, H, W, Cin, Cout, p.SX, p.steps, p.PB, p.TC);
    reduce_k<<<(unsigned)((E + Cout + 127) / 128), 256, SM, a->st>>>(a->scratch, a->dw, a->db, p.PB, (int)E, Cout);
    DD_CHECK(cudaPeekAtLastError());
    return bytes;
}

template <int STR> size_t dispatch(const Args *a, int N, int H, int W, int Cin, int Cout)
{
    //                     MT  MA  CT  KS S BPS
    using C64  = Cfg<64, 2, 32, 1, 2, 2>;
    using C32  = Cfg<32, 2, 32, 2, STR == 1 ? 4 : 2, 2>;
    using C32a = Cfg<32, 2, 16, 4, 4, 2>;
    using C32b = Cfg<32, 2, 48, 1, 2, 2>;
    using C48  = Cfg<48, 3, 32, 1, 2, 3>;
    using C48a = Cfg<48, 3, 16, 2, 4, 3>;
    using C48b = Cfg<48, 3, 48, 1, 2, 2>;
    using C16  = Cfg<16, 1, 16, 4, 4, 2>;
#define GO(CFG) return run<CFG, STR, 16>(a, N, H, W, Cin, Cout)
#define GOW(CFG) return run<CFG, STR, STR == 1 ? 32 : 16>(a, N, H, W, Cin, Cout)
    if (Cin % 16 || Cout % 16 || Cin <= 0 || Cout <= 0 || N <= 0 || H <= 0 || W <= 0) {
        std::fprintf(stderr, "dd_conv_wgrad: channel counts must be multiples of 16 (got %d -> %d)\n", Cin, Cout);
        return 0;
    }
    if (Cout % 32 == 0) {
        if (Cout % 64 == 0 && Cin % 32 == 0) GOW(C64);
        if (Cin % 32 == 0) GO(C32);
        if (Cin % 48 == 0) GO(C32b);
        GO(C32a);
    }
    if (Cout % 48 == 0) {
        if (Cin % 32 == 0) GO(C48);
        if (Cin % 48 == 0) GO(C48b);
        GO(C48a);
    }
    GO(C16);
#undef GO
#undef GOW
}

template <class C> Plan stem_plan(int N, int H, int W, int waves)
{
    const int Ho = ceil_div(H, 2), Wo = ceil_div(W, 2);
    Plan p;
    p.SX = ceil_div(Wo, C::TW), p.steps = N * p.SX * ceil_div(Ho, C::S), p.TC = 1;
    p.PB = waves * C::BPS * sm_count();
    const int need = ceil_div(p.steps, MAX_K / (C::KT * 16));
    if (p.PB < need) p.PB *= ceil_div(need, p.PB);
    if (p.PB > p.steps) p.PB = p.steps;
    return p;
}
struct StemArgs { const uint32_t *pool; const int *desc; const __half *gw; const float *bias; __half *y; float *dw, *db, *scratch; cudaStream_t st; };

template <class C, bool GRAD> size_t stem_run(const StemArgs *a, int N, int H, int W)
{
    const Plan p = stem_plan<C>(N, H, W, GRAD ? WAVES : 4);
    constexpr int E = C::COUT * 81, SM = GRAD ? C::SM_GRAD : C::SM_FWD;
    static_assert(SM <= 98304, "shared memory");
    const size_t bytes = (size_t)(E + C::COUT) * p.PB * sizeof(float);
    if (!a) return bytes;
    static const cudaError_t red = cudaFuncSetAttribute(reduce_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    DD_CHECK(red);
    static const cudaError_t once = cudaFuncSetAttribute(stem_k<C, GRAD>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    DD_CHECK(once);
    stem_k<C, GRAD><<<p.PB, C::THREADS, SM, a->st>>>(a->pool, a->desc, a->gw, a->bias, a->y, a->scratch, N, H, W, p.SX, p.steps, p.PB);
    if (GRAD) reduce_k<<<(E + C::COUT + 127) / 128, 256, SM, a->st>>>(a->scratch, a->dw, a->db, p.PB, E, C::COUT);
    DD_CHECK(cudaPeekAtLastError());
    return bytes;
}
template <bool GRAD> size_t stem_dispatch(const StemArgs *a, int N, int H, int W, int Cout)
{
    switch (N > 0 && H > 0 && W > 0 ? Cout : 0) {
    case 16: return stem_run<StemCfg<16, 4, 32, 2>, GRAD>(a, N, H, W);
    case 32: return stem_run<StemCfg<32, 4, 32, 1>, GRAD>(a, N, H, W);
    case 48: return stem_run<StemCfg<48, 4, 32, 1>, GRAD>(a, N, H, W);
    }
    std::fprintf(stderr, "dd_stem: Cout must be 16, 32 or 48 (got %d)\n", Cout);
    return 0;
}

} // namespace

DD_API size_t dd_wgrad_scratch(int N, int H, int W, int Cin, int Cout, int stride)
{
    if (Cin == 9) return stem_dispatch<true>(nullptr, N, H, W, Cout);         // scratch of dd_stem_wgrad
    return stride == 1 ? dispatch<1>(nullptr, N, H, W, Cin, Cout) : dispatch<2>(nullptr, N, H, W, Cin, Cout);
}

DD_API void dd_conv_wgrad(const void *x, const void *g, float *dw, float *db, int N, int H, int W, int Cin, int Cout, int stride,
                          void *scratch, cudaStream_t st)
{
    const Args a = {(const __half *)x, (const __half *)g, dw, db, N, H, W, Cin, Cout, (float *)scratch, st};
    if (stride == 1) dispatch<1>(&a, N, H, W, Cin, Cout); else dispatch<2>(&a, N, H, W, Cin, Cout);
}

DD_API void dd_stem_fwd(const void *pool, const int *desc, void *y, const void *w, const float *bias, int N, int H, int W, int Cout, cudaStream_t st)
{
    const StemArgs a = {(const uint32_t *)pool, desc, (const __half *)w, bias, (__half *)y, nullptr, nullptr, nullptr, st};
    stem_dispatch<false>(&a, N, H, W, Cout);
}

DD_API void dd_stem_wgrad(const void *pool, const int *desc, const void *g, float *dw, float *db, int N, int H, int W, int Cout, void *scratch, cudaStream_t st)
{
    const StemArgs a = {(const uint32_t *)pool, desc, (const __half *)g, nullptr, nullptr, dw, db, (float *)scratch, st};
    stem_dispatch<true>(&a, N, H, W, Cout);
}
