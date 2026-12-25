// Everything of a DedupNet v3 training step that is not a 3x3 convolution:
//   dd_head_step   last feature map -> frame logit, both balanced BCE losses, gradient of the feature map and of all head parameters
//   dd_ws_fwd/bwd  scaled weight standardization of all convolutions in one launch
//   dd_optim       global-norm clipping, AdamW with decoupled decay, EMA, loss scaling, skipping of non-finite steps
//
// The arithmetic is fp32, activations are fp16 NHWC. Every gradient (activations and parameters) carries the loss scale;
// dd_optim removes it. Nothing here waits for the host: loss scale, step counter and metrics live in device memory (State).
#include "common.cuh"

namespace {

constexpr float T_LO = 0.35f, T_HI = 2.5f;                // change strength: < T_LO duplicate, > T_HI changed, between: no loss
constexpr float GAMMA = 1.7139588594436646f, WS_EPS = 1e-8f;
constexpr int MAXC = 128, CPB = 64, CPW = 16;             // channels per warp access, cells per block, cells per warp

struct State {                                            // mirrored in dedup/engine.py
    float scale; int t, good, skipped, steps;             // loss scale, optimizer steps, good steps since the last scale change, skipped, all
    float norm, mult, bc1, bc2, ema_d; int bad;
    float loss, loss_f, loss_c, n_pos, n_neg, c_pos, c_neg;
    float keep, dup;                                      // fraction of changed / duplicate frames decided correctly
};
static_assert(sizeof(State) == 80, "State layout");

__device__ __forceinline__ void ld4(const __half* p, float v[4]) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    float2 a = __half22float2(*reinterpret_cast<__half2*>(&u.x)), b = __half22float2(*reinterpret_cast<__half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}
__device__ __forceinline__ void st4(__half* p, const float v[4]) {
    __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    uint2 u; u.x = *reinterpret_cast<unsigned*>(&a); u.y = *reinterpret_cast<unsigned*>(&b);
    *reinterpret_cast<uint2*>(p) = u;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float softplus(float x) { return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))); }

struct Dims { int N, gh, gw, cells, C, Hd, PB, mask; float cell_w; };
struct Par { const float *ctx_w, *ctx_b, *cell_w, *cell_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b; };
struct Grd { float *ctx_w, *ctx_b, *cell_w, *cell_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b; };
struct Scr {                                              // [N][PB][C] block partials, [N][C] per-frame vectors
    float *part, *part2, *ps, *m, *ctx, *fmax, *g, *h, *fs, *dfm, *dm, *dh, *dlogit, *dcs, *dctx, *dcw, *dcell, *one;
};
enum { PS_LP, PS_LN, PS_NP, PS_NN, PS_MAX, PS_CNT, PS_SUM, PS_LAB, PS_K };                      // per block
enum { FS_LP, FS_LN, FS_NP, FS_NN, FS_CMAX, FS_CCNT, FS_Y, FS_LOGIT, FS_K };                    // per frame
enum { DC_MAX, DC_MEAN, DC_SUM, DC_K };

Dims dims(int N, int gh, int gw, int C, int Hd, float cell_w, int mask) {
    return {N, gh, gw, gh * gw, C, Hd, ceil_div(gh * gw, CPB), mask, cell_w};
}
size_t layout(const Dims& d, char* base, Scr* s) {
    size_t o = 0;
    auto take = [&](size_t n) { float* p = reinterpret_cast<float*>(base + o); o += (n * 4 + 255) / 256 * 256; return p; };
    size_t N = d.N, C = d.C, PB = d.PB;
    Scr t;
    t.part = take(N * PB * C); t.part2 = take(N * PB * C); t.ps = take(N * PB * PS_K);
    t.m = take(N * C); t.ctx = take(N * C); t.fmax = take(N * C);
    t.g = take(N * (2 * C + 2)); t.h = take(N * d.Hd); t.fs = take(N * FS_K);
    t.dfm = take(N * C); t.dm = take(N * C); t.dh = take(N * d.Hd); t.dlogit = take(N); t.dcs = take(N * DC_K);
    t.dctx = take(N * C); t.dcw = take(N * C); t.dcell = take(N * d.cells);
    if (s) *s = t;
    return o;
}

// Common shape of the kernels over the feature map: a block of 128 threads owns 64 cells of one frame, each warp 16 of them,
// each lane 4 channels. Partial results per channel are combined over the 4 warps and written as [N][PB][C].
__device__ __forceinline__ int warp_cells(const Dims& d, int pb, int warp, int& first) {
    first = pb * CPB + warp * CPW;
    int n = d.cells - first;
    return n < CPW ? n : CPW;                             // may be <= 0
}

__global__ void k_mean(const __half* f, float* part, Dims d) {
    __shared__ float sh[4][MAXC];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = blockIdx.x / d.PB, pb = blockIdx.x % d.PB, first;
    int cnt = warp_cells(d, pb, warp, first);
    float s[4] = {0, 0, 0, 0}, v[4];
    if (lane * 4 < d.C) {
        const __half* p = f + (size_t(n) * d.cells + first) * d.C + lane * 4;
        for (int i = 0; i < cnt; i++, p += d.C) { ld4(p, v); for (int k = 0; k < 4; k++) s[k] += v[k]; }
    }
    for (int k = 0; k < 4; k++) sh[warp][lane * 4 + k] = s[k];
    __syncthreads();
    if (tid < d.C) part[(size_t(n) * d.PB + pb) * d.C + tid] = sh[0][tid] + sh[1][tid] + sh[2][tid] + sh[3][tid];
}

// w[rows][cols] * x for a block of 128 threads; x[i / 128] is held by thread i % 128, so a row is read as whole cache lines.
// The four warps leave their shares in out[warp][row].
__device__ __forceinline__ void mat_vec(const float* w, int rows, int cols, const float* x, float (*out)[MAXC]) {
    int t = threadIdx.x;
    for (int r = 0; r < rows; r += 8) {                   // eight rows at a time: their loads and shuffles overlap
        float s[8];
#pragma unroll
        for (int q = 0; q < 8; q++) s[q] = 0;
        for (int i = t, k = 0; i < cols; i += 128, k++)
#pragma unroll
            for (int q = 0; q < 8; q++) s[q] += w[min(r + q, rows - 1) * cols + i] * x[k];
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int q = 0; q < 8; q++) s[q] += __shfl_xor_sync(0xffffffffu, s[q], o);
        if ((t & 31) == 0)
            for (int q = 0; q < 8 && r + q < rows; q++) out[t >> 5][r + q] = s[q];
    }
}

// frame mean and its linear map, which shifts every cell
__global__ void k_ctx(const float* part, float* m, float* ctx, Par p, Dims d) {
    __shared__ float sr[4][MAXC];
    int c = threadIdx.x, n = blockIdx.x;
    float mc = 0;
    if (c < d.C) {
        float s = 0;
#pragma unroll 8
        for (int b = 0; b < d.PB; b++) s += part[(size_t(n) * d.PB + b) * d.C + c];
        mc = s / d.cells;
        m[n * d.C + c] = mc;
    }
    if (!p.ctx_w) return;
    mat_vec(p.ctx_w, d.C, d.C, &mc, sr);
    __syncthreads();
    if (c < d.C) ctx[n * d.C + c] = p.ctx_b[c] + sr[0][c] + sr[1][c] + sr[2][c] + sr[3][c];
}

__global__ void k_cells(const __half* f, const float* ctx, const __half* labels, const int* desc, float* pmax, float* pcnt, float* ps, float* cells, Par p, Dims d) {
    __shared__ float sh[4][MAXC], shn[4][MAXC], lg[CPB], red[2][PS_K];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = blockIdx.x / d.PB, pb = blockIdx.x % d.PB, first;
    int cnt = warp_cells(d, pb, warp, first);
    bool on = lane * 4 < d.C;
    float add[4] = {0, 0, 0, 0}, w[4] = {0, 0, 0, 0}, mx[4], num[4], v[4];
    for (int k = 0; k < 4; k++) { mx[k] = -INFINITY; num[k] = 0; }
    if (on) for (int k = 0; k < 4; k++) { w[k] = p.cell_w[lane * 4 + k]; if (p.ctx_w) add[k] = ctx[n * d.C + lane * 4 + k]; }
    const __half* q = f + (size_t(n) * d.cells + first) * d.C + lane * 4;
    for (int i = 0; i < cnt; i++, q += d.C) {
        float s = 0;
        if (on) {
            ld4(q, v);
            for (int k = 0; k < 4; k++) {
                float a = p.ctx_w ? fmaxf(v[k] + add[k], 0.f) : v[k];
                num[k] = a > mx[k] ? 1.f : a == mx[k] ? num[k] + 1.f : num[k];
                mx[k] = fmaxf(mx[k], a);
                s += a * w[k];
            }
        }
        s = warp_sum(s);
        if (lane == 0) lg[warp * CPW + i] = s + *p.cell_b;
    }
    for (int k = 0; k < 4; k++) { sh[warp][lane * 4 + k] = mx[k]; shn[warp][lane * 4 + k] = num[k]; }
    __syncthreads();
    size_t o = size_t(n) * d.PB + pb;
    if (tid < d.C) {
        float a = fmaxf(fmaxf(sh[0][tid], sh[1][tid]), fmaxf(sh[2][tid], sh[3][tid])), c = 0;
        for (int i = 0; i < 4; i++) if (sh[i][tid] == a) c += shn[i][tid];
        pmax[o * d.C + tid] = a; pcnt[o * d.C + tid] = c;
    }
    if (tid < CPB) {                                      // one cell per thread: label and loss
        int cell = pb * CPB + tid;
        float r[PS_K] = {0, 0, 0, 0, -INFINITY, 0, 0, -INFINITY};
        if (cell < d.cells) {
            float x = lg[tid];
            cells[size_t(n) * d.cells + cell] = x;
            r[PS_MAX] = x; r[PS_SUM] = x;
            if (labels) {
                const int* e = desc + n * 8;
                int y0 = cell / d.gw, x0 = cell % d.gw;
                if (e[3] & 1) x0 = d.gw - 1 - x0;
                if (e[3] & 2) y0 = d.gh - 1 - y0;
                float l = __half2float(labels[size_t(e[2]) * d.cells + y0 * d.gw + x0]);
                r[PS_LAB] = l;
                if (l > T_HI) { r[PS_LP] = softplus(-x); r[PS_NP] = 1; }
                else if (l < T_LO) { r[PS_LN] = softplus(x); r[PS_NN] = 1; }
            }
        }
        float top = warp_max(r[PS_MAX]);
        r[PS_CNT] = r[PS_MAX] == top && top > -INFINITY ? 1.f : 0.f;
        r[PS_MAX] = top; r[PS_LAB] = warp_max(r[PS_LAB]);
        for (int k = 0; k < PS_K; k++) if (k != PS_MAX && k != PS_LAB) r[k] = warp_sum(r[k]);
        if (lane == 0) for (int k = 0; k < PS_K; k++) red[warp][k] = r[k];
    }
    __syncthreads();
    if (tid == 0) {
        float* r = ps + o * PS_K;
        for (int k = 0; k < PS_K; k++) r[k] = red[0][k] + red[1][k];
        r[PS_MAX] = fmaxf(red[0][PS_MAX], red[1][PS_MAX]); r[PS_LAB] = fmaxf(red[0][PS_LAB], red[1][PS_LAB]);
        r[PS_CNT] = 0;
        for (int i = 0; i < 2; i++) if (red[i][PS_MAX] == r[PS_MAX]) r[PS_CNT] += red[i][PS_CNT];
    }
}

// pooled vector -> fc1 -> ReLU -> fc2 -> frame logit and frame loss
__global__ void k_frame(const float* pmax, const float* pcnt, const float* ps, const float* m, float* fmax, float* dfm, float* g, float* h, float* fs, float* logits, float* flab, int has_labels, Par p, Dims d) {
    __shared__ float sg[2 * MAXC + 2], sl[4], cs[PS_K], sr[4][MAXC];
    int c = threadIdx.x, n = blockIdx.x, G = 2 * d.C + 2;
    if (c < d.C) {
        float mx = -INFINITY, num = 0;
#pragma unroll 8
        for (int b = 0; b < d.PB; b++) {
            size_t o = (size_t(n) * d.PB + b) * d.C + c;
            float a = pmax[o], k = pcnt[o];
            num = a > mx ? k : a == mx ? num + k : num; mx = fmaxf(mx, a);
        }
        sg[c] = mx; sg[d.C + c] = m[n * d.C + c];
        fmax[n * d.C + c] = mx; dfm[n * d.C + c] = num;   // the backward pass turns the count into the gradient share
    }
    if (c < 32) {                                         // the first warp adds up the block partials of the cells
        float r[PS_K];
        for (int k = 0; k < PS_K; k++) r[k] = k == PS_MAX || k == PS_LAB ? -INFINITY : 0.f;
        for (int b = c; b < d.PB; b += 32) {
            float q[PS_K];
            for (int k = 0; k < PS_K; k++) q[k] = ps[(size_t(n) * d.PB + b) * PS_K + k];
            r[PS_CNT] = q[PS_MAX] > r[PS_MAX] ? q[PS_CNT] : q[PS_MAX] == r[PS_MAX] ? r[PS_CNT] + q[PS_CNT] : r[PS_CNT];
            r[PS_MAX] = fmaxf(r[PS_MAX], q[PS_MAX]); r[PS_LAB] = fmaxf(r[PS_LAB], q[PS_LAB]);
            r[PS_LP] += q[PS_LP]; r[PS_LN] += q[PS_LN]; r[PS_NP] += q[PS_NP]; r[PS_NN] += q[PS_NN]; r[PS_SUM] += q[PS_SUM];
        }
        float top = warp_max(r[PS_MAX]);
        if (r[PS_MAX] != top) r[PS_CNT] = 0;
        r[PS_MAX] = top; r[PS_LAB] = warp_max(r[PS_LAB]);
        for (int k = 0; k < PS_K; k++) if (k != PS_MAX && k != PS_LAB) r[k] = warp_sum(r[k]);
        if (c == 0) for (int k = 0; k < PS_K; k++) cs[k] = r[k];
    }
    if (c == 0) {
        sg[2 * d.C] = cs[PS_MAX]; sg[2 * d.C + 1] = cs[PS_SUM] / d.cells;
    }
    __syncthreads();
    float x3[3] = {0, 0, 0}, s = 0;
    for (int i = c, k = 0; i < G; i += 128, k++) g[n * G + i] = x3[k] = sg[i];
    mat_vec(p.fc1_w, d.Hd, G, x3, sr);
    __syncthreads();
    if (c < d.Hd) {
        float r = fmaxf(p.fc1_b[c] + sr[0][c] + sr[1][c] + sr[2][c] + sr[3][c], 0.f);
        h[n * d.Hd + c] = r;
        s = r * p.fc2_w[c];
    }
    s = warp_sum(s);
    if ((c & 31) == 0) sl[c >> 5] = s;
    __syncthreads();
    if (c == 0) {
        float x = sl[0] + sl[1] + sl[2] + sl[3] + *p.fc2_b, l = cs[PS_LAB];
        float y = !has_labels ? -1.f : l > T_HI ? 1.f : l < T_LO ? 0.f : -1.f;
        logits[n] = x; flab[n] = y;
        float* r = fs + n * FS_K;
        r[FS_LP] = cs[PS_LP]; r[FS_LN] = cs[PS_LN]; r[FS_NP] = cs[PS_NP]; r[FS_NN] = cs[PS_NN];
        r[FS_CMAX] = cs[PS_MAX]; r[FS_CCNT] = cs[PS_CNT]; r[FS_Y] = y; r[FS_LOGIT] = x;
    }
}

// batch totals: the balanced loss divides by the number of changed and of duplicate samples in the whole batch
__global__ void k_total(const float* fs, State* st, Dims d) {
    float r[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int n = threadIdx.x; n < d.N; n += 32) {
        const float* q = fs + n * FS_K;
        for (int k = 0; k < 4; k++) r[k] += q[k];
        if (q[FS_Y] == 1.f) { r[4] += softplus(-q[FS_LOGIT]); r[6] += 1; r[8] += q[FS_LOGIT] > 0; }
        if (q[FS_Y] == 0.f) { r[5] += softplus(q[FS_LOGIT]); r[7] += 1; r[9] += !(q[FS_LOGIT] > 0); }
    }
    for (int k = 0; k < 10; k++) r[k] = warp_sum(r[k]);
    if (threadIdx.x) return;
    st->c_pos = r[2]; st->c_neg = r[3]; st->n_pos = r[6]; st->n_neg = r[7];
    st->loss_c = 0.5f * (r[0] / fmaxf(r[2], 1.f) + r[1] / fmaxf(r[3], 1.f));
    st->loss_f = 0.5f * (r[4] / fmaxf(r[6], 1.f) + r[5] / fmaxf(r[7], 1.f));
    st->loss = st->loss_f + d.cell_w * st->loss_c;
    st->keep = r[8] / r[6]; st->dup = r[9] / r[7];        // NaN when the batch has none
}

// back through fc2, fc1 and the pooling
__global__ void k_frame_bwd(const State* st, const float* fs, const float* h, float* dfm, float* dm, float* dh, float* dlogit, float* dcs, Par p, Dims d) {
    __shared__ float sd[128];
    int t = threadIdx.x, n = blockIdx.x, G = 2 * d.C + 2;
    const float* q = fs + n * FS_K;
    float x = q[FS_LOGIT], y = q[FS_Y], dl = 0;
    if (y == 1.f) dl = -0.5f * st->scale / (fmaxf(st->n_pos, 1.f) * (1.f + expf(x)));
    if (y == 0.f) dl = 0.5f * st->scale / (fmaxf(st->n_neg, 1.f) * (1.f + expf(-x)));
    if (t == 0) dlogit[n] = dl;
    if (t < d.Hd) {
        float v = h[n * d.Hd + t] > 0.f ? dl * p.fc2_w[t] : 0.f;
        sd[t] = v; dh[n * d.Hd + t] = v;
    }
    __syncthreads();
    for (int i = t; i < G; i += 128) {
        float s = 0;
#pragma unroll 8
        for (int j = 0; j < d.Hd; j++) s += sd[j] * p.fc1_w[j * G + i];
        if (i < d.C) dfm[n * d.C + i] = s / dfm[n * d.C + i];
        else if (i < 2 * d.C) dm[n * d.C + i - d.C] = s;
        else if (i == 2 * d.C) dcs[n * DC_K + DC_MAX] = s / q[FS_CCNT];
        else dcs[n * DC_K + DC_MEAN] = s / d.cells;
    }
}

// gradient at the shifted cells: from the cell loss, the cell pooling and the channel maximum
struct CellGrad {
    float add[4], w[4], mx[4], dmx[4]; bool ctx;
    __device__ __forceinline__ void init(const Scr& s, const Par& p, const Dims& d, int n, int lane) {
        ctx = p.ctx_w != nullptr;
        for (int k = 0; k < 4; k++) {
            int o = n * d.C + lane * 4 + k;
            add[k] = ctx ? s.ctx[o] : 0.f; w[k] = p.cell_w[lane * 4 + k]; mx[k] = s.fmax[o]; dmx[k] = s.dfm[o];
        }
    }
    __device__ __forceinline__ float operator()(int k, float f, float dc, float& a) const {
        a = ctx ? fmaxf(f + add[k], 0.f) : f;
        float g = dc * w[k] + (a == mx[k] ? dmx[k] : 0.f);
        return ctx && !(a > 0.f) ? 0.f : g;
    }
};

__global__ void k_cells_bwd(const __half* f, const float* cells, const __half* labels, const int* desc, const State* st, Scr s, Par p, Dims d) {
    __shared__ float sh[4][MAXC], shw[4][MAXC], dc[CPB], red[2];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = blockIdx.x / d.PB, pb = blockIdx.x % d.PB, first;
    size_t o = size_t(n) * d.PB + pb;
    if (tid < CPB) {
        int cell = pb * CPB + tid;
        float g = 0;
        if (cell < d.cells) {
            float x = cells[size_t(n) * d.cells + cell];
            const int* e = desc + n * 8;
            int y0 = cell / d.gw, x0 = cell % d.gw;
            if (e[3] & 1) x0 = d.gw - 1 - x0;
            if (e[3] & 2) y0 = d.gh - 1 - y0;
            float l = __half2float(labels[size_t(e[2]) * d.cells + y0 * d.gw + x0]);
            if (l > T_HI) g = -0.5f * d.cell_w * st->scale / (fmaxf(st->c_pos, 1.f) * (1.f + expf(x)));
            else if (l < T_LO) g = 0.5f * d.cell_w * st->scale / (fmaxf(st->c_neg, 1.f) * (1.f + expf(-x)));
            g += s.dcs[n * DC_K + DC_MEAN];
            if (x == s.fs[n * FS_K + FS_CMAX]) g += s.dcs[n * DC_K + DC_MAX];
            s.dcell[size_t(n) * d.cells + cell] = g;
        }
        dc[tid] = g;
        g = warp_sum(g);
        if (lane == 0) red[warp] = g;
    }
    __syncthreads();
    if (tid == 0) s.ps[o * PS_K] = red[0] + red[1];
    int cnt = warp_cells(d, pb, warp, first);
    float sp[4] = {0, 0, 0, 0}, sw[4] = {0, 0, 0, 0}, v[4], a;
    if (lane * 4 < d.C) {
        CellGrad cg; cg.init(s, p, d, n, lane);
        const __half* q = f + (size_t(n) * d.cells + first) * d.C + lane * 4;
        for (int i = 0; i < cnt; i++, q += d.C) {
            ld4(q, v);
            float g = dc[warp * CPW + i];
            for (int k = 0; k < 4; k++) { sp[k] += cg(k, v[k], g, a); sw[k] += g * a; }
        }
    }
    for (int k = 0; k < 4; k++) { sh[warp][lane * 4 + k] = sp[k]; shw[warp][lane * 4 + k] = sw[k]; }
    __syncthreads();
    if (tid < d.C) {
        s.part[o * d.C + tid] = sh[0][tid] + sh[1][tid] + sh[2][tid] + sh[3][tid];
        s.part2[o * d.C + tid] = shw[0][tid] + shw[1][tid] + shw[2][tid] + shw[3][tid];
    }
}

// back through the context layer: what every cell receives through the frame mean
__global__ void k_ctx_bwd(Scr s, Par p, Dims d) {
    __shared__ float sd[MAXC];
    int c = threadIdx.x, n = blockIdx.x;
    if (c < d.C) {
        float a = 0, w = 0;
#pragma unroll 8
        for (int b = 0; b < d.PB; b++) { size_t o = (size_t(n) * d.PB + b) * d.C + c; a += s.part[o]; w += s.part2[o]; }
        sd[c] = a; s.dctx[n * d.C + c] = a; s.dcw[n * d.C + c] = w;
    }
    if (c == 0) {
        float a = 0;
#pragma unroll 16
        for (int b = 0; b < d.PB; b++) a += s.ps[(size_t(n) * d.PB + b) * PS_K];
        s.dcs[n * DC_K + DC_SUM] = a;
    }
    __syncthreads();
    if (c < d.C) {
        float r = s.dm[n * d.C + c];
        if (p.ctx_w)
#pragma unroll 8
            for (int j = 0; j < d.C; j++) r += sd[j] * p.ctx_w[j * d.C + c];
        s.dm[n * d.C + c] = r / d.cells;
    }
}

__global__ void k_features_bwd(const __half* f, __half* df, Scr s, Par p, Dims d) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = blockIdx.x / d.PB, pb = blockIdx.x % d.PB, first;
    int cnt = warp_cells(d, pb, warp, first);
    if (lane * 4 >= d.C) return;
    CellGrad cg; cg.init(s, p, d, n, lane);
    float dm[4], v[4], g[4], a;
    for (int k = 0; k < 4; k++) dm[k] = s.dm[n * d.C + lane * 4 + k];
    size_t c0 = size_t(n) * d.cells + first;
    for (int i = 0; i < cnt; i++) {
        size_t o = (c0 + i) * d.C + lane * 4;
        ld4(f + o, v);
        float dc = s.dcell[c0 + i];
        for (int k = 0; k < 4; k++) { float r = cg(k, v[k], dc, a) + dm[k]; g[k] = d.mask && !(v[k] > 0.f) ? 0.f : r; }
        st4(df + o, g);
    }
}

// all head parameter gradients: sums over the batch of outer products, one block per output row
struct Job { const float *a, *b; float *dw, *db; int rows, cols, sa; };       // dw[r][c] = sum_n a[n][r] * b[n][c], db[r] = sum_n a[n][r]
struct Jobs { Job j[4]; };
__global__ void k_outer(Jobs js, int N) {
    int r = blockIdx.x, k = 0;
    while (r >= js.j[k].rows) r -= js.j[k++].rows;
    Job j = js.j[k];
    bool plain = k == 3;                                  // cell layer: b is already summed over the cells, a is its bias gradient
    if (threadIdx.x == 0) {
        float s = 0;
#pragma unroll 16
        for (int n = 0; n < N; n++) s += j.a[n * j.sa + r];
        j.db[r] = s;
    }
    for (int c = threadIdx.x; c < j.cols; c += 128) {
        float s = 0;
#pragma unroll 8
        for (int n = 0; n < N; n++) s += (plain ? 1.f : j.a[n * j.sa + r]) * j.b[n * j.cols + c];
        j.dw[r * j.cols + c] = s;
    }
}

// ---- weight standardization ---------------------------------------------------------------------------
struct Row { int w, fan, gain, pad; };                    // one output channel: offset and length of its weights, offset of its gain
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sh[0] + sh[1] + sh[2] + sh[3];
    __syncthreads();
    return v;
}
__global__ void k_ws(const float* p, __half* eff, const float* de, float* grad, const Row* rows) {
    __shared__ float sh[4];
    Row r = rows[blockIdx.x];
    const float* w = p + r.w;
    float gain = p[r.gain], s = 0, mean, var;
    for (int i = threadIdx.x; i < r.fan; i += 128) s += w[i];
    mean = block_sum(s, sh) / r.fan; s = 0;
    for (int i = threadIdx.x; i < r.fan; i += 128) { float x = w[i] - mean; s += x * x; }
    var = block_sum(s, sh) / r.fan;
    float inv = rsqrtf(var * r.fan + WS_EPS), k = gain * GAMMA * inv;
    if (eff) for (int i = threadIdx.x; i < r.fan; i += 128) eff[r.w + i] = __float2half_rn((w[i] - mean) * k);
    if (!de) return;
    float e = 0, ew = 0;
    for (int i = threadIdx.x; i < r.fan; i += 128) { e += de[r.w + i]; ew += de[r.w + i] * (w[i] - mean); }
    e = block_sum(e, sh) / r.fan; ew = block_sum(ew, sh);
    float back = -ew * k * inv * inv;                     // through the standard deviation
    for (int i = threadIdx.x; i < r.fan; i += 128) grad[r.w + i] = k * (de[r.w + i] - e) + back * (w[i] - mean);
    if (threadIdx.x == 0) grad[r.gain] = ew * GAMMA * inv;
}

// ---- optimizer ----------------------------------------------------------------------------------------
constexpr int CHUNK = 4096;
__global__ void k_norm(const float* g, float* part, int P) {
    __shared__ float sh[4];
    float s = 0;
    int e = min(P, int(blockIdx.x + 1) * CHUNK);
    for (int i = blockIdx.x * CHUNK + threadIdx.x; i < e; i += 128) s += g[i] * g[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}
struct Hyper { float lr, b1, b2, eps, wd, max_norm, ema; int growth; float max_scale; };
__global__ void k_control(const float* part, int n, State* st, float* log, int cap, Hyper h) {
    float s = 0;
    for (int i = threadIdx.x; i < n; i += 32) s += part[i];
    s = warp_sum(s);
    if (threadIdx.x) return;
    float norm = sqrtf(s) / st->scale;
    int bad = !isfinite(norm);
    st->norm = norm; st->bad = bad;
    st->mult = fminf(1.f, h.max_norm / (norm + 1e-6f)) / st->scale;
    if (bad) { st->skipped++; st->good = 0; }
    else {
        st->t++; st->good++;
        st->bc1 = -expm1f(st->t * logf(h.b1)); st->bc2 = -expm1f(st->t * logf(h.b2));
        st->ema_d = fminf(h.ema, (1.f + st->t) / (10.f + st->t));
    }
    float* l = log + size_t(st->steps % cap) * (sizeof(State) / 4);
    for (int i = 0; i < int(sizeof(State) / 4); i++) l[i] = reinterpret_cast<const float*>(st)[i];
    st->steps++;
    if (bad) st->scale = fmaxf(st->scale * 0.5f, 1.f);    // the gradients in flight already used the old value
    else if (st->good >= h.growth) { st->scale = fminf(st->scale * 2.f, h.max_scale); st->good = 0; }
}
__global__ void k_adamw(float* p, const float* g, float* m, float* v, float* ema, int P, int decay, const State* st, Hyper h) {
    if (st->bad) return;
    float mult = st->mult, a = h.lr / st->bc1, r = 1.f / sqrtf(st->bc2), d = 1.f - st->ema_d;
    int e = min(P, int(blockIdx.x + 1) * CHUNK);
    for (int i = blockIdx.x * CHUNK + threadIdx.x; i < e; i += 256) {
        float x = g[i] * mult, q = p[i], m1 = m[i], v1 = v[i], e1 = ema[i];
        if (i < decay) q -= h.lr * h.wd * q;
        m1 += (1.f - h.b1) * (x - m1); v1 = h.b2 * v1 + (1.f - h.b2) * x * x;
        q -= a * m1 / (sqrtf(v1) * r + h.eps);
        m[i] = m1; v[i] = v1; p[i] = q; ema[i] = e1 + d * (q - e1);
    }
}

}  // namespace

DD_API size_t dd_head_scratch(int N, int gh, int gw, int C, int Hd) { return layout(dims(N, gh, gw, C, Hd, 0, 0), nullptr, nullptr); }

// f, df: fp16 [N][gh][gw][C], C <= 128, multiple of 4; Hd <= 128. p / g: host arrays of 8 device pointers in the order
// ctx.weight [C][C], ctx.bias, cell.weight [C], cell.bias, fc1.weight [Hd][2C+2], fc1.bias, fc2.weight [Hd], fc2.bias (ctx pointers null: no ctx layer).
// logits, flab: fp32 [N], flab 1 changed, 0 duplicate, -1 undecided; cells: fp32 [N][gh*gw] cell logits. labels null: no losses.
// train != 0: also df (times st->scale; zero where f == 0 if mask) and g.
DD_API void dd_head_step(const __half* f, __half* df, const float* const* p, float* const* g, const __half* labels, const int* desc,
                         float* logits, float* flab, float* cells, void* state, void* scratch,
                         int N, int gh, int gw, int C, int Hd, float cell_w, int mask, int train, cudaStream_t stream) {
    if (C > MAXC || C % 4 || Hd > 128) { std::fprintf(stderr, "dd_head_step: unsupported C=%d Hd=%d\n", C, Hd); return; }
    Dims d = dims(N, gh, gw, C, Hd, cell_w, mask);
    Scr s; layout(d, static_cast<char*>(scratch), &s);
    State* st = static_cast<State*>(state);
    Par P{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
    int nb = N * d.PB;
    k_mean<<<nb, 128, 0, stream>>>(f, s.part, d);
    k_ctx<<<N, 128, 0, stream>>>(s.part, s.m, s.ctx, P, d);
    k_cells<<<nb, 128, 0, stream>>>(f, s.ctx, labels, desc, s.part, s.part2, s.ps, cells, P, d);
    k_frame<<<N, 128, 0, stream>>>(s.part, s.part2, s.ps, s.m, s.fmax, s.dfm, s.g, s.h, s.fs, logits, flab, labels != nullptr, P, d);
    if (labels) k_total<<<1, 32, 0, stream>>>(s.fs, st, d);
    if (train && labels) {
        k_frame_bwd<<<N, 128, 0, stream>>>(st, s.fs, s.h, s.dfm, s.dm, s.dh, s.dlogit, s.dcs, P, d);
        k_cells_bwd<<<nb, 128, 0, stream>>>(f, cells, labels, desc, st, s, P, d);
        k_ctx_bwd<<<N, 128, 0, stream>>>(s, P, d);
        k_features_bwd<<<nb, 128, 0, stream>>>(f, df, s, P, d);
        Jobs js;
        js.j[0] = {s.dh, s.g, g[4], g[5], Hd, 2 * C + 2, Hd};
        js.j[1] = {s.dlogit, s.h, g[6], g[7], 1, Hd, 1};
        js.j[2] = {s.dctx, s.m, g[0], g[1], P.ctx_w ? C : 0, C, C};
        js.j[3] = {s.dcs + DC_SUM, s.dcw, g[2], g[3], 1, C, DC_K};
        k_outer<<<Hd + 2 + js.j[2].rows, 128, 0, stream>>>(js, N);
    }
    DD_CHECK(cudaGetLastError());
}

// p: flat fp32 parameters. rows: int32 [R][4] {offset of the weights [3][3][Cin], 9*Cin, offset of the gain, 0}, one per output channel.
// eff: fp16, same offsets as the weights.
DD_API void dd_ws_fwd(const float* p, __half* eff, const int* rows, int R, cudaStream_t stream) {
    k_ws<<<R, 128, 0, stream>>>(p, eff, nullptr, nullptr, reinterpret_cast<const Row*>(rows));
    DD_CHECK(cudaGetLastError());
}
// de: fp32 gradient of the effective weights (same offsets) -> g: gradient of weights and gains, in the layout of p
DD_API void dd_ws_bwd(const float* p, const float* de, float* g, const int* rows, int R, cudaStream_t stream) {
    k_ws<<<R, 128, 0, stream>>>(p, nullptr, de, g, reinterpret_cast<const Row*>(rows));
    DD_CHECK(cudaGetLastError());
}

DD_API size_t dd_optim_scratch(int P) { return size_t(ceil_div(P, CHUNK)) * 4; }
// One optimizer step over flat buffers of P values; the first `decay` of them get weight decay. log: fp32 [cap][20], ring of State copies.
// A non-finite gradient norm leaves p, m, v, ema untouched, halves the loss scale and is counted in State.skipped.
DD_API void dd_optim(float* p, const float* g, float* m, float* v, float* ema, int P, int decay, void* state, float* log, int cap, void* scratch,
                     float lr, float b1, float b2, float eps, float wd, float max_norm, float ema_decay, int growth, float max_scale, cudaStream_t stream) {
    Hyper h{lr, b1, b2, eps, wd, max_norm, ema_decay, growth, max_scale};
    State* st = static_cast<State*>(state);
    float* part = static_cast<float*>(scratch);
    int n = ceil_div(P, CHUNK);
    k_norm<<<n, 128, 0, stream>>>(g, part, P);
    k_control<<<1, 32, 0, stream>>>(part, n, st, log, cap, h);
    k_adamw<<<n, 256, 0, stream>>>(p, g, m, v, ema, P, decay, st, h);
    DD_CHECK(cudaGetLastError());
}
