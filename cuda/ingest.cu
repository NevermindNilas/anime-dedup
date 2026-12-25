// Decoded video in, training samples out: colour conversion + area downscale into the frame pool, encode-aware label maps,
// far-pair labels and the multi-encode consensus statistics. Reference: dedup/video.py, labels.py, consensus.py, data.py.
//
// Common work shape of the pixel kernels: one warp covers 32x8 output pixels = four 8x8 cells; a thread owns one row of 8 pixels
// of one cell (lane = row*4 + cell). Eight rows of a cell are summed with three warp shuffles, and all loads and stores of a warp
// fall into eight 128-byte lines.
#include "common.cuh"

constexpr float T_LO = 0.35f, T_HI = 2.5f, U_VALUE = 1.0f, SHOWN_FRAC = 0.4f, ARRIVE_MIN = 2.0f, K_LF = 3.0f, K_CHROMA = 0.8f;
constexpr float FAR_CAP = 2.4f;      // a sum of faint steps is only an upper bound of the change: it never makes a cell "changed"
constexpr int PEND_AGE = 3;

__device__ __forceinline__ float luma(int r, int g, int b) { return 0.299f * r + 0.587f * g + 0.114f * b; }
__device__ __forceinline__ float luma(uchar4 c) { return luma(c.x, c.y, c.z); }
__device__ __forceinline__ int clip8(int v) { return min(max(v, 0), 255); }
__device__ __forceinline__ float cell_sum(float v) {      // sum over the 8 lanes (rows) that share a cell
    v += __shfl_xor_sync(~0u, v, 4);
    v += __shfl_xor_sync(~0u, v, 8);
    return v + __shfl_xor_sync(~0u, v, 16);
}
__device__ __forceinline__ int cell_count(int cy, int cx, int H, int W) { return min(8, H - 8 * cy) * min(8, W - 8 * cx); }

// ---- 1. planes -> pool -----------------------------------------------------------------------------------------------------
// libswscale (the reference path) uses two different integer pipelines and both are reproduced here:
//   8 bit 4:2:0   Y' = (8Y - oy) * cy >> 16, each chroma term truncated the same way, chroma replicated 2x2
//   10 bit 4:2:0  chroma interpolated between rows (and columns, by the chroma location tag, which the 8 bit path ignores), everything
//                 rounded to 8 bit, then a lookup table indexed by luma + chroma offsets
enum Fmt { YUV420P = 0, YUV420P10 = 1, NV12 = 2, P010 = 3 };
struct Color { int cy, rv, gu, gv, bu, oy; int ov, ogu, ogv, ou; int left, vert; };     // left: chroma sited on the left luma column; vert: 0 centre, 1 top, 2 bottom
struct Planes { const uint8_t *y, *u, *v; long long py, pc, fy, fc; int sh, sw; const uint8_t *ye, *ue, *ve; };      // *e: first byte behind the last sample

static Color make_color(int colorspace, int full, bool ten, int loc) {
    static const int T[11][4] = {{117489, 138438, 13975, 34925}, {117489, 138438, 13975, 34925}, {104597, 132201, 25675, 53279}, {104597, 132201, 25675, 53279},
                                 {104448, 132798, 24759, 53109}, {104597, 132201, 25675, 53279}, {104597, 132201, 25675, 53279}, {117579, 136230, 16907, 35559},
                                 {104597, 132201, 25675, 53279}, {110013, 140363, 12277, 42626}, {110013, 140363, 12277, 42626}};      // crv, cbu, cgu, cgv by AVColorSpace
    const int* t = T[colorspace >= 0 && colorspace <= 10 ? colorspace : 2];
    long long v[4] = {t[0], t[1], -t[2], -t[3]}, cy = 65536, oy = 0;
    if (!full) { cy = cy * 255 / 219; oy = 16 << 16; }
    else for (auto& x : v) x = x * 224 / 255;
    Color c{};
    c.left = loc == 1 || loc == 3 || loc == 5; c.vert = loc >= 5 ? 2 : loc >= 3 ? 1 : 0;      // AVChromaLocation
    if (!ten) {
        auto r = [](long long f) { return int((f + (1 << 15)) >> 16); };
        c.cy = r(cy * 8192); c.oy = r(oy * 8);
        c.rv = r(v[0] * 8192); c.bu = r(v[1] * 8192); c.gu = r(v[2] * 8192); c.gv = r(v[3] * 8192);
    } else {
        for (auto& x : v) x = ((x * 65536) + 0x8000) / cy;
        c.rv = v[0]; c.bu = v[1]; c.gu = v[2]; c.gv = v[3];
        c.ov = -(int)(v[0] >> 9); c.ou = -(int)(v[1] >> 9); c.ogu = -(int)(v[2] >> 9); c.ogv = -(int)(v[3] >> 9);
        c.cy = (int)cy;
        c.oy = (int)(-(384LL << 16) - oy + 0x8000 + (full ? 384 : 326) * cy);
    }
    return c;
}

struct Chroma { int r, g, b; };
template <bool TEN> __device__ __forceinline__ Chroma chroma_terms(const Color& c, int u, int v) {
    if (!TEN) {
        u = 8 * u - 1024; v = 8 * v - 1024;
        return {(v * c.rv) >> 16, ((u * c.gu) >> 16) + ((v * c.gv) >> 16), (u * c.bu) >> 16};
    }
    return {c.ov + ((v * c.rv) >> 16), c.ogu + ((u * c.gu) >> 16) + c.ogv + ((v * c.gv) >> 16), c.ou + ((u * c.bu) >> 16)};
}
template <bool TEN> __device__ __forceinline__ int3 to_rgb(const Color& c, int y, Chroma k) {
    if (!TEN) {
        y = ((8 * y - c.oy) * c.cy) >> 16;
        return make_int3(clip8(y + k.r), clip8(y + k.g), clip8(y + k.b));
    }
    return make_int3(clip8((c.oy + (y + k.r) * c.cy) >> 16), clip8((c.oy + (y + k.g) * c.cy) >> 16), clip8((c.oy + (y + k.b) * c.cy) >> 16));
}
template <int FMT> struct F { static constexpr bool ten = FMT == YUV420P10 || FMT == P010, semi = FMT == NV12 || FMT == P010; static constexpr int sh = FMT == P010 ? 6 : 0; };

// packed samples of one row segment: N luma samples (8 bit after rounding) or N chroma samples at full depth
template <int N> struct Seg { uint32_t w[(N + 3) / 4]; __device__ __forceinline__ int operator[](int i) const { return (w[i >> 2] >> (8 * (i & 3))) & 255; } };
template <int N> struct Seg16 { uint32_t w[(N + 1) / 2]; __device__ __forceinline__ int operator[](int i) const { return (w[i >> 1] >> (16 * (i & 1))) & 65535; } };

// 4*W bytes at p: one or two vector loads when everything is aligned, else W+1 words shifted together. Nothing at or behind `end` is read.
template <bool VEC, int W> __device__ __forceinline__ void load_words(uint32_t* w, const uint8_t* p, const uint8_t* end) {
    if (VEC) {
        if (W == 4) { uint4 q = *(const uint4*)p; w[0] = q.x; w[1] = q.y; w[2] = q.z; w[3] = q.w; }
        else if (W == 2) { uint2 q = *(const uint2*)p; w[0] = q.x; w[1] = q.y; }
        else if (W == 8) { load_words<VEC, 4>(w, p, end); load_words<VEC, 4>(w + 4, p + 16, end); }
        else w[0] = *(const uint32_t*)p;
    } else {
        const uint32_t* a = (const uint32_t*)((unsigned long long)p & ~3ull);
        const int sh = 8 * (int)((unsigned long long)p & 3);
        uint32_t lo = a[0];
        for (int i = 0; i < W; i++) {
            const uint32_t hi = (const uint8_t*)(a + i + 1) < end ? a[i + 1] : 0;
            w[i] = __funnelshift_r(lo, hi, sh);
            lo = hi;
        }
    }
}
template <int FMT, bool VEC, int N> __device__ __forceinline__ Seg<N> load_luma(const Planes& P, int t, int y, int x) {
    const uint8_t* p = P.y + t * P.fy + y * P.py;
    Seg<N> s;
    if (!F<FMT>::ten) load_words<VEC, N / 4>(s.w, p + x, P.ye);
    else {
        Seg16<N> q;
        load_words<VEC, N / 2>(q.w, p + 2 * x, P.ye);
        for (int i = 0; i < N / 4; i++) {
            uint32_t v = 0;
            for (int b = 0; b < 4; b++) v |= (uint32_t)min((((q[4 * i + b]) >> F<FMT>::sh) + 2) >> 2, 255) << (8 * b);
            s.w[i] = v;
        }
    }
    return s;
}
// N 8 bit chroma sample pairs of one row
template <int FMT, bool VEC, int N> __device__ __forceinline__ void load_chroma(const Planes& P, int t, int cy, int cx, int* u, int* v) {
    const long long off = t * P.fc + cy * P.pc;
    if (F<FMT>::semi) {
        Seg<2 * N> s;
        load_words<VEC, N / 2>(s.w, P.u + off + 2 * cx, P.ue);
        for (int i = 0; i < N; i++) { u[i] = s[2 * i]; v[i] = s[2 * i + 1]; }
    } else {
        Seg<N> a, b;
        load_words<VEC, N / 4>(a.w, P.u + off + cx, P.ue);
        load_words<VEC, N / 4>(b.w, P.v + off + cx, P.ve);
        for (int i = 0; i < N; i++) { u[i] = a[i]; v[i] = b[i]; }
    }
}
// 10 bit chroma sample for source row y, interpolated to the luma position and rounded to 8 bit; x: chroma column
struct Rows { int a, b, wa, wb; };           // chroma rows and their weights (quarters)
__device__ __forceinline__ Rows chroma_rows(const Planes& P, const Color& C, int y) {
    const int c = y >> 1, odd = y & 1, last = (P.sh + 1) / 2 - 1;
    if (C.vert == 0) return {c, min(max(odd ? c + 1 : c - 1, 0), last), 3, 1};
    if (C.vert == 1) return {c, min(c + 1, last), odd ? 2 : 4, odd ? 2 : 0};
    return {c, max(c - 1, 0), odd ? 4 : 2, odd ? 0 : 2};
}
template <int FMT> __device__ __forceinline__ void chroma10(const Planes& P, const Color& C, const Rows& r, int t, int x, int& u, int& v) {
    const int x1 = min(x + C.left, (P.sw + 1) / 2 - 1), semi = F<FMT>::semi;
    const uint16_t *ua = (const uint16_t*)(P.u + t * P.fc + r.a * P.pc), *ub = (const uint16_t*)(P.u + t * P.fc + r.b * P.pc);
    const uint16_t *va = semi ? ua + 1 : (const uint16_t*)(P.v + t * P.fc + r.a * P.pc), *vb = semi ? ub + 1 : (const uint16_t*)(P.v + t * P.fc + r.b * P.pc);
    const int i = x << semi, j = x1 << semi, S = F<FMT>::sh;
    u = r.wa * (3 * (ua[i] >> S) + (ua[j] >> S)) + r.wb * (3 * (ub[i] >> S) + (ub[j] >> S));
    v = r.wa * (3 * (va[i] >> S) + (va[j] >> S)) + r.wb * (3 * (vb[i] >> S) + (vb[j] >> S));
    u = min((u + 32) >> 6, 255); v = min((v + 32) >> 6, 255);
}
// chroma terms for source row y, chroma columns cx .. cx+N-1
template <int FMT, bool VEC, int N> __device__ __forceinline__ void chroma_row(const Planes& P, const Color& C, int t, int y, int cx, Chroma* k) {
    int u[N], v[N];
    if (F<FMT>::ten) {
        const Rows r = chroma_rows(P, C, y);
        for (int i = 0; i < N; i++) chroma10<FMT>(P, C, r, t, min(cx + i, (P.sw + 1) / 2 - 1), u[i], v[i]);
    } else load_chroma<FMT, VEC, N>(P, t, y >> 1, cx, u, v);
    for (int i = 0; i < N; i++) k[i] = chroma_terms<F<FMT>::ten>(C, u[i], v[i]);
}
template <int FMT> __device__ __forceinline__ int3 source_pixel(const Planes& P, const Color& C, int t, int y, int x) {
    const uint8_t* row = P.y + t * P.fy + y * P.py;
    int l, u, v;
    if (F<FMT>::ten) {
        l = min(((((const uint16_t*)row)[x] >> F<FMT>::sh) + 2) >> 2, 255);
        chroma10<FMT>(P, C, chroma_rows(P, C, y), t, x >> 1, u, v);
    } else {
        l = row[x];
        const long long off = t * P.fc + (y >> 1) * P.pc;
        if (F<FMT>::semi) { u = P.u[off + (x & ~1)]; v = P.u[off + (x | 1)]; }
        else { u = P.u[off + (x >> 1)]; v = P.v[off + (x >> 1)]; }
    }
    return to_rgb<F<FMT>::ten>(C, l, chroma_terms<F<FMT>::ten>(C, u, v));
}

// SCALE 1: same size, 2: exact 2x2 box, 0: any factor (torch "area": plain mean over floor..ceil windows, round half to even),
// 3: the 4:3 case of the same filter (720 -> 540 rows, 8 bit): every window is 2x2 and starts at floor(4x/3)
template <int FMT, int SCALE, bool VEC>
__global__ void planes_to_pool(Planes P, Color C, uchar4* pool, int cap, int slot0, int T, int H, int W, float* p8) {
    const int lane = threadIdx.x & 31, tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int tw = (W + 31) / 32, th = (H + 7) / 8, w8 = (W + 7) / 8, h8 = th;
    if (tile >= tw * th) return;
    const int cy = tile / tw, cx = (tile % tw) * 4 + (lane & 3), y = cy * 8 + (lane >> 2), x0 = cx * 8;
    const int n = y < H ? min(8, W - x0) : 0;                    // valid pixels of this thread (<= 0: none)
    const float inv = cx < w8 ? 1.0f / cell_count(cy, cx, H, W) : 0.0f;
    float prev[8] = {};
    int wx0[8], wx1[8], wy0 = 0, wy1 = 0;
    if (SCALE == 0) {
        wy0 = (int)((long long)y * P.sh / H); wy1 = (int)(((long long)(y + 1) * P.sh + H - 1) / H);
        for (int i = 0; i < 8; i++) { wx0[i] = (int)((long long)(x0 + i) * P.sw / W); wx1[i] = (int)(((long long)(x0 + i + 1) * P.sw + W - 1) / W); }
    }
    const int xs = 4 * x0 / 3, rem = 4 * x0 - 3 * xs, ys = 4 * y / 3;                       // SCALE 3
    for (int t = 0; t < T; t++) {
        uint32_t px[8] = {};
        if (n > 0) {
            if (SCALE == 3) {
                int s[12][3];                                    // sums of two source rows for 12 source columns
                for (int j = 0; j < 2; j++) {
                    const Seg<12> l = load_luma<FMT, false, 12>(P, t, ys + j, xs);
                    Chroma k[8];
                    chroma_row<FMT, false, 8>(P, C, t, ys + j, xs >> 1, k);
                    for (int i = 0; i < 12; i++) {
                        const int a = i >> 1, b = (i + 1) >> 1;
                        const Chroma q = a == b || !(xs & 1) ? k[a] : k[b];
                        const int3 c = to_rgb<false>(C, l[i], q);
                        if (j == 0) { s[i][0] = c.x; s[i][1] = c.y; s[i][2] = c.z; }
                        else { s[i][0] += c.x; s[i][1] += c.y; s[i][2] += c.z; }
                    }
                }
                for (int i = 0; i < 8; i++) {
                    const int a = 4 * i / 3, r = 4 * i % 3;      // first column of the window: a, or a + 1 when r + rem reaches 3
                    int v[3];
                    for (int c = 0; c < 3; c++) {
                        const int q = s[a + 1][c] + (r && r + rem >= 3 ? s[a + 2 < 12 ? a + 2 : 11][c] : s[a][c]);
                        v[c] = (q + 1 + ((q >> 2) & 1)) >> 2;    // q / 4, halves to even
                    }
                    px[i] = v[0] | v[1] << 8 | v[2] << 16;
                }
            } else if (SCALE == 1) {
                Seg<8> l = load_luma<FMT, VEC, 8>(P, t, y, x0);
                Chroma k[4];
                chroma_row<FMT, VEC, 4>(P, C, t, y, x0 / 2, k);
                for (int i = 0; i < 8; i++) { int3 c = to_rgb<F<FMT>::ten>(C, l[i], k[i >> 1]); px[i] = c.x | c.y << 8 | c.z << 16; }
            } else if (SCALE == 2) {
                int s[8][3];
                Chroma k[8];
                for (int j = 0; j < 2; j++) {
                    Seg<16> l = load_luma<FMT, VEC, 16>(P, t, 2 * y + j, 2 * x0);
                    if (j == 0 || F<FMT>::ten) chroma_row<FMT, VEC, 8>(P, C, t, 2 * y + j, x0, k);
                    for (int i = 0; i < 8; i++) {
                        int3 a = to_rgb<F<FMT>::ten>(C, l[2 * i], k[i]), b = to_rgb<F<FMT>::ten>(C, l[2 * i + 1], k[i]);
                        int r = a.x + b.x, g = a.y + b.y, bl = a.z + b.z;
                        if (j == 0) { s[i][0] = r; s[i][1] = g; s[i][2] = bl; }
                        else px[i] = (s[i][0] + r + 2) >> 2 | ((s[i][1] + g + 2) >> 2) << 8 | ((s[i][2] + bl + 2) >> 2) << 16;
                    }
                }
            } else {
                for (int i = 0; i < n; i++) {
                    int3 s = make_int3(0, 0, 0);
                    for (int sy = wy0; sy < wy1; sy++)
                        for (int sx = wx0[i]; sx < wx1[i]; sx++) { int3 c = source_pixel<FMT>(P, C, t, sy, sx); s.x += c.x; s.y += c.y; s.z += c.z; }
                    const float q = (float)((wy1 - wy0) * (wx1[i] - wx0[i]));
                    px[i] = (uint32_t)rintf(s.x / q) | (uint32_t)rintf(s.y / q) << 8 | (uint32_t)rintf(s.z / q) << 16;
                }
            }
            uint32_t* o = (uint32_t*)pool + ((long long)((slot0 + t) % cap) * H + y) * W + x0;
            const int al = (int)((unsigned long long)o & 15);
            if (n == 8 && al == 0) { ((uint4*)o)[0] = make_uint4(px[0], px[1], px[2], px[3]); ((uint4*)o)[1] = make_uint4(px[4], px[5], px[6], px[7]); }
            else if (n == 8 && al == 8) { *(uint2*)o = make_uint2(px[0], px[1]); *(uint4*)(o + 2) = make_uint4(px[2], px[3], px[4], px[5]); *(uint2*)(o + 6) = make_uint2(px[6], px[7]); }
            else for (int i = 0; i < n; i++) o[i] = px[i];
        }
        if (p8) {
            float s = 0;
            for (int i = 0; i < 8; i++) {
                const float l = luma(px[i] & 255, px[i] >> 8 & 255, px[i] >> 16), d = l - prev[i];
                if (i < n) s += d * d;
                prev[i] = l;
            }
            if (t > 0) {
                s = cell_sum(s);
                if (lane < 4 && cx < w8) p8[((long long)(t - 1) * h8 + cy) * w8 + cx] = s * inv;
            }
        }
    }
}

template <int FMT, int SCALE> static void launch_planes(bool vec, Planes P, Color C, uchar4* pool, int cap, int slot0, int T, int H, int W, float* p8, cudaStream_t st) {
    const int tiles = ((W + 31) / 32) * ((H + 7) / 8), blocks = ceil_div(tiles, 4);
    if (vec && (SCALE == 1 || SCALE == 2)) planes_to_pool<FMT, SCALE, (SCALE == 1 || SCALE == 2)><<<blocks, 128, 0, st>>>(P, C, pool, cap, slot0, T, H, W, p8);
    else planes_to_pool<FMT, SCALE, false><<<blocks, 128, 0, st>>>(P, C, pool, cap, slot0, T, H, W, p8);
}
template <int FMT> static void launch_planes(int scale, bool vec, Planes P, Color C, uchar4* pool, int cap, int slot0, int T, int H, int W, float* p8, cudaStream_t st) {
    if (scale == 3 && !F<FMT>::ten) launch_planes<F<FMT>::ten ? (int)YUV420P : FMT, 3>(false, P, C, pool, cap, slot0, T, H, W, p8, st);
    else if (scale == 1) launch_planes<FMT, 1>(vec, P, C, pool, cap, slot0, T, H, W, p8, st);
    else if (scale == 2) launch_planes<FMT, 2>(vec, P, C, pool, cap, slot0, T, H, W, p8, st);
    else launch_planes<FMT, 0>(vec, P, C, pool, cap, slot0, T, H, W, p8, st);
}

// fmt: 0 yuv420p, 1 yuv420p10le, 2 nv12, 3 p010le (u points at the interleaved plane, v unused), plus 256 * AVChromaLocation (1 = left; matters for
// 10 bit only). Pitches and frame strides in bytes. colorspace: AVColorSpace of the frames (1 = bt709, 2 = unspecified -> bt601 ...). Frame t goes to slot (slot0 + t) % cap.
// p8 (optional): [T-1][ceil(H/8)][ceil(W/8)] mean squared luma difference between consecutive frames, the input of dd_encode_labels.
DD_API void dd_planes_to_pool(const void* y, const void* u, const void* v, int fmt, int colorspace, int full_range, int T, int src_h, int src_w,
                              long long pitch_y, long long pitch_c, long long frame_y, long long frame_c, uchar4* pool, int cap, int slot0, int H, int W, float* p8,
                              cudaStream_t stream) {
    const int chroma_loc = fmt >> 8;
    fmt &= 255;
    Planes P{(const uint8_t*)y, (const uint8_t*)u, (const uint8_t*)v, pitch_y, pitch_c, frame_y, frame_c, src_h, src_w, nullptr, nullptr, nullptr};
    const bool ten = fmt == YUV420P10 || fmt == P010;
    const long long bps = ten ? 2 : 1, last_c = (T - 1) * frame_c + ((src_h + 1) / 2 - 1) * pitch_c + (src_w + 1) / 2 * bps * (fmt >= 2 ? 2 : 1);
    P.ye = P.y + (T - 1) * frame_y + (src_h - 1) * pitch_y + src_w * bps; P.ue = P.u + last_c; P.ve = P.v + last_c;
    const Color C = make_color(colorspace, full_range, ten, chroma_loc);
    const int scale = src_h == H && src_w == W ? 1 : src_h == 2 * H && src_w == 2 * W ? 2 : 3 * src_h == 4 * H && 3 * src_w == 4 * W ? 3 : 0;
    const unsigned long long a = (unsigned long long)y | (unsigned long long)u | (fmt < 2 ? (unsigned long long)v : 0) | pitch_y | pitch_c | frame_y | frame_c;
    const bool vec = (a & 15) == 0;
    switch (fmt) {
        case YUV420P: launch_planes<YUV420P>(scale, vec, P, C, pool, cap, slot0, T, H, W, p8, stream); break;
        case YUV420P10: launch_planes<YUV420P10>(scale, vec, P, C, pool, cap, slot0, T, H, W, p8, stream); break;
        case NV12: launch_planes<NV12>(scale, vec, P, C, pool, cap, slot0, T, H, W, p8, stream); break;
        default: launch_planes<P010>(scale, vec, P, C, pool, cap, slot0, T, H, W, p8, stream);
    }
    DD_CHECK(cudaGetLastError());
}

// ---- 2. encode-aware labels ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void load8(const uchar4* p, bool vec, int n, uchar4* o) {
    if (vec) { ((uint4*)o)[0] = ((const uint4*)p)[0]; ((uint4*)o)[1] = ((const uint4*)p)[1]; }
    else for (int i = 0; i < 8; i++) o[i] = i < n ? p[i] : make_uchar4(0, 0, 0, 0);
}
__global__ void pool_p8(const uchar4* pool, int cap, int slot0, int T, int H, int W, float* p8) {
    const int lane = threadIdx.x & 31, tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int tw = (W + 31) / 32, th = (H + 7) / 8, w8 = (W + 7) / 8;
    if (tile >= tw * th) return;
    const int cy = tile / tw, cx = (tile % tw) * 4 + (lane & 3), y = cy * 8 + (lane >> 2), x0 = cx * 8, n = y < H ? min(8, W - x0) : 0;
    const float inv = cx < w8 ? 1.0f / cell_count(cy, cx, H, W) : 0.0f;
    float prev[8] = {};
    for (int t = 0; t < T; t++) {
        float s = 0;
        if (n > 0) {
            alignas(16) uchar4 c[8];
            load8(pool + ((long long)((slot0 + t) % cap) * H + y) * W + x0, n == 8 && (W & 3) == 0, n, c);
            for (int i = 0; i < n; i++) { const float l = luma(c[i]), d = l - prev[i]; s += d * d; prev[i] = l; }
        }
        if (t > 0) {
            s = cell_sum(s);
            if (lane < 4 && cx < w8) p8[((long long)(t - 1) * th + cy) * w8 + cx] = s * inv;
        }
    }
}
// the same p8 maps from frames that already are in the pool
DD_API void dd_pool_p8(const uchar4* pool, int cap, int slot0, int T, int H, int W, float* p8, cudaStream_t stream) {
    pool_p8<<<ceil_div(((W + 31) / 32) * ((H + 7) / 8), 4), 128, 0, stream>>>(pool, cap, slot0, T, H, W, p8);
    DD_CHECK(cudaGetLastError());
}

// labels.to_grid: adaptive max pooling to a grid with at most as many rows, nearest otherwise
__global__ void to_grid(const half* m, half* o, int P, int mh, int mw, int gh, int gw) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)P * gh * gw) return;
    const int x = i % gw, y = i / gw % gh, t = i / gw / gh;
    const half* s = m + (long long)t * mh * mw;
    if (mh >= gh) {
        float v = -1e9f;
        for (int a = y * mh / gh; a < ((y + 1) * mh + gh - 1) / gh; a++)
            for (int b = x * mw / gw; b < ((x + 1) * mw + gw - 1) / gw; b++) v = fmaxf(v, (float)s[a * mw + b]);
        o[i] = v;
    } else o[i] = s[min((int)(y * ((float)mh / gh)), mh - 1) * mw + min((int)(x * ((float)mw / gw)), mw - 1)];
}

// label of a pair whose reference lies further back: sum of all steps where that proves "duplicate", undecided where it does not;
// a cell that changed in the last step stays changed
__device__ __forceinline__ float far_label(float before, float last) { return last > T_HI ? last : fminf(before + last, fmaxf(last, FAR_CAP)); }

// One block per frame pair. master < 0 marks a pair without labels: it gets -1 and cuts the history.
__global__ void encode_labels(const float* p8, const half* M, half* L, int lcap, int l0, int H, int W) {
    const int t = blockIdx.x, gh = (H + 15) / 16, gw = (W + 15) / 16, h8 = (H + 7) / 8, w8 = (W + 7) / 8, G = gh * gw;
    const half* m = M + (long long)t * G;
    const float* p = p8 + (long long)t * h8 * w8;
    half* out = L + (long long)((l0 + t) % lcap) * G;
    int nh = 0;                                                  // usable history pairs
    while (nh < PEND_AGE && t - nh - 1 >= 0 && (float)m[-(long long)(nh + 1) * G] >= 0) nh++;
    for (int c = threadIdx.x; c < G; c += blockDim.x) {
        const int y = c / gw, x = c % gw;
        const float v = m[c];
        if (v < 0) { out[c] = -1.0f; continue; }
        float r = 0;                                             // encode_rms: largest 16x16 window (stride 8) that touches the cell
        for (int a = max(2 * y - 1, 0); a <= min(2 * y + 1, h8 - 2); a++)
            for (int b = max(2 * x - 1, 0); b <= min(2 * x + 1, w8 - 2); b++) r = fmaxf(r, p[a * w8 + b] + p[a * w8 + b + 1] + p[(a + 1) * w8 + b] + p[(a + 1) * w8 + b + 1]);
        r = sqrtf(0.25f * r);
        float o = v;
        if (v > T_HI) { if (r < SHOWN_FRAC * fminf(v, 8.0f)) o = U_VALUE; }
        else if (r >= ARRIVE_MIN) {
            bool recent = false;
            for (int k = 1; k <= nh && !recent; k++)
                for (int a = max(y - 1, 0); a <= min(y + 1, gh - 1); a++)
                    for (int b = max(x - 1, 0); b <= min(x + 1, gw - 1); b++) recent |= (float)m[a * gw + b - (long long)k * G] > T_HI;
            if (recent) o = fmaxf(o, U_VALUE);
        }
        out[c] = o;
    }
}
// mx[t][k]: maximum of the label map of the pair (frame t-k, frame t+1); k = 0 is the plain neighbour pair, -1 = outside the run
__global__ void label_maxima(const half* L, int lcap, int l0, int G, int K, float* mx) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float sm[8][32];
    float best[32];
    for (int k = 0; k < K; k++) best[k] = -1.0f;
    const int d = min(K, t + 1);
    for (int c = tid; c < G; c += blockDim.x) {
        const float last = L[(long long)((l0 + t) % lcap) * G + c];
        best[0] = fmaxf(best[0], last);
        float sum = 0;
        for (int k = 1; k < d; k++) {
            sum += (float)L[(long long)((l0 + t - k) % lcap) * G + c];
            best[k] = fmaxf(best[k], far_label(sum, last));
        }
    }
    for (int k = 0; k < K; k++) {
        float v = best[k];
        for (int s = 1; s < 32; s *= 2) v = fmaxf(v, __shfl_xor_sync(~0u, v, s));
        if ((tid & 31) == k) sm[tid >> 5][k] = v;
    }
    __syncthreads();
    if (tid < K) {
        float v = sm[0][tid];
        for (int w = 1; w < 8; w++) v = fmaxf(v, sm[w][tid]);
        mx[t * K + tid] = v;
    }
}
// P frame pairs in time order. master: fp16 [P][mh][mw] on any grid (resampled into scratch, P*gh*gw halves, when it differs).
// labels: fp16 [lcap][gh][gw], pair t is written to slot (l0 + t) % lcap. mx: float [P][K], K <= 32 (see label_maxima).
DD_API void dd_encode_labels(const float* p8, const half* master, int mh, int mw, half* labels, int lcap, int l0, float* mx, int K, int P, int H, int W, void* scratch,
                             cudaStream_t stream) {
    const int gh = ceil_div(H, 16), gw = ceil_div(W, 16);
    if (mh != gh || mw != gw) {
        to_grid<<<ceil_div(P * gh * gw, 256), 256, 0, stream>>>(master, (half*)scratch, P, mh, mw, gh, gw);
        master = (const half*)scratch;
    }
    encode_labels<<<P, 256, 0, stream>>>(p8, master, labels, lcap, l0, H, W);
    label_maxima<<<P, 256, 0, stream>>>(labels, lcap, l0, gh * gw, K, mx);
    DD_CHECK(cudaGetLastError());
}

// list[i] = {dst slot, label slot of the last step, number of steps, -}: writes the label map of a far pair to labels[dst]
__global__ void far_labels(half* L, int ring, const int4* list, int n, int G) {
    const int4 q = list[blockIdx.x];
    for (int c = threadIdx.x; c < G; c += blockDim.x) {
        float sum = 0;
        for (int k = 1; k < q.z; k++) sum += (float)L[(long long)((q.y - k + ring) % ring) * G + c];
        L[(long long)q.x * G + c] = far_label(sum, L[(long long)q.y * G + c]);
    }
}
DD_API void dd_far_labels(half* labels, int ring, const int* list, int n, int gh, int gw, cudaStream_t stream) {
    if (n > 0) far_labels<<<n, 256, 0, stream>>>(labels, ring, (const int4*)list, n, gh * gw);
    DD_CHECK(cudaGetLastError());
}

// ---- 4. consensus ----------------------------------------------------------------------------------------------------------
constexpr int MAX_E = 32;
struct Firsts { int s[MAX_E]; };
// per 8x8 cell: mean luma cross power c8, SUM of the chroma cross power cc, signed mean difference m of every encode
__global__ void consensus_cells(const uchar4* pool, Firsts first, int E, int P, int H, int W, float* c8, float* cc, float* m) {
    const int lane = threadIdx.x & 31, id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int tw = (W + 31) / 32, h8 = (H + 7) / 8, w8 = (W + 7) / 8, tiles = tw * h8;
    if (id >= tiles * P) return;
    const int t = id / tiles, tile = id % tiles, cy = tile / tw, cx = (tile % tw) * 4 + (lane & 3), y = cy * 8 + (lane >> 2), x0 = cx * 8, n = y < H ? min(8, W - x0) : 0;
    const float inv = cx < w8 ? 1.0f / cell_count(cy, cx, H, W) : 0.0f;
    const bool vec = n == 8 && (W & 3) == 0;
    const long long row = (long long)y * W + x0, S = (long long)H * W;
    float s1[8] = {}, u1[8] = {}, v1[8] = {}, s2 = 0, k2 = 0;
    for (int e = 0; e < E; e++) {
        float sum = 0;
        if (n > 0) {
            alignas(16) uchar4 a[8], b[8];
            const uchar4* p = pool + (first.s[e] + t) * S + row;
            load8(p, vec, n, a);
            load8(p + S, vec, n, b);
            for (int i = 0; i < 8; i++) {
                const float dr = (float)((int)b[i].x - a[i].x), dg = (float)((int)b[i].y - a[i].y), db = (float)((int)b[i].z - a[i].z);
                const float d = 0.299f * dr + 0.587f * dg + 0.114f * db, du = 0.5f * (db - d), dv = 0.5f * (dr - d);
                s1[i] += d; u1[i] += du; v1[i] += dv;
                s2 += d * d; k2 += du * du + dv * dv; sum += d;
            }
        }
        sum = cell_sum(sum);
        if (lane < 4 && cx < w8) m[(((long long)t * E + e) * h8 + cy) * w8 + cx] = sum * inv;
    }
    float a = -s2, b = -k2;
    for (int i = 0; i < 8; i++) { a += s1[i] * s1[i]; b += u1[i] * u1[i] + v1[i] * v1[i]; }
    const float q = 1.0f / (E * (E - 1));
    a = cell_sum(a) * q; b = cell_sum(b) * q;
    if (lane < 4 && cx < w8) { c8[((long long)t * h8 + cy) * w8 + cx] = a * inv; cc[((long long)t * h8 + cy) * w8 + cx] = b; }
}
static __host__ __device__ int lf_size(int n8) { int o = (n8 - 8 + 3) / 4 + 1; return (o - 1) * 4 >= n8 ? o - 1 : o; }      // avg_pool2d(8, 4, ceil_mode)
__global__ void consensus_lf(const float* m, int E, int P, int h8, int w8, float* lf) {
    const int hl = lf_size(h8), wl = lf_size(w8), i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * hl * wl) return;
    const int x = i % wl, y = i / wl % hl, t = i / wl / hl, y1 = min(4 * y + 8, h8), x1 = min(4 * x + 8, w8);
    const float inv = 1.0f / ((y1 - 4 * y) * (x1 - 4 * x));
    float t1 = 0, t2 = 0;
    for (int e = 0; e < E; e++) {
        const float* p = m + ((long long)t * E + e) * h8 * w8;
        float s = 0;
        for (int a = 4 * y; a < y1; a++) for (int b = 4 * x; b < x1; b++) s += p[a * w8 + b];
        s *= inv; t1 += s; t2 += s * s;
    }
    lf[i] = (t1 * t1 - t2) / (E * (E - 1));
}
__global__ void consensus_cc16(const float* cc, int P, int H, int W, float* cc16) {
    const int gh = (H + 15) / 16, gw = (W + 15) / 16, h8 = (H + 7) / 8, w8 = (W + 7) / 8, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * gh * gw) return;
    const int x = i % gw, y = i / gw % gh, t = i / gw / gh;
    const float* p = cc + (long long)t * h8 * w8;
    float s = 0;
    for (int a = 2 * y; a < min(2 * y + 2, h8); a++) for (int b = 2 * x; b < min(2 * x + 2, w8); b++) s += p[a * w8 + b];
    cc16[i] = s / (min(16, H - 16 * y) * min(16, W - 16 * x));
}
__global__ void consensus_maps(const float* c8, const float* lf, const float* cc16, int P, int H, int W, half* cells, half* strength) {
    const int gh = (H + 15) / 16, gw = (W + 15) / 16, h8 = (H + 7) / 8, w8 = (W + 7) / 8, hl = lf_size(h8), wl = lf_size(w8), h = h8 / 2, w = w8 / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P * h * w) return;
    const int x = i % w, y = i / w % h, t = i / w / h;
    const float *p = c8 + (long long)t * h8 * w8, *q = cc16 + (long long)t * gh * gw, *l = lf + (long long)t * hl * wl;
    float v[3] = {0, 0, 0};
    for (int a = max(2 * y - 1, 0); a <= min(2 * y + 1, h8 - 2); a++)
        for (int b = max(2 * x - 1, 0); b <= min(2 * x + 1, w8 - 2); b++) v[0] = fmaxf(v[0], 0.25f * (p[a * w8 + b] + p[a * w8 + b + 1] + p[(a + 1) * w8 + b] + p[(a + 1) * w8 + b + 1]));
    for (int a = 0; a < 2; a++)                                  // the 64 px windows that contain the cell
        for (int b = 0; b < 2; b++) v[1] = fmaxf(v[1], l[min(max(y - 2 * a, 0) / 2, hl - 1) * wl + min(max(x - 2 * b, 0) / 2, wl - 1)]);
    for (int a = max(y - 1, 0); a <= min(y + 1, gh - 1); a++)
        for (int b = max(x - 1, 0); b <= min(x + 1, gw - 1); b++) v[2] = fmaxf(v[2], q[a * gw + b]);
    float c[3];
    for (int k = 0; k < 3; k++) {
        const half r = sqrtf(v[k]);
        c[k] = r;
        if (cells) cells[((long long)(t * 3 + k) * h + y) * w + x] = r;
    }
    const float e = fmaxf(fmaxf(c[0], K_LF * c[1]), K_CHROMA * c[2]);
    if (strength) strength[i] = e <= T_HI && e >= T_LO ? fmaxf(e, 0.5f * (T_LO + T_HI)) : e;      // labels.final_maps
}
// frames of encode e: slots first[e] .. first[e] + P of pool (host array, E <= 32). Outputs per pair t = 0..P-1 (frame t -> t+1):
// c8 float [P][h8][w8], lf float [P][hl][wl], cc16 float [P][gh][gw] (each may be null: kept in scratch only),
// cells fp16 [P][3][h8/2][w8/2] (may be null), strength fp16 [P][h8/2][w8/2] = labels.final_maps
DD_API long long dd_consensus_scratch(int E, int P, int H, int W) {
    const long long h8 = ceil_div(H, 8), w8 = ceil_div(W, 8);
    return P * (h8 * w8 * (E + 2) + lf_size(h8) * lf_size(w8) + (long long)ceil_div(H, 16) * ceil_div(W, 16)) * sizeof(float);
}
DD_API void dd_consensus(const uchar4* pool, const int* first, int E, int P, int H, int W, float* c8, float* lf, float* cc16, half* cells, half* strength, void* scratch,
                         cudaStream_t stream) {
    if (E < 2 || E > MAX_E) { std::fprintf(stderr, "dd_consensus: %d encodes (2..%d)\n", E, MAX_E); return; }
    Firsts f{};
    for (int e = 0; e < E; e++) f.s[e] = first[e];
    const int h8 = ceil_div(H, 8), w8 = ceil_div(W, 8), n8 = P * h8 * w8, nl = P * lf_size(h8) * lf_size(w8), ng = P * ceil_div(H, 16) * ceil_div(W, 16);
    float *m = (float*)scratch, *cc = m + (long long)n8 * E, *s = cc + n8;
    if (!c8) c8 = s;
    s += n8;
    if (!lf) lf = s;
    s += nl;
    if (!cc16) cc16 = s;
    consensus_cells<<<ceil_div(((W + 31) / 32) * h8 * P, 4), 128, 0, stream>>>(pool, f, E, P, H, W, c8, cc, m);
    consensus_lf<<<ceil_div(nl, 128), 128, 0, stream>>>(m, E, P, h8, w8, lf);
    consensus_cc16<<<ceil_div(ng, 128), 128, 0, stream>>>(cc, P, H, W, cc16);
    consensus_maps<<<ceil_div(P * (h8 / 2) * (w8 / 2), 128), 128, 0, stream>>>(c8, lf, cc16, P, H, W, cells, strength);
    DD_CHECK(cudaGetLastError());
}
