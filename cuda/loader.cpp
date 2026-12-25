// Multi-threaded video segment decoder for training: files -> native planes in a pinned host arena.
//
// A pool of threads takes jobs {file, first frame index n0, number of frames T, index offset} from a queue. Every
// thread decodes one file with a single-threaded libavcodec decoder, starting at the keyframe at or before n0, and
// writes the frames as tightly packed planes (Y, U, V; 8 bit or 10 bit little endian in 16 bit words, exactly what
// the decoder produced: no colour conversion, no scaling) into chunks of an arena the caller owns. A chunk holds up
// to `chunk` consecutive frames; it is published as soon as it is full, so long jobs stream.
// Frame index of a picture: n = round_half_even(pts * time_base * fps) + offset, the rule of dedup/data.py Reader.
// Frames of one chunk are always consecutive: a missing index closes the chunk early and opens the next one.
// Optional NVDEC workers take the pending jobs that cost the CPU most; their output has the same layout.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}
#include <cuda.h>                       // types only; libcuda is opened with dlopen, and only when NVDEC is asked for
#include <libavutil/hwcontext_cuda.h>

#include <dlfcn.h>
#include <immintrin.h>
#include <malloc.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define DD_API extern "C" __attribute__((visibility("default")))

// ---- interface structures (mirrored in dedup/loader.py) ----------------------------------------------
enum { DD_OK = 0, DD_E_OPEN = 1, DD_E_STREAM = 2, DD_E_CODEC = 3, DD_E_FORMAT = 4, DD_E_DECODE = 5, DD_E_NOFRAMES = 6, DD_E_SIZE = 7, DD_E_STOP = 8 };

struct dd_chunk {
    int64_t offset;       // byte offset of the first frame in the arena
    int64_t tag;          // the caller's tag of the job
    int64_t job;          // serial number of the job
    int32_t frame_bytes;  // bytes per frame; planes Y (w*h), U, V ((w+1)/2 * (h+1)/2 each) samples, no padding
    int32_t n0;           // frame index of the first frame
    int32_t count;        // number of consecutive frames (0: only reports the end of a job)
    int32_t fresh;        // the last `fresh` frames are new, those before them repeat the previous chunk's tail
    int32_t width, height;
    int32_t bits;         // 8 or 10; 10 bit samples are 16 bit little endian words
    int32_t codec;        // 0 h264, 1 hevc, 2 vp9, 3 av1, 4 other
    int32_t colorspace, range;  // AVCOL_SPC_*, AVCOL_RANGE_* as signalled
    int32_t index;        // chunk number inside the job
    int32_t last;         // 1: last chunk of its job
    int32_t err;          // DD_E_*; frames in the chunk are valid even when set
    int32_t hw;           // 1: decoded by NVDEC
};

struct dd_stats {
    int64_t jobs, decoded, emitted, bytes, errors;       // decoded: packets sent to decoders, emitted: new frames published
    int64_t hw_jobs, hw_decoded, hw_emitted;
    int64_t busy_us, wait_us, hw_busy_us, hw_wait_us;    // time in jobs, and the part of it spent waiting for arena space
    int64_t open_us;                                     // time spent opening files and decoders
    int64_t hw_fallback;                                 // jobs NVDEC could not decode; done in software by the same thread
    int64_t read_us, pack_us;                            // share of busy_us + hw_busy_us: reading packets, copying planes into the arena
};

struct dd_info {
    double fps;
    int32_t width, height, bits, codec, first, frames, n_key, err, colorspace, range;
    int32_t frame_kb;     // average size of a coded frame in units of 1/16 kB
};

static int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- per-file information, gathered once per process ---------------------------------------------------
struct FileInfo {
    AVCodecParameters* par = nullptr;
    int stream = -1, err = DD_OK;
    double fps = 0, tb = 0;
    AVRational tbq{0, 1};
    std::vector<int64_t> key_pts;       // stream time base, ascending
    std::vector<int32_t> key_n;         // frame index without offset
    double duration = 0;
    int64_t bytes = 0;
    ~FileInfo() { avcodec_parameters_free(&par); }
};

static std::mutex g_info_mx;
static std::unordered_map<std::string, std::shared_ptr<FileInfo>> g_info;

static inline int frame_index(int64_t pts, double tb, double fps) { return (int)std::nearbyint((double)pts * tb * fps); }

// Opens the file. The expensive stream analysis runs only the first time; later opens reuse its codec parameters.
static AVFormatContext* open_file(const std::string& path, std::shared_ptr<FileInfo>& info) {
    {
        std::lock_guard<std::mutex> l(g_info_mx);
        auto it = g_info.find(path);
        if (it != g_info.end()) info = it->second;
    }
    AVFormatContext* fc = nullptr;
    if (avformat_open_input(&fc, path.c_str(), nullptr, nullptr) < 0) {
        auto bad = std::make_shared<FileInfo>(); bad->err = DD_E_OPEN; info = bad;      // not cached: the file may appear later
        return nullptr;
    }
    if (info && (info->err || info->stream < (int)fc->nb_streams)) {
        if (info->err) { avformat_close_input(&fc); return nullptr; }
        return fc;
    }
    auto fi = std::make_shared<FileInfo>();
    int s = -1;
    if (avformat_find_stream_info(fc, nullptr) < 0 || (s = av_find_best_stream(fc, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0)) < 0) fi->err = DD_E_STREAM;
    else {
        AVStream* st = fc->streams[s];
        AVRational r = st->avg_frame_rate.num ? st->avg_frame_rate : av_guess_frame_rate(fc, st, nullptr);
        fi->stream = s; fi->tbq = st->time_base;
        fi->tb = (double)st->time_base.num / st->time_base.den;
        fi->fps = r.den ? (double)r.num / r.den : 0;
        fi->par = avcodec_parameters_alloc();
        avcodec_parameters_copy(fi->par, st->codecpar);
        fi->duration = fc->duration > 0 ? fc->duration / (double)AV_TIME_BASE : 0;
        fi->bytes = fc->pb ? avio_size(fc->pb) : 0;
        if (fi->fps <= 0) fi->err = DD_E_STREAM;
        av_seek_frame(fc, s, 0, AVSEEK_FLAG_BACKWARD);                                  // makes the demuxer read its index
        int ne = avformat_index_get_entries_count(st);
        for (int i = 0; i < ne; i++) {
            const AVIndexEntry* e = avformat_index_get_entry(st, i);
            if (e && (e->flags & AVINDEX_KEYFRAME) && e->timestamp != AV_NOPTS_VALUE) fi->key_pts.push_back(e->timestamp);
        }
        std::sort(fi->key_pts.begin(), fi->key_pts.end());
        fi->key_pts.erase(std::unique(fi->key_pts.begin(), fi->key_pts.end()), fi->key_pts.end());
        for (int64_t p : fi->key_pts) fi->key_n.push_back(frame_index(p, fi->tb, fi->fps));
    }
    info = fi;
    {
        std::lock_guard<std::mutex> l(g_info_mx);
        g_info[path] = fi;
    }
    if (fi->err) { avformat_close_input(&fc); return nullptr; }
    return fc;
}

static int codec_class(AVCodecID id) {
    switch (id) { case AV_CODEC_ID_H264: return 0; case AV_CODEC_ID_HEVC: return 1; case AV_CODEC_ID_VP9: return 2; case AV_CODEC_ID_AV1: return 3; default: return 4; }
}

static int bits_of(int fmt) { return fmt == AV_PIX_FMT_YUV420P || fmt == AV_PIX_FMT_YUVJ420P ? 8 : fmt == AV_PIX_FMT_YUV420P10LE ? 10 : 0; }

// ---- arena: first-fit allocator with first-come first-served waiting -------------------------------------
class Arena {
public:
    Arena(uint8_t* base, int64_t size) : base(base), size(size) { if (size > 0) free_[0] = size; }
    int64_t alloc(int64_t want, const std::atomic<bool>& stop, int64_t* waited) {
        want = (want + 4095) & ~int64_t(4095);
        if (want > size) return -2;
        std::unique_lock<std::mutex> l(mx);
        int64_t me = next_ticket++, t0 = 0, off = -1;
        for (;;) {
            if (stop) break;
            if (me == serving && (off = take(want)) >= 0) break;
            if (!t0) t0 = now_us();
            cv.wait_for(l, std::chrono::milliseconds(100));
        }
        if (off >= 0) used[off] = want;
        // tickets are served strictly in order; on stop everybody leaves
        if (me == serving) serving++;
        if (t0) { *waited += now_us() - t0; }
        l.unlock(); cv.notify_all();
        return off;
    }
    void release(int64_t off) {
        {
            std::lock_guard<std::mutex> l(mx);
            auto u = used.find(off);
            if (u == used.end()) return;
            int64_t n = u->second; used.erase(u);
            auto it = free_.emplace(off, n).first;
            auto nx = std::next(it);
            if (nx != free_.end() && it->first + it->second == nx->first) { it->second += nx->second; free_.erase(nx); }
            if (it != free_.begin()) { auto pv = std::prev(it); if (pv->first + pv->second == it->first) { pv->second += it->second; free_.erase(it); } }
        }
        cv.notify_all();
    }
    int64_t in_use() { std::lock_guard<std::mutex> l(mx); int64_t s = 0; for (auto& u : used) s += u.second; return s; }
    uint8_t* const base; const int64_t size;
    std::condition_variable cv;
private:
    int64_t take(int64_t want) {
        for (auto it = free_.begin(); it != free_.end(); ++it)
            if (it->second >= want) {
                int64_t off = it->first, rest = it->second - want;
                free_.erase(it);
                if (rest) free_[off + want] = rest;
                return off;
            }
        return -1;
    }
    std::mutex mx;
    std::map<int64_t, int64_t> free_;
    std::unordered_map<int64_t, int64_t> used;
    int64_t next_ticket = 0, serving = 0;
};

// ---- CUDA functions for the NVDEC workers ------------------------------------------------------------------
struct Cuda {
    decltype(&cuInit) Init; decltype(&cuDeviceGet) DeviceGet; CUresult (*Retain)(CUcontext*, CUdevice);
    CUresult (*Push)(CUcontext); CUresult (*Pop)(CUcontext*); decltype(&cuStreamCreate) StreamCreate; CUresult (*StreamDestroy)(CUstream);
    bool ok = false;
    Cuda() {
        void* h = dlopen("libcuda.so.1", RTLD_NOW);
        if (!h) return;
        Init = (decltype(Init))dlsym(h, "cuInit"); DeviceGet = (decltype(DeviceGet))dlsym(h, "cuDeviceGet");
        Retain = (decltype(Retain))dlsym(h, "cuDevicePrimaryCtxRetain");
        Push = (decltype(Push))dlsym(h, "cuCtxPushCurrent_v2"); Pop = (decltype(Pop))dlsym(h, "cuCtxPopCurrent_v2");
        StreamCreate = (decltype(StreamCreate))dlsym(h, "cuStreamCreate"); StreamDestroy = (decltype(StreamDestroy))dlsym(h, "cuStreamDestroy_v2");
        ok = Init && DeviceGet && Retain && Push && Pop && StreamCreate && StreamDestroy && Init(0) == CUDA_SUCCESS;
    }
};

static enum AVPixelFormat pick_cuda(AVCodecContext*, const enum AVPixelFormat* f) {
    for (; *f != AV_PIX_FMT_NONE; f++) if (*f == AV_PIX_FMT_CUDA) return *f;
    return AV_PIX_FMT_NONE;
}

static void no_free(void*, uint8_t*) {}

// ---- loader ------------------------------------------------------------------------------------------------
struct Job { std::string path; int n0, T, offset; int64_t tag, id; float cost; };

class Loader {
public:
    Loader(void* base, int64_t size, int threads, int hw, int nice_, int chunk, int overlap, int device)
        : arena((uint8_t*)base, size), nice_(nice_), chunk(std::max(chunk, 2)), overlap(std::min(std::max(overlap, 0), std::max(chunk, 2) - 1)), device(device) {
        for (int i = 0; i < threads; i++) pool.emplace_back([this] { run(false); });
        for (int i = 0; i < hw; i++) pool.emplace_back([this] { run(true); });
    }
    ~Loader() {
        { std::lock_guard<std::mutex> l(q_mx); stop = true; }          // under the lock: a worker between its check and its wait would miss the wakeup
        q_cv.notify_all(); out_cv.notify_all(); arena.cv.notify_all(); room_cv.notify_all();
        for (auto& t : pool) t.join();
    }
    int64_t submit(const char* path, int n0, int T, int offset, int64_t tag, float cost) {
        int64_t id;
        { std::lock_guard<std::mutex> l(q_mx); id = next_job++; q.push_back({path, n0, T, offset, tag, id, cost}); }
        q_cv.notify_all();
        return id;
    }
    // waits until fewer than `depth` jobs are waiting; returns the number of waiting jobs
    int wait_room(int depth, int ms) {
        std::unique_lock<std::mutex> l(q_mx);
        room_cv.wait_for(l, std::chrono::milliseconds(ms), [&] { return stop || (int)q.size() < depth; });
        return (int)q.size();
    }
    int poll(dd_chunk* out, int max, int ms) {
        std::unique_lock<std::mutex> l(out_mx);
        if (ms > 0) out_cv.wait_for(l, std::chrono::milliseconds(ms), [&] { return stop || !ready.empty(); });
        int n = 0;
        while (n < max && !ready.empty()) { out[n++] = ready.front(); ready.pop_front(); }
        return n;
    }
    int ready_count() { std::lock_guard<std::mutex> l(out_mx); return (int)ready.size(); }
    void stats(dd_stats* s) {
        s->jobs = c_jobs; s->decoded = c_dec; s->emitted = c_emit; s->bytes = c_bytes; s->errors = c_err; s->hw_jobs = c_hjobs; s->hw_decoded = c_hdec;
        s->hw_emitted = c_hemit; s->busy_us = c_busy; s->wait_us = c_wait; s->hw_busy_us = c_hbusy; s->hw_wait_us = c_hwait; s->open_us = c_open; s->hw_fallback = c_hfall; s->read_us = c_read; s->pack_us = c_pack;
    }
    Arena arena;

private:
    struct Hw { AVBufferRef* dev = nullptr; CUcontext ctx = nullptr; CUstream stream = nullptr; int64_t stage = -1; };
    static constexpr int64_t STAGE = 8 << 20;

    static Cuda& cuda() { static Cuda c; return c; }

    bool hw_init(Hw& h) {
        Cuda& c = cuda(); CUdevice d;
        if (!c.ok || c.DeviceGet(&d, device) != CUDA_SUCCESS || c.Retain(&h.ctx, d) != CUDA_SUCCESS) return false;
        // own non-blocking stream: on the default stream every copy would queue behind the training kernels
        c.Push(h.ctx); CUcontext x; CUresult r = c.StreamCreate(&h.stream, CU_STREAM_NON_BLOCKING); c.Pop(&x);
        if (r != CUDA_SUCCESS) return false;
        h.dev = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
        if (!h.dev) return false;
        auto* cu = (AVCUDADeviceContext*)((AVHWDeviceContext*)h.dev->data)->hwctx;
        cu->cuda_ctx = h.ctx; cu->stream = h.stream;
        if (av_hwdevice_ctx_init(h.dev) < 0) return false;
        int64_t w = 0; h.stage = arena.alloc(STAGE, stop, &w);
        return h.stage >= 0;
    }

    void run(bool hw) {
        pthread_setname_np(pthread_self(), hw ? "dd-nvdec" : "dd-decode");
        if (nice_) setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), nice_);
        Hw h;
        if (hw && !hw_init(h)) { hw_failed++; return; }
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> l(q_mx);
                std::deque<Job>::iterator it;
                q_cv.wait(l, [&] {
                    if (stop) return true;
                    it = q.begin();
                    if (hw) {                          // the job that costs the CPU most; cost < 0: NVDEC cannot decode it
                        for (auto k = q.begin(); k != q.end(); ++k) if (k->cost > it->cost) it = k;
                        return it != q.end() && it->cost >= 0;
                    }
                    return it != q.end();
                });
                if (stop) break;
                j = std::move(*it); q.erase(it);
            }
            room_cv.notify_all();
            int64_t t0 = now_us(), waited = 0;
            if (!decode(j, hw ? &h : nullptr, waited)) { c_hfall++; decode(j, nullptr, waited); }
            (hw ? c_hbusy : c_busy) += now_us() - t0; (hw ? c_hwait : c_wait) += waited; (hw ? c_hjobs : c_jobs)++;
        }
        if (h.stage >= 0) arena.release(h.stage);
        av_buffer_unref(&h.dev);
        if (h.stream) { CUcontext x; cuda().Push(h.ctx); cuda().StreamDestroy(h.stream); cuda().Pop(&x); }
    }

    void publish(const dd_chunk& c) {
        { std::lock_guard<std::mutex> l(out_mx); ready.push_back(c); }
        out_cv.notify_one();
    }

    // Rows of n bytes (a multiple of 64) to a 64 byte aligned destination with streaming stores: the arena is only read by the GPU, so its lines
    // need not be fetched into the caches first. That saves a third of the memory traffic of the copy.
    static void stream_rows(uint8_t* d, const uint8_t* s, ptrdiff_t ls, size_t n, int h) {
        for (int y = 0; y < h; y++, s += ls)
            for (size_t i = 0; i < n; i += 64, d += 64) {
                __m256i a = _mm256_loadu_si256((const __m256i*)(s + i)), b = _mm256_loadu_si256((const __m256i*)(s + i + 32));
                _mm256_stream_si256((__m256i*)d, a); _mm256_stream_si256((__m256i*)(d + 32), b);
            }
        _mm_sfence();
    }

    // one plane set of a software frame -> packed
    static void pack(uint8_t* dst, const AVFrame* f, int bps) {
        for (int p = 0; p < 3; p++) {
            int w = (p ? (f->width + 1) >> 1 : f->width) * bps, h = p ? (f->height + 1) >> 1 : f->height;
            const uint8_t* s = f->data[p]; ptrdiff_t ls = f->linesize[p];
            if (!((uintptr_t)dst & 63) && !(w & 63)) { stream_rows(dst, s, ls, w, h); dst += (size_t)w * h; }
            else if (ls == w) { memcpy(dst, s, (size_t)w * h); dst += (size_t)w * h; }
            else for (int y = 0; y < h; y++, s += ls, dst += w) memcpy(dst, s, w);
        }
    }

    // NVDEC surface (NV12 / P010) -> packed planar; luma goes straight into the arena, chroma through a staging buffer
    bool pack_hw(uint8_t* dst, const AVFrame* f, int bits, Hw& h) {
        int bps = bits > 8 ? 2 : 1, w = f->width, ht = f->height, cw = (w + 1) >> 1, ch = (ht + 1) >> 1;
        if ((int64_t)cw * 2 * bps * ch > STAGE) return false;
        uint8_t* st = arena.base + h.stage;
        AVFrame* o = av_frame_alloc();
        o->format = bits > 8 ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12; o->width = w; o->height = ht;
        o->data[0] = dst; o->linesize[0] = w * bps; o->data[1] = st; o->linesize[1] = cw * 2 * bps;
        o->buf[0] = av_buffer_create(dst, (size_t)w * ht * bps, no_free, nullptr, 0);
        int r = av_hwframe_transfer_data(o, f, 0);
        av_frame_free(&o);
        if (r < 0) return false;
        int64_t n = (int64_t)cw * ch;
        if (bits == 8) {
            uint8_t *__restrict u = dst + (size_t)w * ht, *__restrict v = u + n; const uint8_t* __restrict s = st;
            for (int64_t i = 0; i < n; i++) { u[i] = s[2 * i]; v[i] = s[2 * i + 1]; }
        } else {
            uint16_t* __restrict y = (uint16_t*)dst; int64_t ny = (int64_t)w * ht;
            for (int64_t i = 0; i < ny; i++) y[i] >>= 6;
            uint16_t *__restrict u = (uint16_t*)dst + ny, *__restrict v = u + n; const uint16_t* __restrict s = (const uint16_t*)st;
            for (int64_t i = 0; i < n; i++) { u[i] = s[2 * i] >> 6; v[i] = s[2 * i + 1] >> 6; }
        }
        return true;
    }

    // false: NVDEC could not decode the file and nothing was published, the caller decodes it in software
    bool decode(const Job& j, Hw* hw, int64_t& waited) {
        dd_chunk c{}; c.tag = j.tag; c.job = j.id; c.offset = -1; c.hw = hw != nullptr;
        int64_t t0 = now_us();
        std::shared_ptr<FileInfo> fi;
        AVFormatContext* fc = open_file(j.path, fi);
        AVCodecContext* cc = nullptr;
        AVPacket* pkt = nullptr; AVFrame* fr = nullptr;
        std::vector<AVFrame*> tail;                    // last `overlap` frames of the previous chunk (references, no copies)
        int err = DD_OK, bits = 0, prev_n = 0, chunk_no = 0, cap = 0, w0 = 0, h0 = 0, new_from = 0, total = 0;
        bool have_prev = false, done = false;
        int64_t ndec = 0, nemit = 0, t_read = 0, t_pack = 0;
        const int end = j.n0 + j.T;

        auto flush = [&](bool last) {                  // publish the open chunk
            c.last = last; c.err = err; c.index = chunk_no++; c.fresh = c.count - new_from;
            nemit += c.fresh; c_bytes += (int64_t)c.count * c.frame_bytes;
            publish(c);
            c.offset = -1; c.count = 0; new_from = 0;
        };
        auto put = [&](const AVFrame* f) -> bool {     // append a frame to the open chunk
            uint8_t* dst = arena.base + c.offset + (int64_t)c.count * c.frame_bytes;
            int64_t tp = now_us();
            if (hw) { if (!pack_hw(dst, f, bits, *hw)) { err = DD_E_DECODE; return false; } }
            else pack(dst, f, bits > 8 ? 2 : 1);
            t_pack += now_us() - tp;
            c.count++;
            return true;
        };

        if (!fc) { err = fi ? fi->err : DD_E_OPEN; goto out; }
        if (hw && ((fi->par->width | fi->par->height) & 1)) { err = DD_E_FORMAT; goto out; }       // NVDEC surfaces are rounded up to even sizes: use software
        {
            const AVCodec* dec = hw && fi->par->codec_id == AV_CODEC_ID_AV1 ? avcodec_find_decoder_by_name("av1") : avcodec_find_decoder(fi->par->codec_id);
            if (!dec || !(cc = avcodec_alloc_context3(dec)) || avcodec_parameters_to_context(cc, fi->par) < 0) { err = DD_E_CODEC; goto out; }
            cc->pkt_timebase = fi->tbq; cc->thread_count = 1; cc->thread_type = 0;
            if (hw) { cc->hw_device_ctx = av_buffer_ref(hw->dev); cc->get_format = pick_cuda; cc->extra_hw_frames = overlap + 2; }
            if (avcodec_open2(cc, dec, nullptr) < 0) { err = DD_E_CODEC; goto out; }
        }
        for (unsigned i = 0; i < fc->nb_streams; i++) fc->streams[i]->discard = (int)i == fi->stream ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
        {
            // the last keyframe at or before the first wanted frame
            int want = j.n0 - j.offset; int64_t ts = 0;
            auto it = std::upper_bound(fi->key_n.begin(), fi->key_n.end(), want);
            if (it != fi->key_n.begin()) ts = fi->key_pts[it - fi->key_n.begin() - 1];
            else if (!fi->key_n.empty()) ts = fi->key_pts[0];
            else ts = (int64_t)(std::max((want) / fi->fps - 0.05, 0.0) / fi->tb);
            av_seek_frame(fc, fi->stream, ts, AVSEEK_FLAG_BACKWARD);
        }
        pkt = av_packet_alloc(); fr = av_frame_alloc();
        c.codec = codec_class(fi->par->codec_id); c.colorspace = fi->par->color_space; c.range = fi->par->color_range;
        c_open += now_us() - t0;
        for (bool eof = false; !done && !eof && !stop;) {
            int64_t tr = now_us();
            int r = av_read_frame(fc, pkt);
            t_read += now_us() - tr;
            if (r < 0) { eof = true; r = avcodec_send_packet(cc, nullptr); }
            else {
                if (pkt->stream_index != fi->stream) { av_packet_unref(pkt); continue; }
                r = avcodec_send_packet(cc, pkt); av_packet_unref(pkt); ndec++;
            }
            if (r < 0 && r != AVERROR_EOF) { err = DD_E_DECODE; break; }
            while (!done && !stop) {
                r = avcodec_receive_frame(cc, fr);
                if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
                if (r < 0) { err = DD_E_DECODE; done = true; break; }
                if (fr->pts == AV_NOPTS_VALUE) { av_frame_unref(fr); continue; }
                int n = frame_index(fr->pts, fi->tb, fi->fps) + j.offset;
                if (n < j.n0) { av_frame_unref(fr); continue; }
                if (n >= end) { done = true; av_frame_unref(fr); break; }
                int fmt = hw ? (fr->format == AV_PIX_FMT_CUDA && fr->hw_frames_ctx ? ((AVHWFramesContext*)fr->hw_frames_ctx->data)->sw_format : AV_PIX_FMT_NONE) : fr->format;
                int b = hw ? (fmt == AV_PIX_FMT_NV12 ? 8 : fmt == AV_PIX_FMT_P010LE ? 10 : 0) : bits_of(fmt);
                if (!b) { err = DD_E_FORMAT; done = true; break; }
                bool brk = have_prev && (n != prev_n + 1 || fr->width != w0 || fr->height != h0 || b != bits);
                if (brk) {                                                    // gap or format change: the next chunk starts afresh
                    if (c.offset >= 0) flush(false);
                    for (auto*& t : tail) av_frame_free(&t);
                    tail.clear();
                }
                bits = b; w0 = fr->width; h0 = fr->height;
                if (c.offset < 0) {
                    int bps = b > 8 ? 2 : 1;
                    int64_t fb = ((int64_t)w0 * h0 + 2 * (int64_t)((w0 + 1) >> 1) * ((h0 + 1) >> 1)) * bps;
                    cap = std::min<int64_t>(chunk, (int64_t)tail.size() + (end - n));
                    int64_t off = arena.alloc(fb * cap, stop, &waited);
                    if (off < 0) { err = off == -2 ? DD_E_SIZE : DD_E_STOP; done = true; break; }
                    c.offset = off; c.count = 0; c.frame_bytes = (int32_t)fb; c.width = w0; c.height = h0; c.bits = b;
                    c.n0 = n - (int)tail.size(); new_from = (int)tail.size();
                    bool ok = true;
                    for (auto* t : tail) ok = ok && put(t);
                    if (!ok) { done = true; break; }
                }
                if (!put(fr)) { done = true; break; }
                total++;
                prev_n = n; have_prev = true;
                if (overlap) {
                    if ((int)tail.size() == overlap) { av_frame_free(&tail.front()); tail.erase(tail.begin()); }
                    tail.push_back(av_frame_clone(fr));
                }
                if (n + 1 >= end) done = true;
                if (c.count == cap) flush(done);
                av_frame_unref(fr);
            }
        }
    out:
        bool fallback = hw && !total && chunk_no == 0 && (err == DD_E_CODEC || err == DD_E_FORMAT || err == DD_E_DECODE);
        if (stop && err == DD_OK && !done) err = DD_E_STOP;
        if (!total && err == DD_OK) err = DD_E_NOFRAMES;
        if (fallback) { if (c.offset >= 0) arena.release(c.offset); }
        else if (c.offset >= 0 && c.count > new_from) flush(true);
        else {
            if (c.offset >= 0) { arena.release(c.offset); c.offset = -1; }
            // the job's end was not announced yet (last frames missing, nothing decoded or an error)
            if (!(done && total && prev_n + 1 >= end && err == DD_OK)) { c.count = 0; new_from = 0; flush(true); }
        }
        if (err && !fallback) c_err++;
        for (auto*& t : tail) av_frame_free(&t);
        av_frame_free(&fr); av_packet_free(&pkt); avcodec_free_context(&cc);
        if (fc) avformat_close_input(&fc);
        (hw ? c_hdec : c_dec) += ndec; (hw ? c_hemit : c_emit) += nemit; c_read += t_read; c_pack += t_pack;
        return !fallback;
    }

    const int nice_, chunk, overlap, device;
    std::atomic<bool> stop{false};
    std::mutex q_mx, out_mx;
    std::condition_variable q_cv, out_cv, room_cv;
    std::deque<Job> q;
    std::deque<dd_chunk> ready;
    int64_t next_job = 0;
    std::atomic<int64_t> c_jobs{0}, c_dec{0}, c_emit{0}, c_bytes{0}, c_err{0}, c_hjobs{0}, c_hdec{0}, c_hemit{0}, c_busy{0}, c_wait{0}, c_hbusy{0}, c_hwait{0}, c_open{0}, c_hfall{0}, c_read{0}, c_pack{0};
    std::vector<std::thread> pool;
public:
    std::atomic<int> hw_failed{0};
};

// ---- C entry points --------------------------------------------------------------------------------------
DD_API void* dd_loader_create(void* arena, int64_t bytes, int threads, int nvdec_threads, int nice, int chunk, int overlap, int device) {
    static std::once_flag once;
    std::call_once(once, [] {
        av_log_set_level(AV_LOG_FATAL);
        // decoders allocate and free whole frame pools per job; keep that memory instead of returning it page by page
        mallopt(M_MMAP_THRESHOLD, 32 << 20); mallopt(M_TRIM_THRESHOLD, 512 << 20);
    });
    return new Loader(arena, bytes, threads, nvdec_threads, nice, chunk, overlap, device);
}
DD_API void dd_loader_destroy(void* h) { delete (Loader*)h; }
DD_API int64_t dd_loader_submit(void* h, const char* path, int n0, int T, int offset, int64_t tag, float cost) { return ((Loader*)h)->submit(path, n0, T, offset, tag, cost); }
DD_API int dd_loader_poll(void* h, dd_chunk* out, int max, int timeout_ms) { return ((Loader*)h)->poll(out, max, timeout_ms); }
DD_API void dd_loader_release(void* h, int64_t offset) { ((Loader*)h)->arena.release(offset); }
DD_API int dd_loader_wait_room(void* h, int depth, int timeout_ms) { return ((Loader*)h)->wait_room(depth, timeout_ms); }
DD_API int dd_loader_ready(void* h) { return ((Loader*)h)->ready_count(); }
DD_API int64_t dd_loader_in_use(void* h) { return ((Loader*)h)->arena.in_use(); }
DD_API int dd_loader_hw_failed(void* h) { return ((Loader*)h)->hw_failed; }
DD_API void dd_loader_stats(void* h, dd_stats* s) { ((Loader*)h)->stats(s); }

// Size, frame rate and keyframe indices (offset not added) of a file; cached per process. Returns DD_E_*.
DD_API int dd_probe(const char* path, dd_info* o, int32_t* keys, int max_keys) {
    std::shared_ptr<FileInfo> fi;
    {
        std::lock_guard<std::mutex> l(g_info_mx);
        auto it = g_info.find(path);
        if (it != g_info.end()) fi = it->second;
    }
    if (!fi) { AVFormatContext* fc = open_file(path, fi); if (fc) avformat_close_input(&fc); }
    memset(o, 0, sizeof *o);
    o->err = fi->err;
    if (fi->err) return fi->err;
    o->fps = fi->fps; o->width = fi->par->width; o->height = fi->par->height; o->bits = bits_of(fi->par->format); o->codec = codec_class(fi->par->codec_id);
    o->first = fi->key_n.empty() ? 0 : fi->key_n[0]; o->frames = (int)std::nearbyint(fi->duration * fi->fps);
    o->frame_kb = o->frames > 0 ? (int)(fi->bytes / 64 / o->frames) : 0;
    o->colorspace = fi->par->color_space; o->range = fi->par->color_range;
    o->n_key = (int)fi->key_n.size();
    for (int i = 0; i < o->n_key && i < max_keys; i++) keys[i] = fi->key_n[i];
    return DD_OK;
}
