// slm_bench — standalone CPU inference runner for exported SLMs.
// Measures decode tokens/sec, prefill latency, peak RSS; writes greedy samples.
// Kernels: int8 GEMV (NEON dotprod), ternary 2-bit unpack GEMV, oscillatory SSM
// scan, temporal-circulant conv, multi-token-prediction batched trunk.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <map>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <sys/resource.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.7071067811865476
#endif

static inline double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// ------------------------------ kernels ------------------------------------
static const uint8_t TERN_TBL[16] = {0,1,255,0, 0,1,255,0, 0,1,255,0, 0,1,255,0};
static const uint8_t LANE_SH[16]  = {0,2,4,6, 0,2,4,6, 0,2,4,6, 0,2,4,6};
static const uint8_t LANE_IDX[16] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};

static inline int32_t dot_i8(const int8_t* a, const int8_t* b, int n) {
    int32_t s = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16)
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    s = vaddvq_s32(acc);
    for (; i < n; i++) s += (int32_t)a[i] * b[i];
#else
    for (int i = 0; i < n; i++) s += (int32_t)a[i] * b[i];
#endif
    return s;
}

static inline float dot_f(const float* a, const float* b, int n) {
    float s = 0.f;
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.f);
    int i = 0;
    for (; i + 4 <= n; i += 4) acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    s = vaddvq_f32(acc);
    for (; i < n; i++) s += a[i] * b[i];
#else
    for (int i = 0; i < n; i++) s += a[i] * b[i];
#endif
    return s;
}

// Ternary 2-bit packed: 4 weights/byte, code 0->0, 1->+1, 2->-1.
static inline int32_t dot_tern(const uint8_t* wp, const int8_t* xq, int n) {
    int32_t s = 0;
#if defined(__ARM_NEON)
    uint8x16_t tbl = vld1q_u8(TERN_TBL);
    uint8x16_t shv = vld1q_u8(LANE_SH);
    uint8x16_t idx = vld1q_u8(LANE_IDX);
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint32_t w32;
        memcpy(&w32, wp + (i >> 2), 4);
        uint8x16_t b4 = vreinterpretq_u8_u32(vdupq_n_u32(w32));
        uint8x16_t pat = vqtbl1q_u8(b4, idx);
        uint8x16_t codes = vandq_u8(vshlq_u8(pat, vreinterpretq_s8_u8(shv)), vdupq_n_u8(3));
        int8x16_t wv = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, codes));
        acc = vdotq_s32(acc, wv, vld1q_s8(xq + i));
    }
    s = vaddvq_s32(acc);
    for (; i < n; i++) {
        int c = (wp[i >> 2] >> (2 * (i & 3))) & 3;
        s += (c == 1 ? 1 : c == 2 ? -1 : 0) * (int32_t)xq[i];
    }
#else
    for (int i = 0; i < n; i++) {
        int c = (wp[i >> 2] >> (2 * (i & 3))) & 3;
        s += (c == 1 ? 1 : c == 2 ? -1 : 0) * (int32_t)xq[i];
    }
#endif
    return s;
}

static inline void quantize(const float* x, int n, int8_t* q, float& sx) {
    float m = 0.f;
    for (int i = 0; i < n; i++) m = std::max(m, std::fabs(x[i]));
    sx = m / 127.f;
    if (sx <= 0.f) sx = 1.f;
    for (int i = 0; i < n; i++) q[i] = (int8_t)std::lrintf(x[i] / sx);
}

static inline void gemv_i8(const int8_t* W, float sw, const int8_t* xq, float sx,
                           int in, int out, float* y) {
    for (int o = 0; o < out; o++)
        y[o] = sw * sx * (float)dot_i8(W + (size_t)o * in, xq, in);
}

static inline void gemv_tern(const uint8_t* W, const float* alpha,
                             const int8_t* xq, float sx, int in, int out, float* y) {
    int nin = in / 4;
    for (int o = 0; o < out; o++)
        y[o] = alpha[o] * sx * (float)dot_tern(W + (size_t)o * nin, xq, in);
}

// M<=4 GEMM over pre-quantized rows; weights streamed once.
static inline void gemm_i8(const int8_t* W, float sw, int out, int in,
                           const int8_t* Xq, const float* sx, int M, float* Y) {
    for (int o = 0; o < out; o++) {
        const int8_t* w = W + (size_t)o * in;
        int32_t acc[4] = {0, 0, 0, 0};
        int i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0),
                  a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (; i + 16 <= in; i += 16) {
            int8x16_t wv = vld1q_s8(w + i);
            a0 = vdotq_s32(a0, wv, vld1q_s8(Xq + 0 * in + i));
            if (M > 1) a1 = vdotq_s32(a1, wv, vld1q_s8(Xq + 1 * in + i));
            if (M > 2) a2 = vdotq_s32(a2, wv, vld1q_s8(Xq + 2 * in + i));
            if (M > 3) a3 = vdotq_s32(a3, wv, vld1q_s8(Xq + 3 * in + i));
        }
        acc[0] = vaddvq_s32(a0); acc[1] = vaddvq_s32(a1);
        acc[2] = vaddvq_s32(a2); acc[3] = vaddvq_s32(a3);
#endif
        for (; i < in; i++) {
            int8_t wv = w[i];
            acc[0] += (int32_t)wv * Xq[0 * in + i];
            if (M > 1) acc[1] += (int32_t)wv * Xq[1 * in + i];
            if (M > 2) acc[2] += (int32_t)wv * Xq[2 * in + i];
            if (M > 3) acc[3] += (int32_t)wv * Xq[3 * in + i];
        }
        for (int m = 0; m < M; m++)
            Y[m * out + o] = sw * sx[m] * (float)acc[m];
    }
}

static inline void ln_fp(const float* x, int n, const float* g, const float* b, float* y) {
    float mean = 0.f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    float var = 0.f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    var /= n;
    float r = 1.f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * r * g[i] + b[i];
}

static inline void silu_mul(const float* a, const float* b, int n, float* y) {
    for (int i = 0; i < n; i++) {
        float s = a[i] / (1.f + std::exp(-a[i]));
        y[i] = s * b[i];
    }
}

static inline float gelu_f(float x) {
    return 0.5f * x * (1.f + std::erff(x * (float)M_SQRT1_2));
}

static inline int argmax_f(const float* x, int n) {
    int bi = 0;
    float bm = x[0];
    for (int i = 1; i < n; i++) if (x[i] > bm) { bm = x[i]; bi = i; }
    return bi;
}

// ------------------------------ model --------------------------------------
struct Tensor {
    std::string name;
    int dtype = 0;  // 0=i8, 1=ternary2, 2=fp32
    std::vector<uint32_t> dims;
    float scale = 0.f;
    std::vector<uint8_t> data;
    const int8_t* i8() const { return (const int8_t*)data.data(); }
    const uint8_t* u8() const { return data.data(); }
    const float* f32() const { return (const float*)data.data(); }
};

struct Model {
    std::string idea;
    int L = 0, d = 0, heads = 0, kv = 0, ffn = 0, V = 0, K = 0, mtp_k = 0;
    std::vector<Tensor> ts;
    std::map<std::string, size_t> ix;
    bool has(const std::string& n) const { return ix.count(n) > 0; }
    const Tensor& get(const std::string& n) const {
        auto it = ix.find(n);
        if (it == ix.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
        return ts[it->second];
    }
};

static Model load_model(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    auto rd = [&](void* p, size_t n) { f.read((char*)p, n); };
    uint32_t magic = 0; rd(&magic, 4);
    if (magic != 0x314D4C53) { fprintf(stderr, "bad magic\n"); exit(1); }
    char idea_buf[16]; rd(idea_buf, 16);
    uint32_t hdr[9];
    rd(hdr, 9 * 4);
    Model m;
    m.idea = std::string(idea_buf).c_str();
    m.L = hdr[0]; m.d = hdr[1]; m.heads = hdr[2]; m.kv = hdr[3]; m.ffn = hdr[4];
    m.V = hdr[5]; m.K = hdr[6]; m.mtp_k = hdr[7];
    uint32_t n_tensors = hdr[8];
    for (uint32_t t = 0; t < n_tensors; t++) {
        uint8_t nlen; rd(&nlen, 1);
        std::string name(nlen, 0); rd(&name[0], nlen);
        uint8_t dtype; rd(&dtype, 1);
        uint32_t nd; rd(&nd, 4);
        Tensor ten; ten.name = name; ten.dtype = dtype;
        for (uint32_t i = 0; i < nd; i++) { uint32_t dd; rd(&dd, 4); ten.dims.push_back(dd); }
        rd(&ten.scale, 4);
        uint64_t nb; rd(&nb, 8);
        ten.data.resize(nb);
        rd(ten.data.data(), nb);
        m.ix[name] = m.ts.size();
        m.ts.push_back(std::move(ten));
    }
    if (!f) { fprintf(stderr, "truncated model file\n"); exit(1); }
    fprintf(stderr, "loaded %s: L=%d d=%d heads=%d ffn=%d K=%d mtp_k=%d tensors=%zu\n",
            path.c_str(), m.L, m.d, m.heads, m.ffn, m.K, m.mtp_k, m.ts.size());
    return m;
}

// ------------------------------ runner -------------------------------------
enum { T_ATTN = 0, T_SSM = 1, T_CONV = 2, T_DELTA = 3 };

// A9 commonskip: bytes whose FFN is skipped. Must match slm/common.py
// COMMON_BYTES exactly (integer-exact gate on both sides).
static bool g_common_byte[256];
static inline bool common_byte(int id) {
    static bool init = [] {
        static const unsigned char cb[] = {32, 97, 101, 105, 111, 116, 110, 115, 104, 114};
        for (unsigned char c : cb) g_common_byte[c] = true;
        return true;
    }();
    (void)init;
    return g_common_byte[(unsigned)id & 0xFFu];
}

struct LPar {
    const float *ln1w = nullptr, *ln1b = nullptr, *ln2w = nullptr, *ln2b = nullptr;
    int type = T_ATTN;
    bool kvfree = false, halting = false;
    int moe_e = 0;
    // dense attn
    const int8_t *qkv = nullptr, *o_w = nullptr;
    float qkv_s = 0.f, o_s = 0.f;
    const uint8_t *qkv_t = nullptr; const float *qkv_a = nullptr;
    const uint8_t *o_t = nullptr;   const float *o_a = nullptr;
    // kvfree: q projection only
    const int8_t *q_only = nullptr; float q_only_s = 0.f;
    const uint8_t *q_only_t = nullptr; const float *q_only_a = nullptr;
    // shared ffn
    const int8_t *fg = nullptr, *fu = nullptr, *fd = nullptr;
    float sg = 0.f, su = 0.f, sd = 0.f;
    const uint8_t *fg_t = nullptr, *fu_t = nullptr, *fd_t = nullptr;
    const float *fg_a = nullptr, *fu_a = nullptr, *fd_a = nullptr;
    // moe experts (max 8 — moe8)
    const int8_t *eg[8] = {};
    const int8_t *eu[8] = {};
    const int8_t *ed[8] = {};
    float esg[8] = {}, esu[8] = {}, esd[8] = {};
    // ssm
    const int8_t *wu = nullptr, *wo = nullptr; float swu = 0.f, swo = 0.f;
    const float *a_d = nullptr, *b_d = nullptr, *a_g = nullptr, *b_g = nullptr,
                *bd = nullptr, *omega = nullptr;
    // conv
    const float *ca = nullptr;
    // wave-3 flags
    bool headroute = false, commonskip = false;
    // deltaattn: elementwise beta vector (int8, dequant on the fly)
    const int8_t *beta = nullptr;
    float sbeta = 0.f;
    // wave-4/5 flags
    bool router = false, windowskip = false, layerroute = false, attroute = false;
    bool gatehalting = false;
    const float *rw = nullptr;  // learned router [E, d] fp32
};

struct Runner {
    const Model& m;
    int Tmax, half, dh, r;
    std::vector<LPar> lp;
    const int8_t* emb = nullptr; float emb_s = 0.f;
    const float *lnfw = nullptr, *lnfb = nullptr;
    std::vector<const int8_t*> h1, h2p;
    std::vector<float> h1s, h2s;
    std::vector<float> ck, cv;
    std::vector<float> sre, sim;
    std::vector<float> ring;
    std::vector<float> h, x, x2, qkv_v, att, f1, f2, hf, logits;
    std::vector<int8_t> xq, xq2;
    std::vector<float> Xb, Yb, sxA, sxB;
    std::vector<int8_t> Xqa, Xqb;
    std::vector<float> attb, f1b, f2b, x2b;
    // ssm workspace
    std::vector<float> u_, delta_, gain_, rvec_;
    // kvfree: roped ln1(x) for all positions (K source), refilled per layer/step
    std::vector<float> krot;
    // deltaattn: per-layer per-head state S [L,H,dh,dh] + beta workspace
    std::vector<float> dS, beta_;

    Runner(const Model& mm, int tmax)
        : m(mm), Tmax(tmax), half(mm.d / 2), dh(mm.d / std::max(1, mm.heads)),
          r(mm.heads ? mm.heads / std::max(1, mm.kv) : 1) {
        lp.resize(m.L);
        krot.resize((size_t)tmax * m.d);
        dS.resize((size_t)m.L * m.heads * (m.d / std::max(1, m.heads)) * (m.d / std::max(1, m.heads)), 0.f);
        beta_.resize(m.d);
        bool is_halting = (mm.idea == "halting" || mm.idea == "moe-halt" ||
                           mm.idea == "route-halt" || mm.idea == "ssmhalt" ||
                           mm.idea == "moe8" || mm.idea == "haltwin");
        bool is_headroute = (mm.idea == "headroute");
        bool is_commonskip = (mm.idea == "commonskip");
        bool is_router = (mm.idea == "routelearn" || mm.idea == "route-halt" ||
                          mm.idea == "routegate" || mm.idea == "ssmroute");
        bool is_gatehalting = (mm.idea == "routegate");
        bool is_windowskip = (mm.idea == "windowskip" || mm.idea == "haltwin");
        bool is_layerroute = (mm.idea == "layerroute");
        bool is_attroute = (mm.idea == "attroute");
        for (int l = 0; l < m.L; l++) {
            char p[64]; snprintf(p, sizeof p, "blocks.%d.", l);
            std::string P = p;
            LPar& q = lp[l];
            q.ln1w = m.get(P + "ln1.weight").f32();
            q.ln1b = m.get(P + "ln1.bias").f32();
            q.ln2w = m.get(P + "ln2.weight").f32();
            q.ln2b = m.get(P + "ln2.bias").f32();
            if (m.has(P + "w_u.weight")) {
                q.type = T_SSM;
                q.wu = m.get(P + "w_u.weight").i8();  q.swu = m.get(P + "w_u.weight").scale;
                q.wo = m.get(P + "w_o.weight").i8();  q.swo = m.get(P + "w_o.weight").scale;
                q.a_d = m.get(P + "a_d").f32();  q.b_d = m.get(P + "b_d").f32();
                q.a_g = m.get(P + "a_g").f32();  q.b_g = m.get(P + "b_g").f32();
                q.bd = m.get(P + "bd").f32();    q.omega = m.get(P + "omega0").f32();
                q.fg = m.get(P + "ffn.gate.weight").i8(); q.sg = m.get(P + "ffn.gate.weight").scale;
                q.fu = m.get(P + "ffn.up.weight").i8();   q.su = m.get(P + "ffn.up.weight").scale;
                q.fd = m.get(P + "ffn.down.weight").i8(); q.sd = m.get(P + "ffn.down.weight").scale;
                q.halting = is_halting;  // ssmhalt: hash-gated ffn reapply
            } else if (m.has(P + "a")) {
                q.type = T_CONV;
                q.ca = m.get(P + "a").f32();
                q.fg = m.get(P + "ffn.gate.weight").i8(); q.sg = m.get(P + "ffn.gate.weight").scale;
                q.fu = m.get(P + "ffn.up.weight").i8();   q.su = m.get(P + "ffn.up.weight").scale;
                q.fd = m.get(P + "ffn.down.weight").i8(); q.sd = m.get(P + "ffn.down.weight").scale;
            } else {
                q.type = T_ATTN;
                // attention projections
                if (m.has(P + "q.weight") ||
                    (m.has(P + "q") && m.get(P + "q").dtype == 1)) {
                    q.kvfree = true;
                    if (m.has(P + "q") && m.get(P + "q").dtype == 1) {
                        q.q_only_t = m.get(P + "q").u8(); q.q_only_a = m.get(P + "q.alpha").f32();
                    } else {
                        q.q_only = m.get(P + "q.weight").i8();
                        q.q_only_s = m.get(P + "q.weight").scale;
                    }
                    q.o_w = m.get(P + "attn_o.weight").i8();
                    q.o_s = m.get(P + "attn_o.weight").scale;
                } else if (m.has(P + "qkv") && m.get(P + "qkv").dtype == 1) {
                    q.qkv_t = m.get(P + "qkv").u8();   q.qkv_a = m.get(P + "qkv.alpha").f32();
                    q.o_t = m.get(P + "attn_o").u8();  q.o_a = m.get(P + "attn_o.alpha").f32();
                } else {
                    q.qkv = m.get(P + "qkv.weight").i8();    q.qkv_s = m.get(P + "qkv.weight").scale;
                    q.o_w = m.get(P + "attn_o.weight").i8(); q.o_s = m.get(P + "attn_o.weight").scale;
                }
                if (m.has(P + "e0.gate.weight")) {  // moe experts (4 or 8)
                    q.moe_e = 0;
                    while (q.moe_e < 8) {
                        char chk[80];
                        snprintf(chk, sizeof chk, "blocks.%d.e%d.gate.weight", l, q.moe_e);
                        if (!m.has(chk)) break;
                        q.moe_e++;
                    }
                    for (int e = 0; e < q.moe_e; e++) {
                        char ep[80];
                        snprintf(ep, sizeof ep, "blocks.%d.e%d.", l, e);
                        std::string E = ep;
                        q.eg[e] = m.get(E + "gate.weight").i8(); q.esg[e] = m.get(E + "gate.weight").scale;
                        q.eu[e] = m.get(E + "up.weight").i8();   q.esu[e] = m.get(E + "up.weight").scale;
                        q.ed[e] = m.get(E + "down.weight").i8(); q.esd[e] = m.get(E + "down.weight").scale;
                    }
                } else if (m.has(P + "ffn.gate")) {  // ternary shared ffn
                    q.fg_t = m.get(P + "ffn.gate").u8();    q.fg_a = m.get(P + "ffn.gate.alpha").f32();
                    q.fu_t = m.get(P + "ffn.up").u8();      q.fu_a = m.get(P + "ffn.up.alpha").f32();
                    q.fd_t = m.get(P + "ffn.down").u8();    q.fd_a = m.get(P + "ffn.down.alpha").f32();
                } else {
                    q.fg = m.get(P + "ffn.gate.weight").i8(); q.sg = m.get(P + "ffn.gate.weight").scale;
                    q.fu = m.get(P + "ffn.up.weight").i8();   q.su = m.get(P + "ffn.up.weight").scale;
                    q.fd = m.get(P + "ffn.down.weight").i8(); q.sd = m.get(P + "ffn.down.weight").scale;
                }
                q.halting = is_halting;
                q.headroute = is_headroute;
                q.commonskip = is_commonskip;
                q.router = is_router;
                q.gatehalting = is_gatehalting;
                q.windowskip = is_windowskip;
                q.layerroute = is_layerroute;
                q.attroute = is_attroute;
                if (m.has(P + "router.weight"))
                    q.rw = m.get(P + "router.weight").f32();
                if (m.has(P + "beta")) {  // A22 deltaattn
                    q.type = T_DELTA;
                    q.beta = m.get(P + "beta").i8();
                    q.sbeta = m.get(P + "beta").scale;
                }
            }
        }
        emb = m.get("emb.weight").i8(); emb_s = m.get("emb.weight").scale;
        lnfw = m.get("ln_f.weight").f32(); lnfb = m.get("ln_f.bias").f32();
        for (int j = 0; j < m.mtp_k; j++) {
            char p[32]; snprintf(p, sizeof p, "head%d.fc1", j);
            h1.push_back(m.get(p).i8()); h1s.push_back(m.get(p).scale);
            snprintf(p, sizeof p, "head%d.fc2", j);
            h2p.push_back(m.get(p).i8()); h2s.push_back(m.get(p).scale);
        }
        ck.assign((size_t)m.L * Tmax * m.kv * dh, 0.f);
        cv.assign((size_t)m.L * Tmax * m.kv * dh, 0.f);
        sre.assign((size_t)m.L * half, 0.f);
        sim.assign((size_t)m.L * half, 0.f);
        ring.assign((size_t)m.L * m.K * m.d, 0.f);
        int d = m.d;
        h.assign(d, 0); x.assign(d, 0); x2.assign(d, 0);
        qkv_v.assign(3 * d, 0); att.assign(d, 0);
        f1.assign(m.ffn, 0); f2.assign(m.ffn, 0);
        hf.assign(d, 0); logits.assign(m.V, 0);
        xq.assign(3 * d, 0); xq2.assign(m.ffn, 0);
        int M = 4;
        Xb.assign((size_t)M * d, 0);
        Yb.assign((size_t)M * 3 * d, 0);
        Xqa.assign((size_t)M * 3 * d, 0); Xqb.assign((size_t)M * m.ffn, 0);
        sxA.assign(M, 0); sxB.assign(M, 0);
        attb.assign((size_t)M * d, 0);
        f1b.assign((size_t)M * m.ffn, 0); f2b.assign((size_t)M * m.ffn, 0);
        x2b.assign((size_t)M * d, 0);
        u_.assign(d, 0); delta_.assign(d, 0); gain_.assign(d, 0); rvec_.assign(d, 0);
    }

    // step_dense_batch supports ONLY the plain-dense int8 trunk: no kvfree,
    // ternary qkv, moe/halting/router, commonskip/attroute/layerroute/
    // windowskip/headroute, or ssm/conv/delta layers. Anything else must
    // stay on the per-token step() path (bit-identical to legacy behavior).
    bool batchable() const {
        for (const auto& q : lp) {
            if (q.type != T_ATTN) return false;
            if (q.kvfree || q.halting || q.moe_e || q.router || q.commonskip ||
                q.attroute || q.layerroute || q.windowskip || q.gatehalting ||
                q.headroute)
                return false;
            if (q.qkv_t || q.o_t || q.q_only || q.fg_t || q.q_only_t)
                return false;
        }
        return true;
    }

    void reset() {
        std::fill(ck.begin(), ck.end(), 0.f);
        std::fill(cv.begin(), cv.end(), 0.f);
        std::fill(sre.begin(), sre.end(), 0.f);
        std::fill(sim.begin(), sim.end(), 0.f);
        std::fill(ring.begin(), ring.end(), 0.f);
    }

    // RoPE tables (lazy init)
    std::vector<float> rcos, rsin;
    int rope_half = 0;
    float rope_cos(int t, int i) const { return rcos[(size_t)t * rope_half + i]; }
    float rope_sin(int t, int i) const { return rsin[(size_t)t * rope_half + i]; }
    void init_rope() {
        rope_half = dh / 2;
        rcos.resize((size_t)Tmax * rope_half);
        rsin.resize((size_t)Tmax * rope_half);
        for (int t = 0; t < Tmax; t++)
            for (int i = 0; i < rope_half; i++) {
                double ang = (double)t * std::pow(10000.0, -2.0 * i / dh);
                rcos[(size_t)t * rope_half + i] = (float)std::cos(ang);
                rsin[(size_t)t * rope_half + i] = (float)std::sin(ang);
            }
    }

    static inline uint32_t idhash(int id) {
        return (uint32_t)((uint64_t)(uint32_t)id * 2654435761u);
    }

    // Attention at layer l, position t. qkv_v holds [q|k|v] each d wide (H heads).
    // tok_id >= 0 enables A21 headroute masking (only heads {2b,2b+1} active).
    void attend_at(int l, int t, int tok_id = -1) {
        int d = m.d, H = m.heads;
        size_t stride = (size_t)Tmax * m.kv * dh;
        float* ckb = ck.data() + (size_t)l * stride;
        float* cvb = cv.data() + (size_t)l * stride;
        float inv = 1.f / std::sqrt((float)dh);
        for (int hd = 0; hd < H; hd++) {
            int kh = hd / r;
            float* dk = ckb + (((size_t)t * m.kv + kh) * dh);
            float* dv = cvb + (((size_t)t * m.kv + kh) * dh);
        const float* ks = lp[l].kvfree
            ? (krot.data() + (size_t)t * d + (size_t)hd * dh)
            : qkv_v.data() + (size_t)d + (size_t)hd * dh;
        const float* vs = lp[l].kvfree
            ? (x.data() + (size_t)hd * dh)  // x row 0 = current token
            : qkv_v.data() + (size_t)2 * d + (size_t)hd * dh;
        memcpy(dk, ks, dh * sizeof(float));
        memcpy(dv, vs, dh * sizeof(float));
        }
        bool hr = lp[l].headroute && tok_id >= 0;
        int hb = hr ? (int)((idhash(tok_id) >> 16) & 1u) : -1;
        // A27 windowskip: a common byte may only see the last 64 positions
        int j0 = (lp[l].windowskip && tok_id >= 0 && common_byte(tok_id))
                     ? (t >= 63 ? t - 63 : 0) : 0;
        for (int hd = 0; hd < H; hd++) {
            float* out = att.data() + (size_t)hd * dh;
            if (hr && ((hd >> 1) != hb)) {  // A21: inactive head -> zero slice
                for (int i = 0; i < dh; i++) out[i] = 0.f;
                continue;
            }
            int kh = hd / r;
            const float* q = qkv_v.data() + (size_t)hd * dh;
            float scores[4096];
            float mx = -1e30f;
            for (int j = j0; j <= t; j++) {
                const float* kj = ckb + (((size_t)j * m.kv + kh) * dh);
                float s = dot_f(q, kj, dh) * inv;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.f;
            for (int j = j0; j <= t; j++) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
            for (int i = 0; i < dh; i++) out[i] = 0.f;
            for (int j = j0; j <= t; j++) {
                float a = scores[j] / sum;
                const float* vj = cvb + (((size_t)j * m.kv + kh) * dh);
                for (int i = 0; i < dh; i++) out[i] += a * vj[i];
            }
        }
    }

    // one expert FFN pass: input pre-quantized at sx -> out[d]
    void expert_fwd(const LPar& q, int e, float sx, float* out) {
        gemv_i8(q.eg[e], q.esg[e], xq.data(), sx, m.d, m.ffn, f1.data());
        gemv_i8(q.eu[e], q.esu[e], xq.data(), sx, m.d, m.ffn, f2.data());
        silu_mul(f1.data(), f2.data(), m.ffn, f1.data());
        float sxf;
        quantize(f1.data(), m.ffn, xq2.data(), sxf);
        gemv_i8(q.ed[e], q.esd[e], xq2.data(), sxf, m.ffn, m.d, out);
    }

    // ---- attention-layer body (dense / kvfree / halting / moe / router) ----
    void body_attn(int l, int t, int tok_id) {
        const LPar& q = lp[l];
        // A37 layerroute: ~50% of tokens skip this layer entirely
        if (q.layerroute && ((idhash(tok_id) >> (l & 7)) & 1u)) return;
        int d = m.d, H = m.heads;
        // A54 attroute: skip ATTENTION (not the FFN) with a position-mixed hash
        bool askip = q.attroute &&
                     (((idhash(tok_id) ^ idhash(t + 1)) >> (l & 7)) & 1u);
        if (!askip) {
        ln_fp(h.data(), d, q.ln1w, q.ln1b, x.data());
        if (q.kvfree) {
            float sx;
            if (q.q_only_t) {
                quantize(x.data(), d, xq.data(), sx);
                gemv_tern(q.q_only_t, q.q_only_a, xq.data(), sx, d, d, qkv_v.data());
            } else {
                quantize(x.data(), d, xq.data(), sx);
                gemv_i8(q.q_only, q.q_only_s, xq.data(), sx, d, d, qkv_v.data());
            }
            // k = v = ln1(current token): x holds ONLY the current token (row 0);
            // rope it into krot at slot t (older slots were stored at their step).
            // V is read from x row 0 directly in attend_at.
            float* kr = krot.data() + (size_t)t * d;
            memcpy(kr, x.data(), (size_t)d * sizeof(float));
            int half_ = dh / 2;
            for (int hd = 0; hd < H; hd++) {
                float* v = kr + (size_t)hd * dh;
                for (int i = 0; i < half_; i++) {
                    float a = v[2 * i], b = v[2 * i + 1];
                    float c = rope_cos(t, i), s = rope_sin(t, i);
                    v[2 * i] = a * c - b * s;
                    v[2 * i + 1] = a * s + b * c;
                }
            }
        } else {
            float sx;
            quantize(x.data(), d, xq.data(), sx);
            if (q.qkv_t)
                gemv_tern(q.qkv_t, q.qkv_a, xq.data(), sx, d, 3 * d, qkv_v.data());
            else
                gemv_i8(q.qkv, q.qkv_s, xq.data(), sx, d, 3 * d, qkv_v.data());
        }
        // RoPE on q (and k when it lives in qkv_v; kvfree K is roped in the branch above)
        int half_ = dh / 2;
        for (int hd = 0; hd < H; hd++)
            for (int part = 0; part < (q.kvfree ? 1 : 2); part++) {
                float* v = qkv_v.data() + (size_t)part * d + (size_t)hd * dh;
                for (int i = 0; i < half_; i++) {
                    float a = v[2 * i], b = v[2 * i + 1];
                    float c = rope_cos(t, i), s = rope_sin(t, i);
                    v[2 * i] = a * c - b * s;
                    v[2 * i + 1] = a * s + b * c;
                }
            }
        attend_at(l, t, tok_id);
        {
            float sxa;
            quantize(att.data(), d, xq.data(), sxa);
            if (q.o_t) gemv_tern(q.o_t, q.o_a, xq.data(), sxa, d, d, x2.data());
            else       gemv_i8(q.o_w, q.o_s, xq.data(), sxa, d, d, x2.data());
        }
        for (int i = 0; i < d; i++) h[i] += x2[i];
        }  // !askip
        if (getenv("SLM_DEBUG")) fprintf(stderr, "  attn-only L%d: %.5f %.5f %.5f %.5f (tok=%d bucket=%d askip=%d xor=%x)\n",
                                         l, h[0], h[1], h[2], h[3], tok_id,
                                         q.moe_e ? (int)((idhash(tok_id) >> 16) & (unsigned)(q.moe_e - 1)) : -1,
                                         (int)askip, (int)(idhash(tok_id) ^ idhash(t + 1)));

        // A9 commonskip: no FFN for high-frequency bytes (integer-exact gate)
        if (q.commonskip && common_byte(tok_id)) return;

        // FFN: shared | halting (1-2x by id hash) | moe (bucketed experts)
        int iters = 1;
        if (q.halting) iters = 1 + ((idhash(tok_id) >> 16) & 1u);
        int bucket = -1;
        if (q.moe_e && !q.router) bucket = (int)((idhash(tok_id) >> 16) & (unsigned)(q.moe_e - 1));
        if (q.gatehalting && q.router) {
            // A55: confidence-gated halting — top-1 router prob = 1/sum(exp(lg-mx))
            // on the PRE-loop ln2(h); below 0.5 the router is unsure -> 2 iters.
            ln_fp(h.data(), d, q.ln2w, q.ln2b, x.data());
            float lgc[8], mxc = -1e30f;
            for (int e = 0; e < q.moe_e; e++) {
                lgc[e] = dot_f(q.rw + (size_t)e * d, x.data(), d);
                if (lgc[e] > mxc) mxc = lgc[e];
            }
            float denc = 0.f;
            for (int e = 0; e < q.moe_e; e++) denc += std::exp(lgc[e] - mxc);
            if (1.f / denc < 0.5f) iters = 2;
        }
        for (int it = 0; it < iters; it++) {
            ln_fp(h.data(), d, q.ln2w, q.ln2b, x.data());
            float sx;
            if (q.router) {
                // A8m: learned top-2 softmax router — rw is fp32, exact vs torch
                float lg[8], mx = -1e30f;
                for (int e = 0; e < q.moe_e; e++) {
                    lg[e] = dot_f(q.rw + (size_t)e * d, x.data(), d);
                    if (lg[e] > mx) mx = lg[e];
                }
                float den = 0.f;
                for (int e = 0; e < q.moe_e; e++) { lg[e] = std::exp(lg[e] - mx); den += lg[e]; }
                for (int e = 0; e < q.moe_e; e++) lg[e] /= den;
                int a = 0, b = 1;
                if (lg[1] > lg[0]) { a = 1; b = 0; }
                for (int e = 2; e < q.moe_e; e++) {
                    if (lg[e] > lg[a]) { b = a; a = e; }
                    else if (lg[e] > lg[b]) { b = e; }
                }
                float wa = lg[a] / (lg[a] + lg[b]), wb = 1.f - wa;
                quantize(x.data(), d, xq.data(), sx);
                expert_fwd(q, a, sx, x2.data());
                expert_fwd(q, b, sx, att.data());
                for (int i = 0; i < d; i++) x2[i] = wa * x2[i] + wb * att.data()[i];
            } else if (bucket >= 0) {
                quantize(x.data(), d, xq.data(), sx);
                expert_fwd(q, bucket, sx, x2.data());
            } else if (q.fg_t) {
                quantize(x.data(), d, xq.data(), sx);
                gemv_tern(q.fg_t, q.fg_a, xq.data(), sx, d, m.ffn, f1.data());
                gemv_tern(q.fu_t, q.fu_a, xq.data(), sx, d, m.ffn, f2.data());
                silu_mul(f1.data(), f2.data(), m.ffn, f1.data());
                quantize(f1.data(), m.ffn, xq2.data(), sx);
                gemv_tern(q.fd_t, q.fd_a, xq2.data(), sx, m.ffn, d, x2.data());
            } else {
                quantize(x.data(), d, xq.data(), sx);
                gemv_i8(q.fg, q.sg, xq.data(), sx, d, m.ffn, f1.data());
                gemv_i8(q.fu, q.su, xq.data(), sx, d, m.ffn, f2.data());
                silu_mul(f1.data(), f2.data(), m.ffn, f1.data());
                quantize(f1.data(), m.ffn, xq2.data(), sx);
                gemv_i8(q.fd, q.sd, xq2.data(), sx, m.ffn, d, x2.data());
            }
            for (int i = 0; i < d; i++) h[i] += x2[i];
        }
    }

    // ---- A22 delta-rule linear attention body ----
    // S_t = S_{t-1} + β(v − S k)⊗(k/‖k‖²); y = S q  (fp32 state, no softmax/rope)
    void body_delta(int l, int t) {
        const LPar& q = lp[l];
        int d = m.d, H = m.heads;
        ln_fp(h.data(), d, q.ln1w, q.ln1b, x.data());
        float sx;
        quantize(x.data(), d, xq.data(), sx);
        gemv_i8(q.qkv, q.qkv_s, xq.data(), sx, d, 3 * d, qkv_v.data());
        // elementwise beta = sigmoid(sbeta * dequant(w) * dequant(x)) -> f2 workspace
        for (int i = 0; i < d; i++)
            f2[i] = 1.f / (1.f + std::exp(-(q.sbeta * sx * (float)q.beta[i] * (float)xq[i])));
        float* S = dS.data() + (size_t)l * H * dh * dh;
        for (int hd = 0; hd < H; hd++) {
            const float* qt = qkv_v.data() + (size_t)hd * dh;
            const float* kt = qkv_v.data() + d + (size_t)hd * dh;
            const float* vt = qkv_v.data() + 2 * d + (size_t)hd * dh;
            const float* bt = f2.data() + (size_t)hd * dh;
            float* Sh = S + (size_t)hd * dh * dh;
            float kn = 1e-6f;
            for (int i = 0; i < dh; i++) kn += kt[i] * kt[i];
            for (int i = 0; i < dh; i++) {
                float* row = Sh + (size_t)i * dh;
                float sk = 0.f;
                for (int j = 0; j < dh; j++) sk += row[j] * kt[j];
                float f = bt[i] * (vt[i] - sk) / kn;
                for (int j = 0; j < dh; j++) row[j] += f * kt[j];
            }
            float* yh = att.data() + (size_t)hd * dh;
            for (int i = 0; i < dh; i++) {
                const float* row = Sh + (size_t)i * dh;
                float s = 0.f;
                for (int j = 0; j < dh; j++) s += row[j] * qt[j];
                yh[i] = s;
            }
        }
        {  // o_proj + residual
            float sxa;
            quantize(att.data(), d, xq.data(), sxa);
            gemv_i8(q.o_w, q.o_s, xq.data(), sxa, d, d, x2.data());
        }
        for (int i = 0; i < d; i++) h[i] += x2[i];
        // shared FFN (deltaattn ships with plain SwiGLU trunk)
        ln_fp(h.data(), d, q.ln2w, q.ln2b, x.data());
        quantize(x.data(), d, xq.data(), sx);
        gemv_i8(q.fg, q.sg, xq.data(), sx, d, m.ffn, f1.data());
        gemv_i8(q.fu, q.su, xq.data(), sx, d, m.ffn, f2.data());
        silu_mul(f1.data(), f2.data(), m.ffn, f1.data());
        quantize(f1.data(), m.ffn, xq2.data(), sx);
        gemv_i8(q.fd, q.sd, xq2.data(), sx, m.ffn, d, x2.data());
        for (int i = 0; i < d; i++) h[i] += x2[i];
    }

    // ---- oscillatory SSM layer body ----
    void body_ssm(int l, int tok_id) {
        const LPar& q = lp[l];
        int d = m.d;
        ln_fp(h.data(), d, q.ln1w, q.ln1b, x.data());
        float sx;
        quantize(x.data(), d, xq.data(), sx);
        gemv_i8(q.wu, q.swu, xq.data(), sx, d, d, u_.data());
        for (int i = 0; i < d; i++) {
            delta_[i] = 1.f / (1.f + std::exp(-(q.a_d[i] * x[i] + q.b_d[i])));
            gain_[i] = 1.f / (1.f + std::exp(-(q.a_g[i] * x[i] + q.b_g[i])));
        }
        float* re = sre.data() + (size_t)l * half;
        float* im = sim.data() + (size_t)l * half;
        for (int i = 0; i < half; i++) {
            float dm = 0.5f * (delta_[2 * i] + delta_[2 * i + 1]);
            float th = q.omega[i] * dm;
            float c = std::cos(th), s = std::sin(th);
            float rn = c * re[i] - s * im[i];
            float in_ = s * re[i] + c * im[i];
            re[i] = gain_[i] * rn + q.bd[i] * u_[i];
            im[i] = gain_[half + i] * in_ + q.bd[half + i] * u_[half + i];
            rvec_[i] = std::tanh(re[i]);
            rvec_[half + i] = std::tanh(im[i]);
        }
        quantize(rvec_.data(), d, xq.data(), sx);
        gemv_i8(q.wo, q.swo, xq.data(), sx, d, d, x2.data());
        for (int i = 0; i < d; i++) h[i] += x2[i];
        // ssmhalt: hash-gated ffn reapplication (cumulative, mirrors torch)
        int iters = 1;
        if (q.halting) iters = 1 + ((idhash(tok_id) >> 16) & 1u);
        for (int it = 0; it < iters; it++) {
            ln_fp(h.data(), d, q.ln2w, q.ln2b, x.data());
            quantize(x.data(), d, xq.data(), sx);
            gemv_i8(q.fg, q.sg, xq.data(), sx, d, m.ffn, f1.data());
            gemv_i8(q.fu, q.su, xq.data(), sx, d, m.ffn, f2.data());
            silu_mul(f1.data(), f2.data(), m.ffn, f1.data());
            quantize(f1.data(), m.ffn, xq2.data(), sx);
            gemv_i8(q.fd, q.sd, xq2.data(), sx, m.ffn, d, x2.data());
            for (int i = 0; i < d; i++) h[i] += x2[i];
        }
    }

    // ---- temporal circulant conv layer body ----
    void body_conv(int l, int t) {
        const LPar& q = lp[l];
        int d = m.d;
        ln_fp(h.data(), d, q.ln1w, q.ln1b, x.data());
        float* slot = ring.data() + ((size_t)l * m.K + (t % m.K)) * d;
        memcpy(slot, x.data(), d * sizeof(float));
        for (int i = 0; i < d; i++) {
            float acc = 0.f;
            for (int lag = 0; lag < m.K; lag++) {
                const float* sl = ring.data() +
                    ((size_t)l * m.K + ((t - (m.K - 1 - lag)) % m.K + m.K) % m.K) * d;
                acc += q.ca[lag * d + i] * sl[i];
            }
            x2[i] = acc;
        }
        for (int i = 0; i < d; i++) h[i] += x2[i];
        ln_fp(h.data(), d, q.ln2w, q.ln2b, x.data());
        float sx;
        quantize(x.data(), d, xq.data(), sx);
        gemv_i8(q.fg, q.sg, xq.data(), sx, d, m.ffn, f1.data());
        gemv_i8(q.fu, q.su, xq.data(), sx, d, m.ffn, f2.data());
        silu_mul(f1.data(), f2.data(), m.ffn, f1.data());
        quantize(f1.data(), m.ffn, xq2.data(), sx);
        gemv_i8(q.fd, q.sd, xq2.data(), sx, m.ffn, d, x2.data());
        for (int i = 0; i < d; i++) h[i] += x2[i];
    }

    // ---- unified single-token forward: embed -> per-layer dispatch -> ln_f ----
    void step(int id, int t) {
        int d = m.d;
        const int8_t* row = emb + (size_t)id * d;
        for (int i = 0; i < d; i++) h[i] = emb_s * (float)row[i];
        static const bool dbg = getenv("SLM_DEBUG") != nullptr;
        if (dbg) fprintf(stderr, "h emb:  %.5f %.5f %.5f %.5f\n", h[0], h[1], h[2], h[3]);
        for (int l = 0; l < m.L; l++) {
            if (lp[l].type == T_SSM) body_ssm(l, id);
            else if (lp[l].type == T_CONV) body_conv(l, t);
            else if (lp[l].type == T_DELTA) body_delta(l, t);
            else body_attn(l, t, id);
            if (dbg) fprintf(stderr, "h L%d:   %.5f %.5f %.5f %.5f\n", l, h[0], h[1], h[2], h[3]);
        }
        ln_fp(h.data(), d, lnfw, lnfb, hf.data());
    }

    // ---- batched dense trunk step for MTP (M<=4): weights streamed once ----
    void step_dense_batch(const std::vector<int>& ids, int t) {
        int d = m.d, H = m.heads, M = (int)ids.size();
        if (M > 4) { fprintf(stderr, "M>4 unsupported\n"); exit(1); }
        for (int m_ = 0; m_ < M; m_++) {
            const int8_t* row = emb + (size_t)ids[m_] * d;
            for (int i = 0; i < d; i++) Xb[m_ * d + i] = emb_s * (float)row[i];
        }
        for (int l = 0; l < m.L; l++) {
            const LPar& q = lp[l];
            for (int m_ = 0; m_ < M; m_++) {
                ln_fp(Xb.data() + m_ * d, d, q.ln1w, q.ln1b, x2b.data() + m_ * d);
                quantize(x2b.data() + m_ * d, d, Xqa.data() + m_ * 3 * d, sxA[m_]);
            }
            gemm_i8(q.qkv, q.qkv_s, 3 * d, d, Xqa.data(), sxA.data(), M, Yb.data());
            for (int m_ = 0; m_ < M; m_++) {
                int tt = t + m_;
                memcpy(qkv_v.data(), Yb.data() + (size_t)m_ * 3 * d, 3 * d * sizeof(float));
                int half_ = dh / 2;
                for (int hd = 0; hd < H; hd++)
                    for (int part = 0; part < 2; part++) {
                        float* v = qkv_v.data() + (size_t)part * d + (size_t)hd * dh;
                        for (int i = 0; i < half_; i++) {
                            float a = v[2 * i], b = v[2 * i + 1];
                            float c = rope_cos(tt, i), s = rope_sin(tt, i);
                            v[2 * i] = a * c - b * s;
                            v[2 * i + 1] = a * s + b * c;
                        }
                    }
                attend_at(l, tt, -1);
                memcpy(attb.data() + m_ * d, att.data(), d * sizeof(float));
            }
            for (int m_ = 0; m_ < M; m_++) {
                quantize(attb.data() + m_ * d, d, Xqa.data() + m_ * d, sxA[m_]);
                if (q.o_t)
                    gemv_tern(q.o_t, q.o_a, Xqa.data() + m_ * d, sxA[m_], d, d, Yb.data() + m_ * d);
                else
                    gemv_i8(q.o_w, q.o_s, Xqa.data() + m_ * d, sxA[m_], d, d, Yb.data() + m_ * d);
                for (int i = 0; i < d; i++) Xb[m_ * d + i] += Yb[m_ * d + i];
            }
            for (int m_ = 0; m_ < M; m_++) {
                ln_fp(Xb.data() + m_ * d, d, q.ln2w, q.ln2b, x2b.data() + m_ * d);
                quantize(x2b.data() + m_ * d, d, Xqb.data() + m_ * d, sxB[m_]);
            }
            gemm_i8(q.fg, q.sg, m.ffn, d, Xqb.data(), sxB.data(), M, f1b.data());
            gemm_i8(q.fu, q.su, m.ffn, d, Xqb.data(), sxB.data(), M, f2b.data());
            for (int m_ = 0; m_ < M; m_++)
                silu_mul(f1b.data() + m_ * m.ffn, f2b.data() + m_ * m.ffn, m.ffn,
                         f1b.data() + m_ * m.ffn);
            for (int m_ = 0; m_ < M; m_++) {
                quantize(f1b.data() + m_ * m.ffn, m.ffn, Xqb.data() + m_ * m.ffn, sxB[m_]);
                gemv_i8(q.fd, q.sd, Xqb.data() + m_ * m.ffn, sxB[m_], m.ffn, d,
                        Yb.data() + m_ * d);
                for (int i = 0; i < d; i++) Xb[m_ * d + i] += Yb[m_ * d + i];
            }
        }
        ln_fp(Xb.data() + (M - 1) * d, d, lnfw, lnfb, hf.data());
    }

    // ---- heads ----
    int argmax_tied() {
        int d = m.d;
        float sx;
        static thread_local std::vector<int8_t> hq;
        hq.resize(d);
        quantize(hf.data(), d, hq.data(), sx);
        for (int v = 0; v < m.V; v++)
            logits[v] = emb_s * sx * (float)dot_i8(emb + (size_t)v * d, hq.data(), d);
        return argmax_f(logits.data(), m.V);
    }

    int argmax_head(int j) {
        int d = m.d, h2 = d / 2;
        float sx;
        static thread_local std::vector<int8_t> hq, t1q;
        static thread_local std::vector<float> t1;
        hq.resize(d); t1q.resize(h2); t1.resize(h2);
        quantize(hf.data(), d, hq.data(), sx);
        gemv_i8(h1[j], h1s[j], hq.data(), sx, d, h2, t1.data());
        for (int i = 0; i < h2; i++) t1[i] = gelu_f(t1[i]);
        quantize(t1.data(), h2, t1q.data(), sx);
        gemv_i8(h2p[j], h2s[j], t1q.data(), sx, h2, m.V, logits.data());
        return argmax_f(logits.data(), m.V);
    }
};

// ------------------------------ main ---------------------------------------
int main(int argc, char** argv) {
    std::string model_path, prompts_path, out_path = "bench.json", samples_path = "samples.txt";
    int prompt_len = 256, gen = 128, dump_top = 0, prefill_chunk = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_path = next();
        else if (a == "--prompts") prompts_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--samples") samples_path = next();
        else if (a == "--prompt-len") prompt_len = atoi(next().c_str());
        else if (a == "--prefill-chunk") prefill_chunk = atoi(next().c_str());
        else if (a == "--gen") gen = atoi(next().c_str());
        else if (a == "--dump-top") dump_top = atoi(next().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || prompts_path.empty()) {
        fprintf(stderr, "usage: slm_bench --model M --prompts P [--prompt-len N] [--gen N]\n");
        return 2;
    }

    Model model = load_model(model_path);
    int Tmax = prompt_len + gen + 8;
    if (Tmax > 4000) { fprintf(stderr, "Tmax too large\n"); return 2; }
    Runner R(model, Tmax);
    R.init_rope();

    // parse prompts (one per line, whitespace-separated byte ids)
    std::vector<std::vector<int>> prompts;
    {
        std::ifstream f(prompts_path);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::vector<int> p;
            int v;
            while (ss >> v) p.push_back(v);
            if (!p.empty()) prompts.push_back(p);
        }
    }
    if (prompts.empty()) { fprintf(stderr, "no prompts\n"); return 2; }

    std::string idea = model_path;
    double prefill_sum = 0.0, gen_sum = 0.0;
    long gen_total = 0;
    std::vector<double> tps_per_prompt;
    std::ofstream samples(samples_path, std::ios::binary);

    for (size_t pi = 0; pi < prompts.size(); pi++) {
        auto& P = prompts[pi];
        R.reset();
        int t = 0;
        double tp0 = now_s();
        int n_pre = std::min(prompt_len, (int)P.size());
        if (prefill_chunk > 1 && R.batchable()) {
            // Chunked prefill: step_dense_batch streams weights once per M
            // positions (gemm_i8) instead of once per position (gemv_i8).
            int pc = std::min(prefill_chunk, 4);
            for (int i = 0; i < n_pre; ) {
                std::vector<int> batch;
                batch.reserve(pc);
                for (int j = 0; j < pc && i + j < n_pre; j++)
                    batch.push_back(P[i + j]);
                R.step_dense_batch(batch, t);
                t += (int)batch.size();
                i += (int)batch.size();
            }
        } else {
            for (int i = 0; i < n_pre; i++) {
                R.step(P[i], t);
                t++;
            }
        }
        double tp1 = now_s();
        prefill_sum += (tp1 - tp0);

        if (dump_top && pi == 0) {
            int a = R.argmax_tied();
            std::vector<std::pair<float, int>> top;
            for (int v = 0; v < model.V; v++) top.push_back({R.logits[v], v});
            std::sort(top.begin(), top.end(), [](auto& x, auto& y) { return x.first > y.first; });
            printf("CXX_TOP5:");
            for (int i = 0; i < dump_top && i < (int)top.size(); i++)
                printf(" %d:%.5f", top[i].second, top[i].first);
            printf("\n");
        }

        std::vector<int> out_ids;
        double tg0 = now_s();
        if (model.mtp_k > 0) {
            int emitted = 0;
            while (emitted < gen) {
                int k = std::min(model.mtp_k, gen - emitted);
                std::vector<int> batch;
                for (int j = 0; j < k; j++) {
                    int tok = R.argmax_head(j);
                    out_ids.push_back(tok);
                    batch.push_back(tok);
                    emitted++;
                }
                if (emitted < gen) {
                    R.step_dense_batch(batch, t);
                    t += (int)batch.size();
                } else {
                    break;
                }
            }
        } else {
            for (int i = 0; i < gen; i++) {
                int tok = R.argmax_tied();
                out_ids.push_back(tok);
                R.step(tok, t);
                t++;
            }
        }
        double tg1 = now_s();
        gen_sum += (tg1 - tg0);
        gen_total += (long)out_ids.size();
        double dt = tg1 - tg0;
        tps_per_prompt.push_back(dt > 0 ? out_ids.size() / dt : 0.0);
        fprintf(stderr, "prompt %zu: prefill %.1f ms, gen %zu tok in %.1f ms (%.1f tok/s)\n",
                pi, (tp1 - tp0) * 1e3, out_ids.size(), dt * 1e3,
                dt > 0 ? out_ids.size() / dt : 0.0);

        for (int id : out_ids) samples.put((char)id);
        samples << "\n---\n";
    }
    samples.close();

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double decode_tps = gen_sum > 0 ? gen_total / gen_sum : 0.0;
    double prefill_ms = prompts.empty() ? 0 : 1e3 * prefill_sum / prompts.size();

    FILE* f = fopen(out_path.c_str(), "w");
    fprintf(f, "{\n");
    fprintf(f, "  \"decode_tps\": %.2f,\n", decode_tps);
    fprintf(f, "  \"prefill_ms_avg\": %.1f,\n", prefill_ms);
    fprintf(f, "  \"peak_rss_kb\": %ld,\n", ru.ru_maxrss);
    fprintf(f, "  \"gen_tokens\": %ld,\n", gen_total);
    fprintf(f, "  \"prompt_len\": %d,\n", prompt_len);
    fprintf(f, "  \"gen\": %d,\n", gen);
    fprintf(f, "  \"prompts\": %zu,\n", prompts.size());
    fprintf(f, "  \"tps_per_prompt\": [");
    for (size_t i = 0; i < tps_per_prompt.size(); i++)
        fprintf(f, "%s%.2f", i ? ", " : "", tps_per_prompt[i]);
    fprintf(f, "]\n}\n");
    fclose(f);

    printf("decode_tps=%.2f prefill_ms=%.1f peak_rss_kb=%ld gen_tokens=%ld\n",
           decode_tps, prefill_ms, ru.ru_maxrss, gen_total);
    return 0;
}
