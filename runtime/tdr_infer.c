/*
 * tdr_infer.c - Minimal C inference runtime for TDR-Net (TD01 format)
 *
 * Designed for smartphone-class ARM64 CPUs (aarch64).
 * - Ternary weights: matmul is add/sub only (no weight multiply)
 * - Diagonal recurrence: O(D) per token, constant memory, no KV cache
 * - Byte-level: no tokenizer
 *
 * Build:
 *   cc -O3 -std=c11 -o tdr_infer tdr_infer.c -lm
 *   # ARM64 with NEON (auto-vectorized by compiler at -O3):
 *   cc -O3 -std=c11 -march=armv8-a -o tdr_infer tdr_infer.c -lm
 *
 * Run:
 *   ./tdr_infer model.td01 "ROMEO:" 200 0.8 40
 */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/time.h>
#include <sys/resource.h>
#endif

/* --------- utils --------- */
static double now_ms(void) {
#ifdef _WIN32
    return (double)GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

static long rss_kb(void) {
#ifdef _WIN32
    return 0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return ru.ru_maxrss / 1024;
#else
        return ru.ru_maxrss; /* kB on Linux */
#endif
    }
    return 0;
#endif
}

static void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) die("out of memory");
    return p;
}

static float frand(void) {
    return (float)rand() / (float)RAND_MAX;
}

/* --------- tensor --------- */
typedef struct {
    char name[128];
    int ndim;
    int shape[4];
    int dtype; /* 0=f32, 1=i8 */
    int nbytes;
    void *data;
} Tensor;

static float *t_f32(Tensor *t) { return (float *)t->data; }
static int8_t *t_i8(Tensor *t) { return (int8_t *)t->data; }

/* --------- model --------- */
typedef struct {
    int vocab_size;
    int d_model;
    int n_layers;
    int d_ffn;
    int conv_kernel;
    int n_tensors;
    Tensor *tensors;

    /* looked-up tensors (owned by tensors array) */
    Tensor *embed;    /* (V,D) f32 */
    Tensor *norm_f;   /* (D) f32 */

    /* per layer */
    Tensor **ln1;      /* (D) f32 */
    Tensor **dwconv;   /* (D,1,K) f32 */
    Tensor **w_gate_w; Tensor **w_gate_s; /* (D,D) i8, (D,1) f32 */
    Tensor **w_value_w;Tensor **w_value_s;
    Tensor **w_out_w;  Tensor **w_out_s;
    Tensor **ln2;      /* (D) f32 */
    Tensor **ffn_gate_w; Tensor **ffn_gate_s; /* (F,D) */
    Tensor **ffn_up_w;   Tensor **ffn_up_s;
    Tensor **ffn_down_w; Tensor **ffn_down_s; /* (D,F) */
} Model;

static Tensor *find_tensor(Model *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    fprintf(stderr, "missing tensor: %s\n", name);
    die("tensor not found");
    return NULL;
}

static Model *load_model(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4) die("bad file");
    if (memcmp(magic, "TD01", 4) != 0) die("bad magic (expected TD01)");

    Model *m = (Model *)xmalloc(sizeof(Model));
    memset(m, 0, sizeof(Model));
    if (fread(&m->vocab_size, 4, 1, f) != 1) die("read");
    if (fread(&m->d_model, 4, 1, f) != 1) die("read");
    if (fread(&m->n_layers, 4, 1, f) != 1) die("read");
    if (fread(&m->d_ffn, 4, 1, f) != 1) die("read");
    if (fread(&m->conv_kernel, 4, 1, f) != 1) die("read");
    if (fread(&m->n_tensors, 4, 1, f) != 1) die("read");

    m->tensors = (Tensor *)xmalloc(sizeof(Tensor) * m->n_tensors);
    for (int i = 0; i < m->n_tensors; i++) {
        Tensor *t = &m->tensors[i];
        memset(t, 0, sizeof(Tensor));
        int name_len = 0;
        if (fread(&name_len, 4, 1, f) != 1) die("read name_len");
        if (name_len < 0 || name_len >= (int)sizeof(t->name)) die("bad name_len");
        if (fread(t->name, 1, name_len, f) != (size_t)name_len) die("read name");
        t->name[name_len] = '\0';
        if (fread(&t->ndim, 4, 1, f) != 1) die("read ndim");
        if (t->ndim < 0 || t->ndim > 4) die("bad ndim");
        for (int d = 0; d < t->ndim; d++) {
            if (fread(&t->shape[d], 4, 1, f) != 1) die("read shape");
        }
        if (fread(&t->dtype, 4, 1, f) != 1) die("read dtype");
        if (fread(&t->nbytes, 4, 1, f) != 1) die("read nbytes");
        t->data = xmalloc(t->nbytes);
        if (fread(t->data, 1, t->nbytes, f) != (size_t)t->nbytes) die("read data");
    }
    fclose(f);

    /* wire up */
    m->embed = find_tensor(m, "embed.weight");
    m->norm_f = find_tensor(m, "norm_f.weight");
    m->ln1 = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->dwconv = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->w_gate_w = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->w_gate_s = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->w_value_w = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->w_value_s = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->w_out_w = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->w_out_s = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ln2 = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ffn_gate_w = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ffn_gate_s = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ffn_up_w = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ffn_up_s = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ffn_down_w = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);
    m->ffn_down_s = (Tensor **)xmalloc(sizeof(Tensor*) * m->n_layers);

    for (int i = 0; i < m->n_layers; i++) {
        char buf[128];
        snprintf(buf, sizeof(buf), "blocks.%d.norm1.weight", i); m->ln1[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.dwconv.weight", i); m->dwconv[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.w_gate.weight_ternary", i); m->w_gate_w[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.w_gate.scale", i); m->w_gate_s[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.w_value.weight_ternary", i); m->w_value_w[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.w_value.scale", i); m->w_value_s[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.w_out.weight_ternary", i); m->w_out_w[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.w_out.scale", i); m->w_out_s[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.norm2.weight", i); m->ln2[i] = find_tensor(m, buf);
        /* ffn */
        snprintf(buf, sizeof(buf), "blocks.%d.ffn.w_gate.weight_ternary", i); m->ffn_gate_w[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.ffn.w_gate.scale", i); m->ffn_gate_s[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.ffn.w_up.weight_ternary", i); m->ffn_up_w[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.ffn.w_up.scale", i); m->ffn_up_s[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.ffn.w_down.weight_ternary", i); m->ffn_down_w[i] = find_tensor(m, buf);
        snprintf(buf, sizeof(buf), "blocks.%d.ffn.w_down.scale", i); m->ffn_down_s[i] = find_tensor(m, buf);
    }
    return m;
}

/* --------- math --------- */
static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float siluf(float x) {
    return x * sigmoidf_fast(x);
}

/*
 * Ternary linear: out[o] = scale[o] * sum_i(w[o*n+i] * x[i])
 * where w values are in {-1, 0, +1}.
 * No multiply by weight: just add/sub.
 */
static void ternary_linear(float *out, const int8_t *w, const float *scale,
                           const float *x, int n_out, int n_in) {
    for (int o = 0; o < n_out; o++) {
        float acc = 0.0f;
        const int8_t *row = w + o * n_in;
        /* simple loop; compiler auto-vectorizes at -O3 on ARM NEON */
        for (int i = 0; i < n_in; i++) {
            int8_t wi = row[i];
            if (wi == 1) acc += x[i];
            else if (wi == -1) acc -= x[i];
            /* wi == 0: skip */
        }
        out[o] = acc * scale[o];
    }
}

/* --------- state --------- */
typedef struct {
    float *rec_state;   /* [n_layers * d_model] */
    float *conv_state;  /* [n_layers * d_model * (K-1)] */
} State;

static State *alloc_state(const Model *m) {
    State *s = (State *)xmalloc(sizeof(State));
    int d = m->d_model;
    int k = m->conv_kernel;
    s->rec_state = (float *)xmalloc(sizeof(float) * m->n_layers * d);
    s->conv_state = (float *)xmalloc(sizeof(float) * m->n_layers * d * (k - 1));
    memset(s->rec_state, 0, sizeof(float) * m->n_layers * d);
    memset(s->conv_state, 0, sizeof(float) * m->n_layers * d * (k - 1));
    return s;
}

/* --------- forward one token --------- */
static void forward_token(const Model *m, State *st, int token, float *logits,
                          float *scratch_x, float *scratch_r, float *scratch_tmp1,
                          float *scratch_tmp2, float *scratch_ffn) {
    int d = m->d_model;
    int k = m->conv_kernel;
    int ffn = m->d_ffn;

    /* embed */
    const float *emb = t_f32(m->embed) + token * d;
    for (int i = 0; i < d; i++) scratch_x[i] = emb[i];

    for (int l = 0; l < m->n_layers; l++) {
        float *rec = st->rec_state + l * d;
        float *cst = st->conv_state + l * d * (k - 1);

        /* norm1 */
        rmsnorm(scratch_r, scratch_x, t_f32(m->ln1[l]), d);

        /* depthwise causal conv: output = sum_j w[j] * window[j], window = [state..., r] */
        const float *cw = t_f32(m->dwconv[l]); /* (D,1,K) */
        for (int i = 0; i < d; i++) {
            float acc = 0.0f;
            /* state has K-1 values */
            for (int j = 0; j < k - 1; j++) {
                acc += cw[i * k + j] * cst[i * (k - 1) + j];
            }
            acc += cw[i * k + (k - 1)] * scratch_r[i];
            scratch_tmp1[i] = scratch_r[i] + acc; /* r + conv(r) */
        }
        /* update conv state: shift left, append r */
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < k - 2; j++) {
                cst[i * (k - 1) + j] = cst[i * (k - 1) + j + 1];
            }
            cst[i * (k - 1) + (k - 2)] = scratch_r[i];
        }

        /* gate and value projections */
        ternary_linear(scratch_r, t_i8(m->w_gate_w[l]), t_f32(m->w_gate_s[l]), scratch_tmp1, d, d);
        ternary_linear(scratch_tmp2, t_i8(m->w_value_w[l]), t_f32(m->w_value_s[l]), scratch_tmp1, d, d);

        /* recurrence: s = (1-g)*s + g*v ; and build gated input r_gate = tmp1 * silu(s) */
        for (int i = 0; i < d; i++) {
            float g = sigmoidf_fast(scratch_r[i]);
            rec[i] = (1.0f - g) * rec[i] + g * scratch_tmp2[i];
            scratch_r[i] = scratch_tmp1[i] * siluf(rec[i]); /* reuse scratch_r as gated */
        }

        /* out projection */
        ternary_linear(scratch_tmp2, t_i8(m->w_out_w[l]), t_f32(m->w_out_s[l]), scratch_r, d, d);
        for (int i = 0; i < d; i++) scratch_x[i] += scratch_tmp2[i];

        /* FFN */
        rmsnorm(scratch_r, scratch_x, t_f32(m->ln2[l]), d);
        ternary_linear(scratch_tmp1, t_i8(m->ffn_gate_w[l]), t_f32(m->ffn_gate_s[l]), scratch_r, ffn, d); /* gate */
        ternary_linear(scratch_ffn, t_i8(m->ffn_up_w[l]), t_f32(m->ffn_up_s[l]), scratch_r, ffn, d);     /* up */
        for (int i = 0; i < ffn; i++) scratch_ffn[i] = siluf(scratch_tmp1[i]) * scratch_ffn[i];
        ternary_linear(scratch_tmp2, t_i8(m->ffn_down_w[l]), t_f32(m->ffn_down_s[l]), scratch_ffn, d, ffn);
        for (int i = 0; i < d; i++) scratch_x[i] += scratch_tmp2[i];
    }

    /* final norm */
    rmsnorm(scratch_r, scratch_x, t_f32(m->norm_f), d);

    /* logits = embed_weight @ r (tied embedding) */
    const float *E = t_f32(m->embed);
    int V = m->vocab_size;
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        const float *row = E + v * d;
        for (int i = 0; i < d; i++) acc += row[i] * scratch_r[i];
        logits[v] = acc;
    }
}

/* --------- sampling --------- */
static int argmax(const float *logits, int n) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

static int sample_topk(const float *logits, int n, float temperature, int top_k) {
    if (temperature <= 0.0f) return argmax(logits, n);
    if (top_k <= 0 || top_k > n) top_k = n;

    /* copy and find top-k threshold */
    float *tmp = (float *)xmalloc(sizeof(float) * n);
    for (int i = 0; i < n; i++) tmp[i] = logits[i] / temperature;

    /* partial selection: find k-th largest */
    /* simple O(n*k) for small vocab (256) */
    float thresh = -1e30f;
    for (int t = 0; t < top_k; t++) {
        int bi = -1;
        float bv = -1e30f;
        for (int i = 0; i < n; i++) {
            if (tmp[i] > bv) { bv = tmp[i]; bi = i; }
        }
        thresh = bv;
        if (t == top_k - 1) break;
        tmp[bi] = -1e30f; /* remove */
    }
    /* restore */
    for (int i = 0; i < n; i++) tmp[i] = logits[i] / temperature;

    /* softmax over those >= thresh */
    float maxv = -1e30f;
    for (int i = 0; i < n; i++) if (tmp[i] >= thresh && tmp[i] > maxv) maxv = tmp[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        if (tmp[i] >= thresh) { tmp[i] = expf(tmp[i] - maxv); sum += tmp[i]; }
        else tmp[i] = 0.0f;
    }
    float r = frand() * sum;
    float c = 0.0f;
    int last = 0;
    for (int i = 0; i < n; i++) {
        if (tmp[i] > 0) {
            c += tmp[i];
            last = i;
            if (c >= r) { free(tmp); return i; }
        }
    }
    free(tmp);
    return last;
}

/* --------- main --------- */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s model.td01 [prompt] [max_tokens] [temperature] [top_k] [seed]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *prompt = argc > 2 ? argv[2] : "Once upon a time";
    int max_tokens = argc > 3 ? atoi(argv[3]) : 200;
    float temperature = argc > 4 ? (float)atof(argv[4]) : 0.8f;
    int top_k = argc > 5 ? atoi(argv[5]) : 40;
    unsigned int seed = argc > 6 ? (unsigned int)atoi(argv[6]) : 42;
    srand(seed);

    fprintf(stderr, "Loading model: %s\n", model_path);
    Model *m = load_model(model_path);
    fprintf(stderr, "Config: vocab=%d d_model=%d layers=%d d_ffn=%d kernel=%d\n",
            m->vocab_size, m->d_model, m->n_layers, m->d_ffn, m->conv_kernel);
    fprintf(stderr, "Tensors: %d  RSS: %ld kB\n", m->n_tensors, rss_kb());

    int d = m->d_model;
    int V = m->vocab_size;
    State *st = alloc_state(m);
    float *logits = (float *)xmalloc(sizeof(float) * V);
    float *scratch_x = (float *)xmalloc(sizeof(float) * d);
    float *scratch_r = (float *)xmalloc(sizeof(float) * d);
    float *scratch_tmp1 = (float *)xmalloc(sizeof(float) * (m->d_ffn > d ? m->d_ffn : d));
    float *scratch_tmp2 = (float *)xmalloc(sizeof(float) * (m->d_ffn > d ? m->d_ffn : d));
    float *scratch_ffn = (float *)xmalloc(sizeof(float) * m->d_ffn);

    /* prefill prompt */
    int prompt_len = (int)strlen(prompt);
    if (prompt_len == 0) {
        prompt = "\n";
        prompt_len = 1;
    }
    double t0 = now_ms();
    for (int i = 0; i < prompt_len; i++) {
        int tok = (unsigned char)prompt[i];
        forward_token(m, st, tok, logits, scratch_x, scratch_r, scratch_tmp1, scratch_tmp2, scratch_ffn);
    }
    double t_prefill = now_ms() - t0;

    /* print prompt */
    printf("%s", prompt);
    fflush(stdout);

    /* generate */
    double t1 = now_ms();
    int next = sample_topk(logits, V, temperature, top_k);
    for (int i = 0; i < max_tokens; i++) {
        unsigned char c = (unsigned char)next;
        /* print byte */
        putchar(c);
        fflush(stdout);
        forward_token(m, st, next, logits, scratch_x, scratch_r, scratch_tmp1, scratch_tmp2, scratch_ffn);
        next = sample_topk(logits, V, temperature, top_k);
    }
    double t_gen = now_ms() - t1;
    printf("\n");

    double prefill_tps = prompt_len > 0 ? (prompt_len / (t_prefill / 1000.0)) : 0.0;
    double decode_tps = max_tokens > 0 ? (max_tokens / (t_gen / 1000.0)) : 0.0;
    double ms_per_tok = max_tokens > 0 ? (t_gen / max_tokens) : 0.0;

    fprintf(stderr, "\n--- BENCH ---\n");
    fprintf(stderr, "prompt_bytes: %d\n", prompt_len);
    fprintf(stderr, "prefill_ms: %.2f\n", t_prefill);
    fprintf(stderr, "prefill_tok_per_s: %.2f\n", prefill_tps);
    fprintf(stderr, "generated_tokens: %d\n", max_tokens);
    fprintf(stderr, "decode_ms: %.2f\n", t_gen);
    fprintf(stderr, "decode_tok_per_s: %.2f\n", decode_tps);
    fprintf(stderr, "ms_per_tok: %.3f\n", ms_per_tok);
    fprintf(stderr, "rss_kb: %ld\n", rss_kb());
    fprintf(stderr, "temperature: %.2f  top_k: %d  seed: %u\n", temperature, top_k, seed);

    /* Also emit a JSON line for easy parsing */
    fprintf(stderr, "JSON:{\"prompt_bytes\":%d,\"prefill_ms\":%.2f,\"prefill_tok_per_s\":%.2f,\"generated_tokens\":%d,\"decode_ms\":%.2f,\"decode_tok_per_s\":%.2f,\"ms_per_tok\":%.3f,\"rss_kb\":%ld}\n",
            prompt_len, t_prefill, prefill_tps, max_tokens, t_gen, decode_tps, ms_per_tok, rss_kb());

    free(st->rec_state); free(st->conv_state); free(st);
    free(logits); free(scratch_x); free(scratch_r); free(scratch_tmp1); free(scratch_tmp2); free(scratch_ffn);
    /* model memory intentionally not freed (process exit) */
    return 0;
}
