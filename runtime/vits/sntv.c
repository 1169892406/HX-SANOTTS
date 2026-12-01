/*
 * sntv.c —— hx.sanotts 1.1 的 VITS 多说话人推理内核（sherpa-onnx c-api 的薄封装）。
 *
 * # 为什么需要这一层
 *
 * 1.0.x 的内核是 runtime/sanotts.c：自带的 C99 实现，导出
 * snt_load/snt_synth/snt_free/snt_error/snt_sample_rate/snt_hop_length。
 * snt_synth 只吃音素 id，**没有任何 speaker 参数** ⇒ 单说话人。改签名
 * 加个 speaker 是做不到的：那是给一个神经网络推理图换输入维度，
 * 不是加个参数的事。
 *
 * 所以本文件走另一条路：调 sherpa-onnx 的官方 c-api
 * （libsherpa-onnx-c-api.so），它原生支持 VITS 多说话人
 * （SherpaOnnxOfflineTtsGenerate(tts, text, sid, speed)）。
 *
 * # 为什么是 C 而不是 Python wheel
 *
 * 平台的 python 运行时**不装依赖**：runtime_backend_python.go 只校验
 * requirements.lock 的格式，然后 `python3.12 -u worker.py` 起进程，
 * 全程没有 pip install。所以"pip 装 sherpa-onnx"在插件里走不通。
 *
 * 而这台机器本来就带着官方那三个 .so（部署链的一部分，见
 * deployments/voice-runtime/）：libsherpa-onnx-c-api.so + libonnxruntime.so
 * + libsherpa-onnx-cxx-api.so，homex-server 自己就链接着它们。
 * 于是插件只要 ctypes/dlopen 调 c-api 即可：**不新增运行时依赖、
 * 不新增 27 MB 的 onnxruntime 拷贝、不用 pip**。
 *
 * # 依赖解析（容易踩的坑）
 *
 * c-api 的 SONAME 是 libsherpa-onnx-c-api.so，它的 DT_NEEDED 里写着
 * libonnxruntime.so，而这两个 .so 的 RPATH 都是 $ORIGIN ⇒ **必须把
 * libonnxruntime.so 放在 c-api 的同一目录**，否则加载器找不到依赖，
 * dlopen 直接失败（报 "cannot open shared object file"，看不出缺的是
 * onnxruntime）。
 *
 * 所以本文件用 RTLD_GLOBAL 加载 c-api，并让 Python 侧把
 * "插件自带目录"与"平台部署目录"都作为候选搜索路径传进来
 * （sntv_set_lib_dirs）。插件自带目录里放一份 libonnxruntime.so，
 * 于是即使平台目录不可读也能自洽。
 *
 * # 结构体布局
 *
 * 见 sherpa_capi.h：vendored 的最小声明 + probe_layout.c 的构建期对拍。
 *
 * # 线程
 *
 * sherpa-onnx 的 OfflineTts 允许并发 Generate，但同一实例内部有共享
 * 状态 —— 平台侧 voicesvc/synthesizer.go 就用 Mutex 串行化，注释里写着
 * "实测多 goroutine 并发同 sid 会让音频出现截断"。本文件同样串行化：
 * 一把互斥锁覆盖 Generate 全程。
 *
 * # 许可证
 *
 * 本文件是 HOMEX 自有代码（随插件分发，MIT，见仓库 LICENSE）。
 * 它调用 sherpa-onnx（Apache-2.0），模型权重来自 vits-zh-aishell3
 * （AISHELL-3 数据集，Apache-2.0）。详见 CHANGELOG.md 与 manifest.json。
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sherpa_capi.h"

/* ------------------------------------------------------------------ */
/* c-api 函数签名                                                      */
/* ------------------------------------------------------------------ */

typedef const void *(*fn_create)(const sntv_tts_cfg *);
typedef void (*fn_destroy)(const void *);
typedef int32_t (*fn_sample_rate)(const void *);
typedef int32_t (*fn_num_speakers)(const void *);
typedef sntv_audio *(*fn_generate)(const void *, const char *, int32_t, float);
typedef void (*fn_destroy_audio)(sntv_audio *);

/* ------------------------------------------------------------------ */
/* 运行时状态                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    void *dl;                 /* libsherpa-onnx-c-api.so 句柄 */
    fn_create create;
    fn_destroy destroy;
    fn_sample_rate fn_sample_rate;
    fn_num_speakers fn_num_speakers;
    fn_generate generate;
    fn_destroy_audio destroy_audio;
    const void *tts;          /* SherpaOnnxOfflineTts* */
    pthread_mutex_t lock;
    int sample_rate;          /* 缓存下来的采样率 */
    int num_speakers;         /* 缓存下来的说话人数 */
    char err[512];
} sntv_state;

static sntv_state g_st;
static int g_ready;

/* 注入的共享库搜索目录（由 Python 侧在 import 时调用）。 */
static const char *g_libdirs[16];
static int g_libdirs_n;

static void sntv_seterr(sntv_state *st, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(st->err, sizeof(st->err), fmt, ap);
    va_end(ap);
}

/* ------------------------------------------------------------------ */
/* 打开                                                                */
/* ------------------------------------------------------------------ */

/*
 * sntv_open：在 model_dir 里找到 VITS 模型所需文件，装载 c-api，建 tts。
 *
 * model_dir 里需要：
 *   vits-aishell3.onnx / model.onnx / vits.onnx / vits-model.onnx —— 权重
 *   tokens.txt                                    —— token 表
 *   lexicon.txt                                   —— 中文词典（拼音→音素）
 *
 * 返回 0 成功；失败时 sntv_error() 给出中文原因。
 */
int sntv_open(const char *model_dir, int num_threads) {
    sntv_state *st = &g_st;
    if (g_ready) return 0;

    memset(st, 0, sizeof(*st));
    pthread_mutex_init(&st->lock, NULL);

    /* --- 1. 找模型文件 --- */
    char model[1024], tokens[1024], lexicon[1024];
    static const char *const model_names[] = {
        "vits-aishell3.onnx", "model.onnx", "vits.onnx", "vits-model.onnx", NULL
    };
    static const char *const token_names[] = {"tokens.txt", NULL};
    static const char *const lexicon_names[] = {"lexicon.txt", NULL};

    char dir_buf[768];
    snprintf(dir_buf, sizeof(dir_buf), "%s", model_dir ? model_dir : "");
    size_t dl = strlen(dir_buf);
    while (dl > 1 && dir_buf[dl - 1] == '/') dir_buf[--dl] = '\0';

    int found = 0;
    for (int i = 0; model_names[i]; i++) {
        snprintf(model, sizeof(model), "%s/%s", dir_buf, model_names[i]);
        if (access(model, R_OK) == 0) { found = 1; break; }
    }
    if (!found) {
        sntv_seterr(st, "模型目录 %s 里没有 VITS 权重（试过 vits-aishell3.onnx / model.onnx / vits.onnx）", dir_buf);
        return -1;
    }
    int ok_tok = 0, ok_lex = 0;
    for (int i = 0; token_names[i]; i++) {
        snprintf(tokens, sizeof(tokens), "%s/%s", dir_buf, token_names[i]);
        if (access(tokens, R_OK) == 0) { ok_tok = 1; break; }
    }
    for (int i = 0; lexicon_names[i]; i++) {
        snprintf(lexicon, sizeof(lexicon), "%s/%s", dir_buf, lexicon_names[i]);
        if (access(lexicon, R_OK) == 0) { ok_lex = 1; break; }
    }
    if (!ok_tok) {
        sntv_seterr(st, "模型目录 %s 里没有 tokens.txt", dir_buf);
        return -1;
    }
    if (!ok_lex) {
        sntv_seterr(st, "模型目录 %s 里没有 lexicon.txt（中文 VITS 靠词典转音素，缺了无法合成）", dir_buf);
        return -1;
    }

    /* --- 2. 装载 c-api --- */
    static const char *const lib_names[] = {"libsherpa-onnx-c-api.so", NULL};

    /* 候选目录：注入的（插件自带目录 + 平台目录）优先，再补系统默认。 */
    const char *dirs[20];
    int ndirs = 0;
    for (int i = 0; i < g_libdirs_n && ndirs < 16; i++) dirs[ndirs++] = g_libdirs[i];
    dirs[ndirs++] = "/usr/local/lib";
    dirs[ndirs++] = "/usr/lib64";
    dirs[ndirs++] = "/usr/lib";

    for (int i = 0; lib_names[i]; i++) {
        for (int d = 0; d < ndirs; d++) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s", dirs[d], lib_names[i]);
            /* RTLD_GLOBAL：让 c-api 的依赖（libonnxruntime.so）在全局作用域
             * 可见，dlopen 才不会因"依赖已加载但符号不在全局"而失败。 */
            st->dl = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
            if (st->dl) break;
        }
        if (st->dl) break;
    }
    if (!st->dl) {
        /* 最后让 ld.so 自己按 SONAME 找（ldconfig 缓存里有就能找到）。 */
        st->dl = dlopen("libsherpa-onnx-c-api.so", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!st->dl) {
        sntv_seterr(st, "加载 libsherpa-onnx-c-api.so 失败：%s。"
                      "（它依赖 libonnxruntime.so，两个 .so 必须在同一目录）", dlerror());
        return -1;
    }

    /* --- 3. 取符号 --- */
    st->create = (fn_create)dlsym(st->dl, "SherpaOnnxCreateOfflineTts");
    st->destroy = (fn_destroy)dlsym(st->dl, "SherpaOnnxDestroyOfflineTts");
    st->fn_sample_rate = (fn_sample_rate)dlsym(st->dl, "SherpaOnnxOfflineTtsSampleRate");
    st->fn_num_speakers = (fn_num_speakers)dlsym(st->dl, "SherpaOnnxOfflineTtsNumSpeakers");
    st->generate = (fn_generate)dlsym(st->dl, "SherpaOnnxOfflineTtsGenerate");
    st->destroy_audio = (fn_destroy_audio)dlsym(st->dl, "SherpaOnnxDestroyOfflineTtsGeneratedAudio");
    if (!st->create || !st->destroy || !st->fn_sample_rate || !st->fn_num_speakers ||
        !st->generate || !st->destroy_audio) {
        sntv_seterr(st, "libsherpa-onnx-c-api.so 缺少需要的符号（版本不匹配？）");
        return -1;
    }

    /* --- 4. 建 tts --- */
    sntv_tts_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model.vits.model = model;
    cfg.model.vits.lexicon = lexicon;
    cfg.model.vits.tokens = tokens;
    cfg.model.vits.data_dir = NULL;
    cfg.model.vits.noise_scale = 0.667f;   /* sherpa 的默认值 */
    cfg.model.vits.noise_scale_w = 0.8f;   /* sherpa 的默认值 */
    cfg.model.vits.length_scale = 1.0f;
    cfg.model.num_threads = num_threads > 0 ? num_threads : 2;
    cfg.model.debug = 0;
    cfg.model.provider = "cpu";
    cfg.max_num_sentences = 1;

    st->tts = st->create(&cfg);
    if (!st->tts) {
        sntv_seterr(st, "VITS 模型装载失败（%s）：模型可能没下完整，或与 c-api 版本不匹配", model);
        return -1;
    }

    st->sample_rate = st->fn_sample_rate(st->tts);
    st->num_speakers = st->fn_num_speakers(st->tts);
    if (st->sample_rate <= 0) {
        sntv_seterr(st, "读不出模型采样率（c-api 版本可能不兼容）");
        st->destroy(st->tts);
        st->tts = NULL;
        return -1;
    }
    if (st->num_speakers <= 0) {
        sntv_seterr(st, "模型里没有说话人（c-api 版本可能不兼容）");
        st->destroy(st->tts);
        st->tts = NULL;
        return -1;
    }

    g_ready = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* 合成                                                                */
/* ------------------------------------------------------------------ */

/*
 * sntv_synth：合成一句文本。
 *
 *   text        UTF-8 文本
 *   sid         说话人 id（0..num_speakers-1；越界会被夹到合法范围）
 *   speed       语速倍率（1.0 = 原生；>1 更快）
 *   out_pcm     返回 float 采样点（调用方负责 sntv_free）
 *   out_samples 返回采样点数
 *
 * 返回 0 成功。
 */
int sntv_synth(const char *text, int32_t sid, float speed,
               float **out_pcm, int32_t *out_samples) {
    sntv_state *st = &g_st;
    if (!g_ready || !st->tts) return -1;
    if (!text || !*text || !out_pcm || !out_samples) return -1;

    if (sid < 0) sid = 0;
    if (sid >= st->num_speakers) sid = st->num_speakers - 1;
    if (!(speed > 0.0f)) speed = 1.0f;

    pthread_mutex_lock(&st->lock);
    sntv_audio *audio = st->generate(st->tts, text, sid, speed);
    pthread_mutex_unlock(&st->lock);

    if (!audio || audio->n <= 0 || !audio->samples) {
        if (audio) st->destroy_audio(audio);
        sntv_seterr(st, "VITS 合成失败：结果为空（文本可能含模型不支持的字符）");
        return -1;
    }

    /* 拷一份出来再释放 c-api 的缓冲：调用方拿到的内存与 c-api 解耦。 */
    int32_t n = audio->n;
    float *buf = (float *)malloc(sizeof(float) * (size_t)n);
    if (!buf) {
        st->destroy_audio(audio);
        sntv_seterr(st, "分配 %d 个采样点的内存失败", n);
        return -1;
    }
    memcpy(buf, audio->samples, sizeof(float) * (size_t)n);
    st->destroy_audio(audio);

    *out_pcm = buf;
    *out_samples = n;
    return 0;
}

void sntv_free(float *pcm) {
    if (pcm) free(pcm);
}

int sntv_sample_rate(void) { return g_ready ? g_st.sample_rate : 0; }
int sntv_num_speakers(void) { return g_ready ? g_st.num_speakers : 0; }

const char *sntv_error(void) { return g_st.err; }

void sntv_close(void) {
    sntv_state *st = &g_st;
    if (st->tts) {
        st->destroy(st->tts);
        st->tts = NULL;
    }
    if (st->dl) {
        dlclose(st->dl);
        st->dl = NULL;
    }
    g_ready = 0;
}

/*
 * 注入共享库搜索目录（由 Python 侧在 import 时调用）。
 * 传入的目录按优先级排列（前面的先试）。
 */
int sntv_set_lib_dirs(const char *const *dirs, int n) {
    if (!dirs || n <= 0) return -1;
    if (n > 16) n = 16;
    for (int i = 0; i < n; i++) g_libdirs[i] = dirs[i];
    g_libdirs_n = n;
    return 0;
}
