/*
 * sherpa_capi.h —— 本插件 vendored 的 sherpa-onnx c-api **最小声明**。
 *
 * # 为什么 vendored 而不是 include 上游 c-api.h
 *
 * 1. **分发路径**：上游头文件在 Go module 缓存里
 *    （/root/go/pkg/mod/github.com/k2-fsa/sherpa-onnx-go-linux@v1.13.8/c-api.h），
 *    那是**构建机**的路径；插件作者在别的机器上编译就找不到它，
 *    而这个插件的构建约定就是"一台机器编好、按架构分发预编译 .so"。
 *    vendored 一份最小声明，编译只需要本目录下的两个文件。
 *
 * 2. **稳定性**：上游 c-api.h 里塞了 kokoro/matcha/kitten/zipvoice/pocket/
 *    supertonic 等一堆**按模型类型分支**的子配置。以后上游加一个模型类型，
 *    就可能在中间插字段、改布局 —— 直接 include 编译出来的东西，换一版库
 *    就可能与库的真实布局错位（表现为随机崩溃或静默乱码）。
 *
 *    vendored 的代价是"要自己维护"，所以配套 probe_layout.c：
 *    **构建时**用它把 vendored 声明与上游真实头文件逐字段对拍
 *    （offsetof + sizeof 全等），对不上就**构建失败**。
 *    这比"相信我数对了"可靠 —— 偏移量是编译器算的，不是人算的。
 *
 * 3. **许可**：本头文件是按上游 Apache-2.0 头文件的结构声明**重写**的
 *    （不是复制粘贴上游代码），字段名与顺序来自上游 API 契约。
 *    上游版权声明见 NOTICE.md。
 *
 * # 字段布局（sherpa-onnx v1.13.8，x86-64）
 *
 * 全部字段的偏移量由 probe_layout.c 校验；本文件里的占位数组大小
 * （_matcha / _kokoro / ...）必须与上游子结构的 sizeof 完全一致，
 * 否则 model.vits 之后的字段（num_threads / debug / provider）会错位。
 */
#ifndef SNTV_SHERPA_CAPI_H
#define SNTV_SHERPA_CAPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- SherpaOnnxOfflineTtsVitsModelConfig（c-api.h:2257）---- */
typedef struct {
    const char *model;
    const char *lexicon;
    const char *tokens;
    const char *data_dir;
    float noise_scale;
    float noise_scale_w;
    float length_scale;
    const char *dict_dir;
} sntv_vits_cfg;

/* ---- SherpaOnnxOfflineTtsModelConfig（c-api.h:2409）---- */
typedef struct {
    sntv_vits_cfg vits;
    int32_t num_threads;
    int32_t debug;
    const char *provider;
    /*
     * 下面这些是上游按模型类型分支的子配置占位（matcha / kokoro /
     * kitten / zipvoice / pocket / supertonic）。本插件只用 VITS，
     * 但它们在结构体里**占着位置**，必须原样保留，否则后面的字段会错位。
     * 大小由 probe_layout.c 对拍校验。
     */
    char _matcha[56];
    char _kokoro[64];
    char _kitten[40];
    char _zipvoice[56];
    char _pocket[72];
    char _supertonic[56];
} sntv_model_cfg;

/* ---- SherpaOnnxOfflineTtsConfig（c-api.h:2450）---- */
typedef struct {
    sntv_model_cfg model;
    const char *rule_fsts;
    int32_t max_num_sentences;
    const char *rule_fars;
    float silence_scale;
} sntv_tts_cfg;

/* ---- SherpaOnnxGeneratedAudio（c-api.h:2470）---- */
typedef struct {
    const float *samples;
    int32_t n;
    int32_t sample_rate;
} sntv_audio;

/* ---- SherpaOnnxGenerationConfig（c-api.h:2727）---- */
typedef struct {
    float silence_scale;
    float speed;
    int32_t sid;
    const float *reference_audio;
    int32_t reference_audio_len;
    int32_t reference_sample_rate;
    const char *reference_text;
    int32_t num_steps;
    const char *extra;
} sntv_gen_cfg;

#ifdef __cplusplus
}
#endif

#endif /* SNTV_SHERPA_CAPI_H */
