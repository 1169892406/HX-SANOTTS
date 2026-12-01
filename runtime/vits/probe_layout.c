/*
 * probe_layout.c —— 校验本插件 vendored 的 c-api 结构体布局与真实头文件**逐字节一致**。
 *
 * 跑法（构建时用，不是运行时）：
 *   gcc -O2 -o /tmp/probe_layout probe_layout.c \
 *       -I/root/go/pkg/mod/github.com/k2-fsa/sherpa-onnx-go-linux@v1.13.8
 *   /tmp/probe_layout
 *
 * 它同时 include 两份头：
 *   · 上游真实头（c-api.h，Apache-2.0）
 *   · 本插件 vendored 的最小声明（sherpa_capi.h）
 * 然后对**每一个字段**打印 offsetof 与 sizeof，两边不等就报 FAIL。
 *
 * 为什么要有这个文件：sntv.c 里那几个结构体是手写的（为了让插件不依赖
 * 上游头文件的分发路径），手写就可能写错一个字节 —— 而一个字节的偏差
 * 在 c-api 里就是"读出别人的指针"，表现为随机崩溃或静默的乱码。
 * 与其相信"我数对了"，不如让编译器把两边的偏移量逐个对一遍。
 */
#include <stdio.h>
#include <stddef.h>

/* 上游真实头（仅用于对拍，不进包）。 */
#include "c-api.h"

/* 本插件 vendored 的最小声明。 */
#include "sherpa_capi.h"

static int failures = 0;

#define CHECK(expr, what)                                              \
    do {                                                               \
        if (!(expr)) {                                                 \
            printf("FAIL: %s\n", (what));                               \
            failures++;                                                \
        }                                                              \
    } while (0)

#define SAME_OFFSET(T1, F1, T2, F2, what)                              \
    do {                                                               \
        size_t o1 = offsetof(T1, F1);                                  \
        size_t o2 = offsetof(T2, F2);                                  \
        if (o1 != o2) {                                                \
            printf("FAIL: %-28s 上游偏移 %zu != vendored 偏移 %zu\n",  \
                   (what), o1, o2);                                    \
            failures++;                                                \
        } else {                                                       \
            printf("ok  : %-28s 偏移 %zu\n", (what), o1);              \
        }                                                              \
    } while (0)

int main(void) {
    printf("== 上游头文件版本校验 ==\n");
    printf("sizeof(SherpaOnnxOfflineTtsVitsModelConfig) 上游=%zu vendored=%zu\n",
           sizeof(SherpaOnnxOfflineTtsVitsModelConfig),
           sizeof(sntv_vits_cfg));
    CHECK(sizeof(SherpaOnnxOfflineTtsVitsModelConfig) == sizeof(sntv_vits_cfg),
          "VitsModelConfig 总大小");
    CHECK(sizeof(SherpaOnnxOfflineTtsModelConfig) == sizeof(sntv_model_cfg),
          "ModelConfig 总大小");
    CHECK(sizeof(SherpaOnnxOfflineTtsConfig) == sizeof(sntv_tts_cfg),
          "TtsConfig 总大小");
    CHECK(sizeof(SherpaOnnxGeneratedAudio) == sizeof(sntv_audio),
          "GeneratedAudio 总大小");

    printf("\n== VitsModelConfig 字段偏移 ==\n");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, model, sntv_vits_cfg, model, "vits.model");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, lexicon, sntv_vits_cfg, lexicon, "vits.lexicon");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, tokens, sntv_vits_cfg, tokens, "vits.tokens");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, data_dir, sntv_vits_cfg, data_dir, "vits.data_dir");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, noise_scale, sntv_vits_cfg, noise_scale, "vits.noise_scale");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, noise_scale_w, sntv_vits_cfg, noise_scale_w, "vits.noise_scale_w");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, length_scale, sntv_vits_cfg, length_scale, "vits.length_scale");
    SAME_OFFSET(SherpaOnnxOfflineTtsVitsModelConfig, dict_dir, sntv_vits_cfg, dict_dir, "vits.dict_dir");

    printf("\n== ModelConfig 字段偏移 ==\n");
    SAME_OFFSET(SherpaOnnxOfflineTtsModelConfig, vits, sntv_model_cfg, vits, "model.vits");
    SAME_OFFSET(SherpaOnnxOfflineTtsModelConfig, num_threads, sntv_model_cfg, num_threads, "model.num_threads");
    SAME_OFFSET(SherpaOnnxOfflineTtsModelConfig, debug, sntv_model_cfg, debug, "model.debug");
    SAME_OFFSET(SherpaOnnxOfflineTtsModelConfig, provider, sntv_model_cfg, provider, "model.provider");

    printf("\n== TtsConfig 字段偏移 ==\n");
    SAME_OFFSET(SherpaOnnxOfflineTtsConfig, model, sntv_tts_cfg, model, "config.model");
    SAME_OFFSET(SherpaOnnxOfflineTtsConfig, rule_fsts, sntv_tts_cfg, rule_fsts, "config.rule_fsts");
    SAME_OFFSET(SherpaOnnxOfflineTtsConfig, max_num_sentences, sntv_tts_cfg, max_num_sentences, "config.max_num_sentences");
    SAME_OFFSET(SherpaOnnxOfflineTtsConfig, rule_fars, sntv_tts_cfg, rule_fars, "config.rule_fars");
    SAME_OFFSET(SherpaOnnxOfflineTtsConfig, silence_scale, sntv_tts_cfg, silence_scale, "config.silence_scale");

    printf("\n== GeneratedAudio 字段偏移 ==\n");
    SAME_OFFSET(SherpaOnnxGeneratedAudio, samples, sntv_audio, samples, "audio.samples");
    SAME_OFFSET(SherpaOnnxGeneratedAudio, n, sntv_audio, n, "audio.n");
    SAME_OFFSET(SherpaOnnxGeneratedAudio, sample_rate, sntv_audio, sample_rate, "audio.sample_rate");

    printf("\n== GenerationConfig 字段偏移 ==\n");
    SAME_OFFSET(SherpaOnnxGenerationConfig, silence_scale, sntv_gen_cfg, silence_scale, "gen.silence_scale");
    SAME_OFFSET(SherpaOnnxGenerationConfig, speed, sntv_gen_cfg, speed, "gen.speed");
    SAME_OFFSET(SherpaOnnxGenerationConfig, sid, sntv_gen_cfg, sid, "gen.sid");
    SAME_OFFSET(SherpaOnnxGenerationConfig, reference_audio, sntv_gen_cfg, reference_audio, "gen.reference_audio");
    SAME_OFFSET(SherpaOnnxGenerationConfig, reference_audio_len, sntv_gen_cfg, reference_audio_len, "gen.reference_audio_len");
    SAME_OFFSET(SherpaOnnxGenerationConfig, reference_sample_rate, sntv_gen_cfg, reference_sample_rate, "gen.reference_sample_rate");
    SAME_OFFSET(SherpaOnnxGenerationConfig, reference_text, sntv_gen_cfg, reference_text, "gen.reference_text");
    SAME_OFFSET(SherpaOnnxGenerationConfig, num_steps, sntv_gen_cfg, num_steps, "gen.num_steps");
    SAME_OFFSET(SherpaOnnxGenerationConfig, extra, sntv_gen_cfg, extra, "gen.extra");
    CHECK(sizeof(SherpaOnnxGenerationConfig) == sizeof(sntv_gen_cfg), "GenerationConfig 总大小");

    printf("\n%s（失败 %d 项）\n", failures ? "=== 布局不一致 ===" : "=== 布局完全一致 ===", failures);
    return failures ? 1 : 0;
}
