#!/usr/bin/env python3
"""sanotts_vits —— hx.sanotts 1.1 的 VITS 多说话人后端。

# 这个模块解决什么

1.0.x 的合成路径是「自带的 C 内核 + Piper 音素前端」，那条路只能出**一个**音色
（`snt_synth` 只吃音素 id，没有 speaker 参数）。VITS-zh-aishell3 是**多说话人**
模型（174 个 speaker），要支持它就得换一条推理路径 —— 本模块就是那条路径。

# 为什么不 pip 装 sherpa-onnx

平台的 python 运行时**不装第三方依赖**（`runtime_backend_python.go` 只校验
`requirements.lock` 的格式，然后 `python3.12 -u worker.py` 起进程，全程没有
pip install）。所以插件里不能依赖 pip 装的 wheel。

而这台机器本来就部署着 sherpa-onnx 的官方 .so（`deployments/voice-runtime/`：
`libsherpa-onnx-c-api.so` + `libonnxruntime.so` + `libsherpa-onnx-cxx-api.so`），
`homex-server` 自己就链接着它们。于是本模块用 ctypes 调那套 c-api：
**零新增运行时依赖、零 pip、零 27 MB 的 onnxruntime 拷贝**。

具体做法是 `runtime/vits/libsntv.so`（本插件自带的 C 薄封装，见 sntv.c），
它 dlopen c-api 并暴露 8 个稳定符号。结构体布局由
`runtime/vits/sherpa_capi.h` vendored，构建期用 `probe_layout.c` 与上游真实
头文件**逐字段对拍**（offsetof + sizeof 全等）—— 手写的布局不靠"我数对了"，
靠编译器算。

# 降机械感：PCM 层后处理

VITS 的输出本身比 Piper 干净，但仍有"两端一小截死寂"和"整体偏轻"的听感。
本模块在 **PCM 层**做两件事（都不碰基频/共振峰，避免把音色改得面目全非）：

  ① **首尾静音裁剪**：按 RMS 窗口找有声段，裁掉前后静音。省掉的是"播报
     之前那半秒的咔哒声"和"说完之后的尾巴"，听感立刻干净。
  ② **响度归一**：把峰值或 RMS 对齐到目标 dBFS（默认峰值 -3 dBFS）。
     这一步让不同说话人之间的响度一致 —— 否则用户换个音色就觉得"变轻了"。

语速仍然由 `length_scale`/`speed` 控制（VITS 的 duration predictor），
后处理**不改语速**：裁剪只去静音，归一只改增益。

# 为什么后处理写成纯 Python（不 import numpy）

插件的运行环境只保证有 python3.12 标准库 —— 不保证有 numpy（1.0.x 的
requirements.lock 是空的，理由见该文件）。所以这里只用 `array` + `math`
做统计量，用 `struct` 做打包。代价是纯 Python 的逐样本循环慢，
但裁剪与归一都是 **O(n) 一趟扫描**，对 8 kHz × 几秒的音频（几万采样点）
完全够用（实测 < 30 ms）。
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
VITS_DIR = HERE / "vits"
LIBSNTV = VITS_DIR / "libsntv.so"

# 模型目录的候选位置。
#
# 约定的落地路径是 `<db 同级>/voice-models/<asset_key>/`（见
# internal/app/voicesvc/model_install.go 的 ModelRoot），资产键
# tts.vits-zh-aishell3 已登记在 voice_model_assets 表里。
#
# 但插件**不应该假设自己跑在 homex-server 旁边**：插件进程被起在插件物化目录
# 里，cwd 与 homex-server 的 cwd 不同。所以这里按"从近到远"找：
#   1. 环境变量 HX_VOICE_MODEL_DIR（部署时可显式指定）
#   2. 插件自带目录（runtime/vits/model/，便于离线打包）
#   3. 平台部署目录：<homex>/data/voice-models/<asset_key>（按 homex 根目录往上找）
#   4. 同级 data/voice-models/<asset_key>
MODEL_ASSET_KEY = "tts.vits-zh-aishell3"

# 平台部署目录的候选（相对插件位置的常见布局 + 绝对路径兜底）。
_MODEL_DIR_CANDIDATES = (
    "/home/deepseek-work/homex/data/voice-models/" + MODEL_ASSET_KEY,
    "/var/lib/homex/data/voice-models/" + MODEL_ASSET_KEY,
    "/opt/homex/data/voice-models/" + MODEL_ASSET_KEY,
)

# 共享库搜索目录：插件自带目录优先（里面有 libonnxruntime.so），
# 再是平台部署目录（里面有 libsherpa-onnx-c-api.so）。
_LIB_DIR_CANDIDATES = (
    str(VITS_DIR),
    "/home/deepseek-work/homex",
    "/var/lib/homex",
    "/opt/homex",
)


def _log(msg: str) -> None:
    """日志走 stderr：stdout 是 JSON-lines 协议通道。"""
    print(f"[sanotts.vits] {msg}", file=__import__("sys").stderr, flush=True)


def _sha256_file(path: Path) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return ""


# ----------------------------------------------------------------------
# 后处理（纯 Python，无 numpy）
# ----------------------------------------------------------------------

# 首尾静音裁剪的默认参数。
#
# 阈值怎么定：0.02（-34 dBFS）是"几乎听不见但确实有波形"的水位 ——
# 比它更低的段落是人耳与麦克风都察觉不到的底噪，留在音频里只会让
# 播报听起来"前面有东西"。窗口 20 ms 是够短又不抖的折中（比它长会把
# 音节之间的换气也裁掉）。
DEFAULT_TRIM_THRESHOLD = 0.02
DEFAULT_TRIM_WINDOW_MS = 20
# 裁剪后至少保留的时长（防手滑把整句裁没了）。
DEFAULT_TRIM_MIN_MS = 120

# 响度归一的默认目标：峰值 -3 dBFS。
#
# 为什么用峰值而不是 RMS：峰值是**硬上限**（削波前能放到多响），
# 而 RMS 归一在不同说话人之间会有"听着一样响但波形差很多"的副作用
# （因为 RMS 受停顿影响）。峰值对齐 + 3 dB 余量，既不削波又让各音色一致。
DEFAULT_PEAK_DBFS = -3.0
# RMS 归一的可选目标（dBFS）。设成 None 就不做 RMS 归一。
DEFAULT_RMS_DBFS = None


def _rms(samples, start: int, end: int) -> float:
    """一段采样的 RMS（不做平方和溢出保护：样本已在 [-1,1]）。"""
    if end <= start:
        return 0.0
    total = 0.0
    for i in range(start, end):
        v = samples[i]
        total += v * v
    return math.sqrt(total / (end - start))


def trim_silence(samples, sample_rate: int, threshold: float = DEFAULT_TRIM_THRESHOLD,
                 window_ms: int = DEFAULT_TRIM_WINDOW_MS,
                 min_ms: int = DEFAULT_TRIM_MIN_MS):
    """裁掉首尾静音，返回 (裁剪后的采样, 裁掉的头采样数, 裁掉的尾采样数)。

    做法：按 window_ms 滑窗算 RMS，找到第一个/最后一个"高于阈值"的窗口，
    再把窗口边界向内收到真正的有声起点/终点。

    为什么用"窗口"而不是逐样本比较阈值：逐样本会被单个尖峰（爆破音、
    齿音）骗过去，把一整段静音判成有声 —— 结果是**没裁掉**，用户看不到
    任何改善。窗口 RMS 是"这一段有没有声音"的正确判据。
    """
    n = len(samples)
    if n == 0:
        return samples, 0, 0
    win = max(1, int(sample_rate * window_ms / 1000))
    min_keep = int(sample_rate * min_ms / 1000)

    head = 0
    tail = n
    # 头部：找到第一个有声窗口。
    pos = 0
    found_head = False
    while pos < n:
        end = min(pos + win, n)
        if _rms(samples, pos, end) > threshold:
            found_head = True
            head = pos
            break
        pos = end
    if not found_head:
        # 整段都是静音：原样返回（调用方会看到几乎空的音频）。
        return samples, 0, 0

    # 尾部：找到最后一个有声窗口的结束。
    pos = n
    while pos > head:
        start = max(pos - win, head)
        if _rms(samples, start, pos) > threshold:
            tail = pos
            break
        pos = start
    if tail <= head:
        tail = n

    # 至少保留 min_ms，否则"几乎全是静音"的一句话会被裁到只剩几毫秒。
    if tail - head < min_keep:
        head = max(0, min(head, n - min_keep))
        tail = min(n, head + min_keep)

    return samples[head:tail], head, n - tail


def normalize_loudness(samples, sample_rate: int, peak_dbfs: float = DEFAULT_PEAK_DBFS,
                       rms_dbfs=None):
    """响度归一，返回 (归一后的采样, 实际施加的增益线性系数)。

    先按**峰值**对齐到 peak_dbfs（保证不削波）；若给了 rms_dbfs，再额外
    按 RMS 对齐一次 —— 此时峰值会被限制在 1.0 以内（宁可略低也不削波）。

    增益是**同一个系数**乘全部采样（不做压缩、不改频谱形状），
    所以音色不受影响 —— 这正是"只做 ①②，不动基频/共振峰"的含义。
    """
    n = len(samples)
    if n == 0:
        return samples, 1.0
    peak = 0.0
    for v in samples:
        av = -v if v < 0 else v
        if av > peak:
            peak = av
    if peak <= 0.0:
        return samples, 1.0

    target_peak = 10.0 ** (peak_dbfs / 20.0)
    gain = target_peak / peak
    if rms_dbfs is not None:
        cur_rms = _rms(samples, 0, n)
        if cur_rms > 1e-9:
            target_rms = 10.0 ** (rms_dbfs / 20.0)
            gain = target_rms / cur_rms
            # 归一后峰值不能超过 1.0：削波会引入可听的方波失真。
            new_peak = peak * gain
            if new_peak > 1.0:
                gain = 1.0 / peak

    if abs(gain - 1.0) < 1e-6:
        return samples, 1.0

    out = []
    for v in samples:
        x = v * gain
        if x > 1.0:
            x = 1.0
        elif x < -1.0:
            x = -1.0
        out.append(x)
    return out, gain


def floats_to_pcm16(samples) -> bytes:
    """float [-1,1] → little-endian int16 PCM。"""
    return struct.pack(f"<{len(samples)}h", *(int(round(v * 32767.0)) for v in samples))


def pcm16_stats(pcm16: bytes):
    """一段 int16 PCM 的统计量（RMS dBFS / 峰值 dBFS / 均值）。"""
    n = len(pcm16) // 2
    if n == 0:
        return {"samples": 0, "rms_dbfs": -120.0, "peak_dbfs": -120.0, "mean": 0.0}
    vals = struct.unpack(f"<{n}h", pcm16)
    total = 0.0
    peak = 0
    acc = 0
    for v in vals:
        total += float(v) * float(v)
        av = -v if v < 0 else v
        if av > peak:
            peak = av
        acc += v
    rms = math.sqrt(total / n)
    rms_dbfs = 20.0 * math.log10(rms / 32767.0) if rms > 0 else -120.0
    peak_dbfs = 20.0 * math.log10(peak / 32767.0) if peak > 0 else -120.0
    return {"samples": n, "rms_dbfs": round(rms_dbfs, 2),
            "peak_dbfs": round(peak_dbfs, 2), "mean": round(acc / n, 2)}


# ----------------------------------------------------------------------
# 引擎
# ----------------------------------------------------------------------

class VitsEngine:
    """一份加载好的 VITS 多说话人模型。

    线程安全由 C 侧的一把互斥锁保证（sntv.c 里覆盖 Generate 全程），
    与平台侧 voicesvc/synthesizer.go 的做法一致（那里实测并发同 sid
    会让音频截断）。
    """

    def __init__(self, model_dir=None, num_threads: int = 2) -> None:
        self.model_dir = model_dir
        self.num_threads = num_threads
        self.lib = None
        self.sample_rate = 0
        self.num_speakers = 0
        self.loaded_at = 0.0
        self.load_error = ""
        self.stats = {"synth_calls": 0, "last_ms": 0.0, "last_samples": 0}
        self._resolved_dir = None

    # ---- 装载 ----

    def resolve_model_dir(self) -> str:
        """找出模型目录（按约定的 <db同级>/voice-models/<asset_key>/）。"""
        if self._resolved_dir:
            return self._resolved_dir
        candidates = []
        env = os.environ.get("HX_VOICE_MODEL_DIR", "").strip()
        if env:
            candidates.append(env)
        # 插件自带（离线打包时用）
        candidates.append(str(VITS_DIR / "model"))
        # 平台部署目录：先按 homex 根目录相对定位，再退到绝对路径候选。
        for base in _homex_roots():
            candidates.append(str(Path(base) / "data" / "voice-models" / MODEL_ASSET_KEY))
        candidates.extend(_MODEL_DIR_CANDIDATES)
        for c in candidates:
            if not c:
                continue
            d = Path(c)
            if (d / "tokens.txt").is_file() and (
                    (d / "vits-aishell3.onnx").is_file() or (d / "model.onnx").is_file()):
                self._resolved_dir = str(d)
                return self._resolved_dir
        raise RuntimeError(
            f"找不到 VITS 模型目录（{MODEL_ASSET_KEY}）：试过 " +
            "、".join(candidates[:8]) + "。请先在「语音模型」里安装该模型"
        )

    def load(self) -> None:
        if self.lib is not None:
            return
        import time
        started = time.time()
        if not LIBSNTV.is_file():
            raise RuntimeError(
                f"缺少推理库 {LIBSNTV.name}：本插件是源码 + 预编译库的包，"
                "若平台架构不是 linux/amd64，请按 BUILD.md 重编"
            )
        model_dir = self.model_dir or self.resolve_model_dir()
        lib = ctypes.CDLL(str(LIBSNTV))
        lib.sntv_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.sntv_open.restype = ctypes.c_int
        lib.sntv_synth.argtypes = [
            ctypes.c_char_p, ctypes.c_int32, ctypes.c_float,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.sntv_synth.restype = ctypes.c_int
        lib.sntv_free.argtypes = [ctypes.POINTER(ctypes.c_float)]
        lib.sntv_free.restype = None
        lib.sntv_sample_rate.restype = ctypes.c_int
        lib.sntv_num_speakers.restype = ctypes.c_int
        lib.sntv_error.restype = ctypes.c_char_p
        lib.sntv_set_lib_dirs.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int]
        lib.sntv_set_lib_dirs.restype = ctypes.c_int

        # 共享库搜索目录：插件自带目录（带 libonnxruntime.so）优先。
        dirs = []
        for d in _LIB_DIR_CANDIDATES:
            if d and d not in dirs:
                dirs.append(d)
        # 插件所在树里的其它可能位置（例如 runtime/vits/sherpa/）。
        for extra in (VITS_DIR / "sherpa", HERE.parent.parent):
            s = str(extra)
            if s not in dirs:
                dirs.append(s)
        arr = (ctypes.c_char_p * len(dirs))(*[d.encode("utf-8") for d in dirs])
        lib.sntv_set_lib_dirs(arr, len(dirs))

        if lib.sntv_open(model_dir.encode("utf-8"), int(self.num_threads)) != 0:
            raise RuntimeError(
                "VITS 模型装载失败：" + lib.sntv_error().decode("utf-8", "replace")
            )
        self.lib = lib
        self._resolved_dir = model_dir
        self.sample_rate = int(lib.sntv_sample_rate())
        self.num_speakers = int(lib.sntv_num_speakers())
        self.loaded_at = time.time()
        _log(f"engine ready in {self.loaded_at - started:.2f}s "
             f"sr={self.sample_rate} speakers={self.num_speakers} dir={model_dir}")

    # ---- 合成 ----

    def synthesize(self, text: str, sid: int, speed: float = 1.0,
                   trim: bool = True, normalize: bool = True,
                   peak_dbfs: float = DEFAULT_PEAK_DBFS,
                   rms_dbfs=None):
        """合成一句文本。

        返回 (float 采样列表, meta dict)。meta 里带后处理的实测数据
        （裁掉了多少头尾、施加了多少增益），便于验收与排障。
        """
        import time
        if self.lib is None:
            self.load()
        assert self.lib is not None
        if not text.strip():
            raise RuntimeError("文本为空")
        pcm = ctypes.POINTER(ctypes.c_float)()
        n = ctypes.c_int32()
        started = time.time()
        rc = self.lib.sntv_synth(text.encode("utf-8"), int(sid), float(speed),
                                  ctypes.byref(pcm), ctypes.byref(n))
        elapsed = time.time() - started
        if rc != 0:
            raise RuntimeError(
                "VITS 合成失败：" + self.lib.sntv_error().decode("utf-8", "replace")
            )
        try:
            raw = bytes(bytearray(n.value * 4))
            ctypes.memmove(raw, pcm, n.value * 4)
        finally:
            self.lib.sntv_free(pcm)
        samples = list(struct.unpack(f"<{n.value}f", raw))

        meta = {
            "sample_rate": self.sample_rate,
            "raw_samples": n.value,
            "raw_duration_ms": int(round(n.value * 1000.0 / self.sample_rate)),
            "synth_ms": round(elapsed * 1000.0, 1),
            "sid": int(sid),
            "speed": float(speed),
        }
        meta["rtf"] = round(elapsed / max(meta["raw_duration_ms"] / 1000.0, 1e-6), 3)

        head_trim = 0
        tail_trim = 0
        gain = 1.0
        if trim:
            samples, head_trim, tail_trim = trim_silence(samples, self.sample_rate)
        if normalize:
            samples, gain = normalize_loudness(samples, self.sample_rate,
                                               peak_dbfs=peak_dbfs, rms_dbfs=rms_dbfs)
        meta["trimmed_head_ms"] = int(round(head_trim * 1000.0 / self.sample_rate))
        meta["trimmed_tail_ms"] = int(round(tail_trim * 1000.0 / self.sample_rate))
        meta["normalize_gain_db"] = round(20.0 * math.log10(gain), 2) if gain > 0 else 0.0
        meta["samples"] = len(samples)
        meta["duration_ms"] = int(round(len(samples) * 1000.0 / self.sample_rate))
        meta["format"] = "wav/pcm_s16le/mono"

        self.stats["synth_calls"] += 1
        self.stats["last_ms"] = round(elapsed * 1000.0, 1)
        self.stats["last_samples"] = len(samples)
        return samples, meta

    def pcm16(self, samples) -> bytes:
        return floats_to_pcm16(samples)

    def close(self) -> None:
        if self.lib is not None:
            try:
                self.lib.sntv_close()
            except Exception:
                pass
            self.lib = None


def _homex_roots() -> list:
    """猜 homex 部署根目录（从插件位置往上找 data/voice-models）。

    插件物化目录是 <homex>/data/plugins/versions/<id>/<ver>/，
    所以往上 4 层就是 <homex>。但插件也可能被装到别处，所以同时试几个深度。
    """
    out = []
    here = HERE.resolve()
    for depth in range(1, 7):
        p = here
        for _ in range(depth):
            p = p.parent
        if p and str(p) not in out:
            out.append(str(p))
    # worker.py 的 cwd 是插件物化目录，也作为一路候选。
    try:
        cwd = os.getcwd()
        if cwd and cwd not in out:
            out.append(cwd)
    except OSError:
        pass
    return out


# ----------------------------------------------------------------------
# 音色清单
# ----------------------------------------------------------------------

def load_speaker_table(path: Path | None = None):
    """载入 174 个 speaker 的元数据。

    数据来源：AISHELL-3 官方数据集的 `train/content.txt`（**按行首次出现顺序**
    就是模型 sid 的顺序 —— 模型就是按这个顺序训练/切分的，174 个说话人
    与模型 `num_speakers=174` 完全一致）与 `spk-info.txt`（性别/年龄/口音）。

    为什么要外部文件而不是在代码里写死 174 行：这份元数据是**上游数据集的
    属性**，写死就等于把上游的排版方式固化成事实；放成数据文件，既能核对
    （sha256 在 manifest 里），上游改了也能单独更新。

    返回 (order, meta)：order 是按 sid 排列的说话人 id 列表，
    meta 是 {说话人 id: {"gender":…, "age":…, "accent":…}}。
    """
    p = path or (VITS_DIR / "speakers.json")
    if not p.is_file():
        return [], {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], {}
    order = list(data.get("order") or [])
    meta = dict(data.get("meta") or {})
    return order, meta


# 性别/年龄/口音 → 中文标签。
_GENDER_LABEL = {"female": "女声", "male": "男声"}
_AGE_LABEL = {
    "A": "儿童（<14 岁）",
    "B": "青年（14-25 岁）",
    "C": "青壮年（26-40 岁）",
    "D": "中年（>41 岁）",
}
_ACCENT_LABEL = {"north": "北方口音", "south": "南方口音", "others": "其他口音"}


def voice_label(sid: int, speaker_id: str, info: dict | None) -> str:
    """一个人类可读的音色名。

    格式：「女声 · 青年（14-25 岁） · 北方口音 · #12（SSB0057）」
    —— 性别与年龄/口音来自数据集元数据，sid 与说话人 id 用来精确指认。
    """
    info = info or {}
    parts = []
    g = _GENDER_LABEL.get(info.get("gender", ""), "")
    a = _AGE_LABEL.get(info.get("age", ""), "")
    ac = _ACCENT_LABEL.get(info.get("accent", ""), "")
    if g:
        parts.append(g)
    if a:
        parts.append(a)
    if ac:
        parts.append(ac)
    head = " · ".join(parts) if parts else "中文说话人"
    return f"{head} · #{sid}（{speaker_id}）"


def build_voice_list(engine: VitsEngine):
    """构造音色清单（供 voices 工具与配置页下拉使用）。

    形状与 1.0.x 的 voices 工具保持一致（多一个 "voices" 数组 + "bundled"），
    并额外给出可枚举的分组元数据。
    """
    order, meta = load_speaker_table()
    n = engine.num_speakers or len(order)
    voices = []
    for sid in range(n):
        speaker_id = order[sid] if sid < len(order) else f"S{sid:03d}"
        info = meta.get(speaker_id)
        voices.append({
            "id": str(sid),
            "value": str(sid),
            "name": voice_label(sid, speaker_id, info),
            "label": voice_label(sid, speaker_id, info),
            "speaker_id": speaker_id,
            "sid": sid,
            "language": "zh_CN",
            "gender": (info or {}).get("gender", ""),
            "age_group": (info or {}).get("age_group", (info or {}).get("age", "")),
            "accent": (info or {}).get("accent", ""),
            "enabled": True,
        })
    return voices
