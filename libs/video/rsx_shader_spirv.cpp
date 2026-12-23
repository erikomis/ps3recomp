/*
 * ps3recomp - HLSL -> SPIR-V through glslang, for the Vulkan backend
 *
 * See rsx_shader_spirv.h for the binding contract. The front end is driven
 * exactly as rsx_shader_msl.cpp drives it (C++ API for setEntryPoint, Vulkan
 * rules, auto-mapped bindings and locations, then mapIO, legalized SPIR-V),
 * with three differences, all because the output goes to a Vulkan driver
 * rather than to spirv-cross:
 *
 *   - Vulkan 1.0 client, SPIR-V 1.0: the backend creates a 1.0 instance and
 *     promises to run on 1.0-level drivers. (The MSL path targets 1.3 because
 *     that is spirv-cross's floor, not a driver's.)
 *   - Texture and sampler registers are shifted apart (setShiftBinding),
 *     because Vulkan has one binding namespace per set.
 *   - The vertex stage flips Y (setInvertY): D3D clip space is +y up.
 *
 * Translations are cached. glslang takes 20-150 ms per shader, on the thread
 * that walks the FIFO, and the engine asks for the same HLSL again for every
 * pipeline that shares a program (Twisted Metal: 236 translations in its
 * first minute, 74 distinct). The cache key is the stage plus the whole HLSL
 * text, so a hit returns exactly the words that text translated to. With
 * PS3RECOMP_SPIRV_CACHE=<existing directory> the cache is also kept on disk,
 * one file per shader, and the next run starts warm. A file whose key,
 * glslang version or translator build differs from the request is a miss,
 * and is rewritten.
 */

#include <cstdlib>
#include "rsx_shader_spirv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(PS3RECOMP_HAVE_SPIRV_TRANSLATION)

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/SPIRV/GlslangToSpv.h>

#include <mutex>
#if defined(PS3RECOMP_HAVE_SPIRV_OPT)
#include <spirv-tools/optimizer.hpp>
#endif
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

void put_log(char* log, u32 log_size, const char* what, const char* detail)
{
    if (!log || log_size == 0) return;
    snprintf(log, log_size, "%s%s%s", what ? what : "",
             (what && detail && *detail) ? ": " : "", detail ? detail : "");
}

bool glslang_ready()
{
    static bool inited = false;
    if (!inited) {
        if (!glslang::InitializeProcess()) return false;
        inited = true;
    }
    return true;
}

#if defined(PS3RECOMP_HAVE_SPIRV_OPT)
/* Function-storage arrays left in a module: the decompiler's r[]/h[]/v[]
 * that the passes could not split. */
int function_arrays(const std::vector<unsigned int>& w)
{
    std::unordered_map<unsigned, bool> is_array;
    int n = 0;
    for (size_t i = 5; i < w.size();) {
        const unsigned op = w[i] & 0xFFFFu, len = w[i] >> 16;
        if (!len || i + len > w.size()) break;
        if (op == 28 /* OpTypeArray */ && len >= 2) is_array[w[i + 1]] = true;
        if (op == 32 /* OpTypePointer */ && len >= 4 && w[i + 2] == 7 /* Function */ &&
            is_array.count(w[i + 3]))
            n++;
        i += len;
    }
    return n;
}

/* glslang's own pass list (SpvTools.cpp) has no loop unrolling, so the
 * decompiler's [unroll] init loops index r[64]/h[64] dynamically and the
 * arrays stay. Adreno's compiler (libllvm-qgl) crashes on such programs in
 * vkCreateGraphicsPipelines (Vita3K PR 4141 reduced it to a masked write into
 * an indexed vec4 array of 19+ elements). The legalization passes unroll the
 * loops and the performance passes then split the arrays into values.
 * PS3RECOMP_SPIRV_OPT: 2 (default) legalization + performance, 1
 * legalization only, 0 glslang's list alone. On failure the module is kept
 * as glslang made it. */
void optimize(std::vector<unsigned int>& spirv)
{
    static int level = -1;
    if (level < 0) { const char* e = getenv("PS3RECOMP_SPIRV_OPT"); level = e ? atoi(e) : 2; }
    if (level <= 0) return;
    spvtools::Optimizer o(SPV_ENV_VULKAN_1_0);
    o.RegisterLegalizationPasses();
    if (level >= 2) o.RegisterPerformancePasses();
    std::vector<unsigned int> out;
    spvtools::OptimizerOptions oo;
    oo.set_run_validator(false);
    if (o.Run(spirv.data(), spirv.size(), &out, oo) && !out.empty()) {
        spirv.swap(out);
    } else {
        static int failed;
        if (failed++ < 8) fprintf(stderr, "[spirv] optimizer failed; keeping glslang's output\n");
    }
    const int left = function_arrays(spirv);
    static int reported;
    if (left && reported++ < 16)
        fprintf(stderr, "[spirv] %d function array(s) left after optimization\n", left);
}
#endif

/* An invariant position, as the MSL path marks [[position, invariant]]:
 * Resistance's foliage writes depth through one vertex program and colour
 * through another with SET_DEPTH_FUNC EQUAL. Each program is compiled on its
 * own, the two depths can differ in the last bit (an FMA fused in one and not
 * the other), and the EQUAL pass leaves holes and flicker. Decorating the
 * Position built-in Invariant makes the driver compute it the same way in
 * every program that computes it the same way. PS3RECOMP_SPIRV_INVARIANT=0
 * turns it off. */
void make_position_invariant(std::vector<unsigned int>& w)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_SPIRV_INVARIANT"); on = !(e && *e == '0'); }
    if (!on || w.size() < 5) return;
    for (size_t i = 5; i < w.size();) {                                           /* already invariant: leave it */
        const unsigned op = w[i] & 0xFFFFu, wc = w[i] >> 16;
        if (!wc || i + wc > w.size()) return;
        if ((op == 71u && wc == 3 && w[i + 2] == 18u) || (op == 72u && wc == 4 && w[i + 3] == 18u)) return;
        if (op == 54u) break;
        i += wc;
    }
    for (size_t i = 5; i < w.size();) {
        const unsigned op = w[i] & 0xFFFFu, wc = w[i] >> 16;
        if (!wc || i + wc > w.size()) return;
        if (op == 71u && wc == 4 && w[i + 2] == 11u && w[i + 3] == 0u) {          /* OpDecorate x BuiltIn Position */
            const unsigned ins[3] = { (3u << 16) | 71u, w[i + 1], 18u };          /* OpDecorate x Invariant */
            w.insert(w.begin() + (long)(i + wc), ins, ins + 3);
            return;
        }
        if (op == 72u && wc == 5 && w[i + 3] == 11u && w[i + 4] == 0u) {          /* OpMemberDecorate s m BuiltIn Position */
            const unsigned ins[4] = { (4u << 16) | 72u, w[i + 1], w[i + 2], 18u };
            w.insert(w.begin() + (long)(i + wc), ins, ins + 4);
            return;
        }
        if (op == 54u) return;                                                    /* OpFunction: past the annotations */
        i += wc;
    }
}

/* D3D's max/min return the number when one operand is NaN and saturate(NaN)
 * is 0; the guest programs were written against hardware that never produced
 * NaN from them. glslang spells them GLSL.std.450 FMax/FMin/FClamp, whose
 * result is undefined for a NaN operand, and Adreno passes the NaN on: an HDR
 * target then tone-maps it to white. The MSL path swaps fast:: for precise::
 * for the same reason (inFAMOUS 2's sky/bloom). NMax/NMin/NClamp are the
 * IEEE forms. PS3RECOMP_SPIRV_NMINMAX=0 keeps the F forms. */
void make_minmax_nan_safe(std::vector<unsigned int>& w)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_SPIRV_NMINMAX"); on = !(e && *e == '0'); }
    if (!on || w.size() < 5) return;
    unsigned glsl = 0;
    for (size_t i = 5; i < w.size();) {
        const unsigned op = w[i] & 0xFFFFu, wc = w[i] >> 16;
        if (!wc || i + wc > w.size()) return;
        if (op == 11u && wc >= 3 &&                                   /* OpExtInstImport */
            !memcmp(&w[i + 2], "GLSL.std.450", 12)) glsl = w[i + 1];
        if (op == 12u && wc >= 5 && glsl && w[i + 3] == glsl) {      /* OpExtInst */
            unsigned& inst = w[i + 4];
            if (inst == 37u) inst = 79u;          /* FMin   -> NMin   */
            else if (inst == 40u) inst = 80u;     /* FMax   -> NMax   */
            else if (inst == 43u) inst = 81u;     /* FClamp -> NClamp */
        }
        i += wc;
    }
}

int translate(const char* hlsl, int stage, std::vector<unsigned int>& spirv,
              char* log, u32 log_size)
{
    if (!glslang_ready()) {
        put_log(log, log_size, "glslang::InitializeProcess failed", nullptr);
        return -1;
    }

    const EShLanguage lang = (stage == RSX_SHADER_STAGE_VERTEX) ? EShLangVertex
                                                                : EShLangFragment;
    const EShMessages msgs =
        (EShMessages)(EShMsgSpvRules | EShMsgVulkanRules | EShMsgReadHlsl);

    glslang::TShader shader(lang);
    const char* strings[1] = { hlsl };
    shader.setStrings(strings, 1);
    shader.setEnvInput(glslang::EShSourceHlsl, lang, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);
    /* SPIR-V FragCoord.w is 1/w (FXC's SV_POSITION.w is w): tells the FP
     * decompiler's _rsx_inv_w helper which one it gets. */
    /* PS3RECOMP_FRAGCOORD_W=w: treat the fragment position's w as the clip w
     * (the decompiler then emits 1/w) instead of its reciprocal -- a switch
     * to settle which one this stage's position carries, by looking. */
    { static int rcp = -1; if (rcp < 0) { const char* e = getenv("PS3RECOMP_FRAGCOORD_W"); rcp = (e && *e == 'w') ? 0 : 1; }
      if (rcp) shader.setPreamble("#define RSX_FRAGCOORD_W_IS_RCP 1\n"); }
    shader.setEntryPoint("main");
    shader.setAutoMapBindings(true);
    shader.setAutoMapLocations(true);
    shader.setShiftBinding(glslang::EResTexture, RSX_SPIRV_TEXTURE_BINDING);
    shader.setShiftBinding(glslang::EResSampler, RSX_SPIRV_SAMPLER_BINDING);
    if (lang == EShLangVertex) shader.setInvertY(true);

    if (!shader.parse(GetDefaultResources(), 100, false, msgs)) {
        put_log(log, log_size, "HLSL parse", shader.getInfoLog());
        return -1;
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(msgs)) {
        put_log(log, log_size, "HLSL link", program.getInfoLog());
        return -1;
    }
    if (!program.mapIO()) {
        put_log(log, log_size, "HLSL io map", program.getInfoLog());
        return -1;
    }

    spv::SpvBuildLogger logger;
    glslang::SpvOptions opts;
    opts.disableOptimizer = false;     /* run the HLSL legalization passes */
    glslang::GlslangToSpv(*program.getIntermediate(lang), spirv, &logger, &opts);
    if (spirv.empty()) {
        put_log(log, log_size, "SPIR-V generation", logger.getAllMessages().c_str());
        return -1;
    }
#if defined(PS3RECOMP_HAVE_SPIRV_OPT)
    optimize(spirv);
#endif
    if (lang == EShLangVertex) make_position_invariant(spirv);
    make_minmax_nan_safe(spirv);
    return 0;
}

/* ---- translation cache ------------------------------------------------- */

const u32 kCacheFormat = 1;
const u32 kCacheMagic = 0x56505352u;   /* "RSPV" */
/* This file's compile time stands for translate()'s options and the binding
 * contract in rsx_shader_spirv.h: when either changes, this file is rebuilt,
 * and the files an older build wrote become misses. */
const char kTranslatorBuild[24] = __DATE__ " " __TIME__;

struct Cache {
    std::mutex lock;
    std::unordered_map<std::string, std::vector<unsigned int>> map;
    std::string dir;
    bool dir_read = false;
    RsxSpirvCacheStats stats = {};
};

Cache& cache()
{
    static Cache c;
    return c;
}

const std::string& cache_dir(Cache& c)
{
    if (!c.dir_read) {
        const char* e = getenv("PS3RECOMP_SPIRV_CACHE");
        c.dir = (e && *e) ? e : "";
        c.dir_read = true;
    }
    return c.dir;
}

/* The key is the stage, then the HLSL text. */
std::string cache_key(const char* hlsl, int stage)
{
    std::string key(1, (char)('0' + stage));
    key += hlsl;
    return key;
}

std::string cache_path(const std::string& dir, const std::string& key)
{
    unsigned long long h = 0xcbf29ce484222325ull;       /* FNV-1a 64 */
    for (unsigned char ch : key) { h ^= ch; h *= 0x100000001b3ull; }
    char name[40];
    snprintf(name, sizeof name, "/%016llx.spv", h);
    return dir + name;
}

/* Header: magic, format, glslang major/minor/patch, translator build (six
 * words), key bytes, word count; then the key and the words. */
const int kHeaderWords = 13;

void cache_header(u32 hdr[kHeaderWords], const std::string& key, size_t nwords)
{
    const glslang::Version v = glslang::GetVersion();
    hdr[0] = kCacheMagic; hdr[1] = kCacheFormat;
    hdr[2] = (u32)v.major; hdr[3] = (u32)v.minor; hdr[4] = (u32)v.patch;
    memcpy(&hdr[5], kTranslatorBuild, sizeof kTranslatorBuild);
    hdr[11] = (u32)key.size(); hdr[12] = (u32)nwords;
}

bool cache_load(const std::string& path, const std::string& key,
                std::vector<unsigned int>& spirv)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    u32 want[kHeaderWords], hdr[kHeaderWords];
    cache_header(want, key, 0);
    bool ok = fread(hdr, sizeof hdr, 1, f) == 1 &&
              memcmp(hdr, want, (kHeaderWords - 1) * sizeof(u32)) == 0 &&
              hdr[kHeaderWords - 1] != 0 && hdr[kHeaderWords - 1] <= (1u << 24);
    if (ok) {
        std::string stored(key.size(), '\0');
        ok = fread(&stored[0], 1, stored.size(), f) == stored.size() && stored == key;
    }
    if (ok) {
        spirv.resize(hdr[kHeaderWords - 1]);
        ok = fread(spirv.data(), sizeof(u32), spirv.size(), f) == spirv.size();
    }
    fclose(f);
    if (!ok) spirv.clear();
    return ok;
}

/* Written under a temporary name and renamed, so a reader never sees half a file. */
void cache_store(const std::string& path, const std::string& key,
                 const std::vector<unsigned int>& spirv)
{
    char suffix[48];
    snprintf(suffix, sizeof suffix, ".%zx.tmp", std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const std::string tmp = path + suffix;
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    u32 hdr[kHeaderWords];
    cache_header(hdr, key, spirv.size());
    bool ok = fwrite(hdr, sizeof hdr, 1, f) == 1 &&
              fwrite(key.data(), 1, key.size(), f) == key.size() &&
              fwrite(spirv.data(), sizeof(u32), spirv.size(), f) == spirv.size();
    ok = (fclose(f) == 0) && ok;
#ifdef _WIN32
    if (ok) remove(path.c_str());      /* rename does not replace on Windows */
#endif
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) remove(tmp.c_str());
}

} // namespace

extern "C" int rsx_hlsl_to_spirv_available(void) { return 1; }

extern "C" int rsx_hlsl_to_spirv(const char* hlsl, int stage,
                                 u32* words, u32 max_words, u32* out_words,
                                 char* log, u32 log_size)
{
    if (out_words) *out_words = 0;
    if (!hlsl || !words || !out_words || max_words == 0) {
        put_log(log, log_size, "bad arguments", nullptr);
        return -1;
    }
    if (stage != RSX_SHADER_STAGE_VERTEX && stage != RSX_SHADER_STAGE_FRAGMENT) {
        put_log(log, log_size, "unknown shader stage", nullptr);
        return -1;
    }

    /* One lock around the whole lookup and translation: glslang's process
     * state is not documented as thread-safe either. */
    Cache& c = cache();
    std::lock_guard<std::mutex> guard(c.lock);
    const std::string key = cache_key(hlsl, stage);
    auto it = c.map.find(key);
    if (it != c.map.end()) {
        c.stats.memory_hits++;
    } else {
        std::vector<unsigned int> spirv;
        const std::string& dir = cache_dir(c);
        const std::string path = dir.empty() ? std::string() : cache_path(dir, key);
        if (!dir.empty() && cache_load(path, key, spirv)) {
            c.stats.disk_hits++;
        } else {
            if (translate(hlsl, stage, spirv, log, log_size)) return -1;
            c.stats.translations++;
            if (!dir.empty()) cache_store(path, key, spirv);
        }
        it = c.map.emplace(key, std::move(spirv)).first;
    }
    const std::vector<unsigned int>& spirv = it->second;
    if (spirv.size() > max_words) {
        char n[64];
        snprintf(n, sizeof n, "%zu words, room for %u", spirv.size(), max_words);
        put_log(log, log_size, "SPIR-V output too large", n);
        return -1;
    }
    memcpy(words, spirv.data(), spirv.size() * sizeof(u32));
    *out_words = (u32)spirv.size();
    return 0;
}

extern "C" void rsx_hlsl_to_spirv_cache_stats(RsxSpirvCacheStats* out)
{
    Cache& c = cache();
    std::lock_guard<std::mutex> guard(c.lock);
    if (out) *out = c.stats;
}

extern "C" void rsx_hlsl_to_spirv_cache_reset(void)
{
    Cache& c = cache();
    std::lock_guard<std::mutex> guard(c.lock);
    c.map.clear();
    c.dir_read = false;
    c.stats = {};
}

#else /* !PS3RECOMP_HAVE_SPIRV_TRANSLATION */

extern "C" int rsx_hlsl_to_spirv_available(void) { return 0; }

extern "C" int rsx_hlsl_to_spirv(const char* hlsl, int stage,
                                 u32* words, u32 max_words, u32* out_words,
                                 char* log, u32 log_size)
{
    (void)hlsl; (void)stage; (void)words; (void)max_words;
    if (out_words) *out_words = 0;
    if (log && log_size)
        snprintf(log, log_size, "HLSL -> SPIR-V translation not built (glslang not found)");
    return -1;
}

extern "C" void rsx_hlsl_to_spirv_cache_stats(RsxSpirvCacheStats* out)
{
    if (out) memset(out, 0, sizeof *out);
}

extern "C" void rsx_hlsl_to_spirv_cache_reset(void) {}

#endif

/* See rsx_shader_spirv.h. Plain word surgery: built with or without glslang. */
extern "C" int rsx_spirv_place_input_attachments(u32* w, u32* nwords, u32 max_words,
                                                 u32 set, u32* index_mask)
{
    enum { OP_DECORATE = 71, DEC_BINDING = 33, DEC_SET = 34, DEC_INPUT_ATTACHMENT_INDEX = 43 };
    if (index_mask) *index_mask = 0;
    if (!w || !nwords) return -1;
    u32 n = *nwords;
    if (n < 5 || w[0] != 0x07230203u) return -1;
    /* At most a handful of subpass inputs: (id, index, has binding, has set). */
    enum { MAX_IN = 8 };
    u32 id[MAX_IN], idx[MAX_IN], have[MAX_IN], count = 0, mask = 0;
    for (u32 i = 5; i < n; ) {
        const u32 wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (!wc || i + wc > n) return -1;
        if (op == OP_DECORATE && wc >= 4 && w[i + 2] == DEC_INPUT_ATTACHMENT_INDEX) {
            if (count == MAX_IN || w[i + 3] >= RSX_SPIRV_FBFETCH_MAX) return -1;
            id[count] = w[i + 1]; idx[count] = w[i + 3]; have[count] = 0; count++;
            mask |= 1u << w[i + 3];
        }
        i += wc;
    }
    if (!count) return 0;
    for (u32 i = 5; i < n; ) {
        const u32 wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (op == OP_DECORATE && wc >= 4 && (w[i + 2] == DEC_BINDING || w[i + 2] == DEC_SET))
            for (u32 k = 0; k < count; k++) {
                if (id[k] != w[i + 1]) continue;
                if (w[i + 2] == DEC_BINDING) { w[i + 3] = idx[k]; have[k] |= 1u; }
                else                         { w[i + 3] = set;    have[k] |= 2u; }
            }
        i += wc;
    }
    /* A decoration the front end left out goes in after the index's own. */
    for (u32 i = 5; i < n; ) {
        const u32 wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        u32 step = wc;
        if (op == OP_DECORATE && wc >= 4 && w[i + 2] == DEC_INPUT_ATTACHMENT_INDEX)
            for (u32 k = 0; k < count; k++) {
                if (id[k] != w[i + 1]) continue;
                for (u32 bit = 1; bit <= 2; bit++) {
                    if (have[k] & bit) continue;
                    if (n + 4u > max_words) return -1;
                    memmove(&w[i + step + 4], &w[i + step], (size_t)(n - i - step) * sizeof *w);
                    w[i + step] = (4u << 16) | OP_DECORATE; w[i + step + 1] = id[k];
                    w[i + step + 2] = (bit == 1u) ? (u32)DEC_BINDING : (u32)DEC_SET;
                    w[i + step + 3] = (bit == 1u) ? idx[k] : set;
                    have[k] |= bit; step += 4; n += 4;
                }
            }
        i += step;
    }
    *nwords = n;
    if (index_mask) *index_mask = mask;
    return 0;
}
