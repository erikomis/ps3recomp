/*
 * ps3recomp - RSX Vertex Program (NV40 ISA) -> HLSL decompiler
 *
 * See rsx_vp_decompiler.h. The 4-word instruction encoding (D0..D3 fields,
 * source operand layout, opcode numbers) follows the public NV40 vertex
 * program layout as documented in the NV_vertex_program3 extension spec and
 * the envytools rnndb; RPCS3 was consulted as a READ-ONLY semantics oracle
 * for the field positions and the dest-write rules (no code copied).
 *
 * Field facts used (verified against the oracle 2026-07-03):
 *   D0: mask_w/z/y/x pairs [2:9] are the CC swizzle, cond [10:12],
 *       cond_test_enable [13], dst_tmp [15:20], src0/1/2_abs [21:23],
 *       addr_reg_sel [24], saturate [26], vec_result [30]
 *   D1: src0h [0:7], input_src [8:11], const_src [12:21],
 *       vec_opcode [22:26], sca_opcode [27:31]
 *   D2: src2h [0:5], src1 [6:22], src0l [23:31]
 *   D3: end [0], index_const [1], dst [2:6], sca_dst_tmp [7:12],
 *       vec_writemask w/z/y/x [13:16], sca_writemask w/z/y/x [17:20],
 *       src2l [21:31]
 *   SRC (17 bits): reg_type [0:1] (1 = temp, 2 = input, 3 = constant),
 *       tmp_src [2:7], swz w/z/y/x [8:15] (2 bits each), neg [16]
 *   Dest rules: the VEC result goes to output o[D3.dst] when D0.vec_result
 *       (dst 0x1F = none) AND to temp r[D0.dst_tmp] (0x3F = none); the SCA
 *       result goes to o[D3.dst] when !D0.vec_result, else to
 *       r[D3.sca_dst_tmp]. The SCA unit reads SRC2.
 *   VEC ADD reads src0 + src2 (not src1).
 *   Output register map: o0 = HPOS, o1 = COL0, o2 = COL1, o3/o4 = back-face
 *       colors, o5.x = FOG, o6 = point size / TEX9, o7..o14 = TEX0..7,
 *       o15 = TEX8. Unwritten outputs default to (0,0,0,1).
 */
#include "rsx_vp_decompiler.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- little-endian word read (RPCS3-capture native order) --------------- */
static u32 rd_le(const u8* p)
{ return (u32)p[0] | ((u32)p[1]<<8) | ((u32)p[2]<<16) | ((u32)p[3]<<24); }

/* ---- opcode names ------------------------------------------------------ */
const char* rsx_vp_vec_name(u32 op)
{
    static const char* n[] = {"NOP","MOV","MUL","ADD","MAD","DP3","DPH","DP4",
        "DST","MIN","MAX","SLT","SGE","ARL","FRC","FLR","SEQ","SFL","SGT","SLE",
        "SNE","STR","SSG","?","?","TXL"};
    return op < 26 ? n[op] : "?";
}
const char* rsx_vp_sca_name(u32 op)
{
    static const char* n[] = {"NOP","MOV","RCP","RCC","RSQ","EXP","LOG","LIT",
        "BRA","BRI","CAL","CLI","RET","LG2","EX2","SIN","COS","BRB","CLB","PSH","POP"};
    return op < 21 ? n[op] : "?";
}

u32 rsx_vp_program_size_instrs(const u8* ucode, u32 max_bytes)
{
    if (!ucode) return 0;
    u32 off = 0, instrs = 0;
    while (off + 16 <= max_bytes) {
        u32 d3 = rd_le(ucode + off + 12);
        instrs++;
        off += 16;
        if (d3 & 1u) return instrs;   /* D3.end */
    }
    return 0;
}

/* ---- output appender --------------------------------------------------- */
typedef struct { char* p; u32 cap; u32 len; int overflow; } Out;
static void emit(Out* o, const char* s)
{
    u32 n = (u32)strlen(s);
    if (o->len + n + 1 > o->cap) { o->overflow = 1; return; }
    memcpy(o->p + o->len, s, n); o->len += n; o->p[o->len] = '\0';
}

/* ---- source operand ---------------------------------------------------- */
static const char SWZ[4] = {'x','y','z','w'};

/* Build the HLSL expression for one 17-bit source field.
 * reg_type: 1 = temp r[], 2 = input v[], 3 = constant vp_c[]. */
static void emit_src(u32 src, int is_abs, u32 input_src, u32 const_src,
                     int index_const, u32 addr_sel, u32 addr_swz,
                     char* buf, u32 bufsz)
{
    u32 reg_type = src & 3;
    u32 tmp_src  = (src >> 2) & 0x3F;
    u32 sw = (src >> 8) & 3, sz = (src >> 10) & 3;
    u32 sy = (src >> 12) & 3, sx = (src >> 14) & 3;
    int neg = (src >> 16) & 1;

    char base[64];
    switch (reg_type) {
    case 2:  snprintf(base, sizeof(base), "v[%u]", input_src & 15); break;
    case 3:
        if (index_const)
            snprintf(base, sizeof(base), "vp_c[(%uu + a%u.%c) & 511u]",
                     const_src, addr_sel & 1, SWZ[addr_swz & 3]);
        else
            snprintf(base, sizeof(base), "vp_c[%u]", const_src & 511);
        break;
    default: snprintf(base, sizeof(base), "r[%u]", tmp_src & 31); break;
    }

    char swz[8];
    swz[0]='.'; swz[1]=SWZ[sx]; swz[2]=SWZ[sy]; swz[3]=SWZ[sz]; swz[4]=SWZ[sw]; swz[5]='\0';

    const char* pre = neg ? "-" : "";
    if (is_abs) snprintf(buf, bufsz, "%sabs(%s)%s", pre, base, swz);
    else        snprintf(buf, bufsz, "%s(%s)%s", pre, base, swz);
}

/* writemask string from 4 bits (x,y,z,w order) -> "xyzw" subset */
static void mask_str(int mx,int my,int mz,int mw, char* m)
{
    int i=0;
    if (mx) m[i++]='x';
    if (my) m[i++]='y';
    if (mz) m[i++]='z';
    if (mw) m[i++]='w';
    m[i]='\0';
}

/* Emit "    dst.mask = _v.mask;" (skips when mask empty). */
static void emit_store(Out* b, const char* dst_fmt, u32 idx, const char* m)
{
    if (!m[0]) return;
    char line[96];
    char dst[32];
    snprintf(dst, sizeof(dst), dst_fmt, idx);
    snprintf(line, sizeof(line), "        %s.%s = _v.%s;\n", dst, m, m);
    emit(b, line);
}

/* ---- flow control -------------------------------------------------------- */
#define RSX_VP_MAX_INSTR 512

static u32 s_vp_branch_base = 0;   /* VP slot the program being decompiled starts at */
void rsx_vp_set_branch_base(u32 start_slot) { s_vp_branch_base = start_slot; }

/* BRA BRI CAL CLI RET BRB CLB (scalar opcodes). */
static int vp_is_flow(u32 sca_op)
{
    return sca_op == 0x08 || sca_op == 0x09 || sca_op == 0x0A || sca_op == 0x0B ||
           sca_op == 0x0C || sca_op == 0x11 || sca_op == 0x12;
}

/* Branch target (NV40 layout, RPCS3 as oracle): D0[23] << 9 | D2[0:5] << 3 |
 * D3[29:31], an absolute VP slot; made relative to the program start. */
static u32 vp_branch_target(u32 d0, u32 d2, u32 d3)
{
    const u32 t = (((d0 >> 23) & 1u) << 9) | ((d2 & 0x3Fu) << 3) | ((d3 >> 29) & 7u);
    return t >= s_vp_branch_base ? t - s_vp_branch_base : t;
}

/* Condition-code state for one instruction (D0). The NV40 VP has two CC
 * registers; a write under cond-test lands only in the components whose
 * CC component (through the D0 CC swizzle) compares true against zero.
 * cond: 0 = never, 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 = always. */
typedef struct { int test; u32 cond, sel; char swz[4]; } CondCtx;

/* Emit the store, predicated per component when a cond test is active. */
static void emit_store_cc(Out* b, const char* dst_fmt, u32 idx, const char* m, const CondCtx* cc)
{
    if (!cc->test) { emit_store(b, dst_fmt, idx, m); return; }
    if (cc->cond == 0) return;                      /* FL: never writes */
    static const char* cmp[8] = { 0, "<", "==", "<=", ">", "!=", ">=", 0 };
    char dst[32];
    snprintf(dst, sizeof(dst), dst_fmt, idx);
    for (const char* c = m; *c; c++) {
        const int ci = (*c == 'x') ? 0 : (*c == 'y') ? 1 : (*c == 'z') ? 2 : 3;
        char line[160];
        snprintf(line, sizeof(line), "        if (cc[%u].%c %s 0.0) %s.%c = _v.%c;\n",
                 cc->sel, cc->swz[ci], cmp[cc->cond], dst, *c, *c);
        emit(b, line);
    }
}

static u32 vec_source_use(u32 op, int* exact)
{
    switch (op) {
    case 0x00: return 0;       /* NOP */
    case 0x01: return 1u;      /* src0 */
    case 0x02: return 3u;      /* src0, src1 */
    case 0x03: return 5u;      /* src0, src2 */
    case 0x04: return 7u;      /* src0, src1, src2 */
    case 0x05: case 0x06: case 0x07: case 0x08:
    case 0x09: case 0x0A: case 0x0B: case 0x0C:
    case 0x10: case 0x12: case 0x13: case 0x14:
        return 3u;             /* src0, src1 */
    case 0x0D: case 0x0E: case 0x0F: case 0x16: case 0x19:
        return 1u;             /* src0 */
    case 0x11: case 0x15:
        return 0;              /* source-independent constants */
    default:
        *exact = 0;
        return 0;
    }
}

static u32 sca_source_use(u32 op, int* exact)
{
    switch (op) {
    case 0x00:
        return 0;
    case 0x01: case 0x02: case 0x03: case 0x04:
    case 0x05: case 0x06: case 0x07:
    case 0x0D: case 0x0E: case 0x0F: case 0x10:
        return 4u;             /* scalar ALU reads src2 */
    default:
        /* Flow control and currently unsupported scalar opcodes make a
         * narrowed data-flow result unsafe. */
        *exact = 0;
        return 0;
    }
}

int rsx_vp_analyze_inputs(const u8* ucode, u32 max_bytes,
                          rsx_vp_input_analysis* analysis)
{
    if (!ucode || !analysis) return -1;
    analysis->input_mask = 0;
    analysis->exact = 1;
    u32 off = 0;
    int instrs = 0;
    int ended = 0;
    while (off + 16 <= max_bytes) {
        const u32 d1 = rd_le(ucode + off + 4);
        const u32 d2 = rd_le(ucode + off + 8);
        const u32 d3 = rd_le(ucode + off + 12);
        off += 16;
        instrs++;

        const u32 vec_op = (d1 >> 22) & 0x1F;
        const u32 sca_op = (d1 >> 27) & 0x1F;
        const u32 input_src = (d1 >> 8) & 0xF;
        const u32 src0 = ((d2 >> 23) & 0x1FF) | ((d1 & 0xFF) << 9);
        const u32 src1 = (d2 >> 6) & 0x1FFFF;
        const u32 src2 = ((d3 >> 21) & 0x7FF) | ((d2 & 0x3F) << 11);
        const u32 sources[3] = {src0, src1, src2};
        const int vec_writes = ((d3 >> 13) & 0xFu) != 0;
        const int sca_writes = ((d3 >> 17) & 0xFu) != 0;
        u32 use = 0;
        if (vec_writes && vec_op)
            use |= vec_source_use(vec_op, &analysis->exact);
        if (sca_writes && sca_op)
            use |= sca_source_use(sca_op, &analysis->exact);
        for (u32 source = 0; source < 3; source++)
            if ((use & (1u << source)) && (sources[source] & 3u) == 2u)
                analysis->input_mask |= 1u << input_src;

        if (d3 & 1u) {
            ended = 1;
            break;
        }
    }
    if (!ended) {
        analysis->input_mask = 0xFFFFu;
        analysis->exact = 0;
        return -1;
    }
    if (!analysis->exact)
        analysis->input_mask = 0xFFFFu;
    return instrs;
}

int rsx_vp_analyze_constants(const u8* ucode, u32 max_bytes,
                             rsx_vp_const_usage* usage)
{
    if (!usage) return -1;
    usage->lo = 1; usage->hi = 0; usage->relative = 0; usage->valid = 0;
    if (!ucode) return -1;
    u32 off = 0;
    int instrs = 0;
    while (off + 16 <= max_bytes) {
        const u32 d1 = rd_le(ucode + off + 4);
        const u32 d2 = rd_le(ucode + off + 8);
        const u32 d3 = rd_le(ucode + off + 12);
        off += 16;
        instrs++;
        /* The same fields emit_src's callers decode. */
        const u32 const_src = (d1 >> 12) & 0x3FF;
        const int index_const = (d3 >> 1) & 1;
        const u32 src[3] = {
            ((d2 >> 23) & 0x1FF) | ((d1 & 0xFF) << 9),
            (d2 >> 6) & 0x1FFFF,
            ((d3 >> 21) & 0x7FF) | ((d2 & 0x3F) << 11),
        };
        for (int i = 0; i < 3; i++) {
            if ((src[i] & 3u) != 3u) continue;
            if (index_const) { usage->relative = 1; continue; }
            const u32 c = const_src & 511u;
            if (usage->lo > usage->hi) { usage->lo = usage->hi = c; }
            else { if (c < usage->lo) usage->lo = c; if (c > usage->hi) usage->hi = c; }
        }
        if (d3 & 1u) { usage->valid = 1; return instrs; }
    }
    return -1;
}

static int rsx_vp_decompile_impl(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, int compact_inputs,
    u32 input_mask, char* out, u32 out_size);

int rsx_vp_decompile(const u8* ucode, u32 max_bytes, char* out, u32 out_size)
{
    return rsx_vp_decompile_ex(ucode, max_bytes, 0u, out, out_size);
}

int rsx_vp_decompile_ex(const u8* ucode, u32 max_bytes, u32 vtex_mask,
                        char* out, u32 out_size)
{
    return rsx_vp_decompile_impl(
        ucode, max_bytes, vtex_mask, 0, 0xFFFFu, out, out_size);
}

int rsx_vp_decompile_compact_ex(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, u32 input_mask,
    char* out, u32 out_size)
{
    rsx_vp_input_analysis analysis;
    if (rsx_vp_analyze_inputs(ucode, max_bytes, &analysis) < 0 ||
        !analysis.exact ||
        (analysis.input_mask & ~(input_mask & 0xFFFFu)) != 0)
        input_mask = 0xFFFFu;
    else
        input_mask = analysis.input_mask;
    return rsx_vp_decompile_impl(
        ucode, max_bytes, vtex_mask, 1, input_mask, out, out_size);
}

static int rsx_vp_decompile_impl(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, int compact_inputs,
    u32 input_mask, char* out, u32 out_size)
{
    if (!ucode || !out || out_size < 256) return -1;

    /* Body is built first, preamble/epilogue wrap it. */
    static char body[192 * 1024];
    Out b = { body, sizeof(body), 0, 0 };
    body[0] = '\0';

    int n_cond_skipped = 0, n_flow_skipped = 0;

    /* Flow control (BRI/CAL/CLI/RET...). It carries no write mask, so it was
     * dropped and every block ran straight through: a lit shader that
     * branches around its lighting when lighting is off (@20 -> 134 on
     * cc.y == 0 in Tornado Outbreak's UI/particle shader) zeroed its colour
     * and summed no lights -- black text, black smoke, black leaves.
     *
     * A branching program is emitted as a block state machine: leaders are
     * the entry, every branch target and the instruction after every branch;
     * each block is "if (_pc == N) { ... _pc = next-or-target; }" inside a
     * bounded loop, with a small call stack for CAL/RET. Branch-free programs
     * are emitted exactly as before. Targets are VP slot addresses; the slot
     * the program starts at comes from rsx_vp_set_branch_base(). */
    static u8 leader[RSX_VP_MAX_INSTR + 1];
    memset(leader, 0, sizeof leader);
    int has_flow = 0;
    {
        u32 o2 = 0; int k = 0;
        while (o2 + 16 <= max_bytes && k < RSX_VP_MAX_INSTR) {
            const u32 e0 = rd_le(ucode + o2), e1 = rd_le(ucode + o2 + 4);
            const u32 e2 = rd_le(ucode + o2 + 8), e3 = rd_le(ucode + o2 + 12);
            const u32 so = (e1 >> 27) & 0x1F;
            if (vp_is_flow(so)) {
                has_flow = 1;
                const u32 t = vp_branch_target(e0, e2, e3);
                if (t < RSX_VP_MAX_INSTR) leader[t] = 1;
                leader[k + 1] = 1;
            }
            k++; o2 += 16;
            if (e3 & 1u) break;
        }
        leader[0] = 1;
    }
    int block_open = 0;

    u32 off = 0; int instrs = 0;
    while (off + 16 <= max_bytes) {
        u32 d0 = rd_le(ucode+off+0), d1 = rd_le(ucode+off+4);
        u32 d2 = rd_le(ucode+off+8), d3 = rd_le(ucode+off+12);
        if (has_flow && instrs < RSX_VP_MAX_INSTR && leader[instrs]) {
            char line[64];
            if (block_open) {
                snprintf(line, sizeof line, "        _pc = %d;\n    }\n", instrs);
                emit(&b, line);
            }
            snprintf(line, sizeof line, "    if (_pc == %d) {\n", instrs);
            emit(&b, line);
            block_open = 1;
        }
        off += 16; instrs++;

        u32 vec_op = (d1 >> 22) & 0x1F;
        u32 sca_op = (d1 >> 27) & 0x1F;
        u32 input_src = (d1 >> 8) & 0xF;
        u32 const_src = (d1 >> 12) & 0x3FF;
        int index_const = (d3 >> 1) & 1;

        /* assemble the three 17-bit source fields */
        u32 src0 = ((d2 >> 23) & 0x1FF) | ((d1 & 0xFF) << 9);
        u32 src1 = (d2 >> 6) & 0x1FFFF;
        u32 src2 = ((d3 >> 21) & 0x7FF) | ((d2 & 0x3F) << 11);
        int a0 = (d0 >> 21) & 1, a1 = (d0 >> 22) & 1, a2 = (d0 >> 23) & 1;
        u32 addr_sel = (d0 >> 24) & 1;
        u32 addr_swz = d0 & 3;
        int saturate = (d0 >> 26) & 1;
        int cond_test = (d0 >> 13) & 1;
        u32 cond = (d0 >> 10) & 7;

        char A[96], B[96], C[96];
        emit_src(src0, a0, input_src, const_src, index_const, addr_sel, addr_swz, A, sizeof(A));
        emit_src(src1, a1, input_src, const_src, index_const, addr_sel, addr_swz, B, sizeof(B));
        emit_src(src2, a2, input_src, const_src, index_const, addr_sel, addr_swz, C, sizeof(C));

        u32 dst_tmp     = (d0 >> 15) & 0x3F;
        u32 dst_out     = (d3 >> 2) & 0x1F;
        u32 sca_dst_tmp = (d3 >> 7) & 0x3F;
        int vec_result  = (d0 >> 30) & 1;

        int vmx=(d3>>16)&1, vmy=(d3>>15)&1, vmz=(d3>>14)&1, vmw=(d3>>13)&1;
        int smx=(d3>>20)&1, smy=(d3>>19)&1, smz=(d3>>18)&1, smw=(d3>>17)&1;

        /* Condition codes (D0: CC swizzle [2:9], cond [10:12], test [13],
         * update-enable [14] and [29], CC register select [25]). They were
         * not modeled: every predicated write ran unconditionally and every
         * CC-only write was dropped. Tornado Outbreak's UI shader replaces
         * the vertex colour with a material constant under a CC test, so its
         * text took that constant's alpha of 0 and the alpha test discarded
         * every glyph. */
        CondCtx cc = { cond_test && cond != 7, cond, (d0 >> 25) & 1, {0} };
        cc.swz[0] = SWZ[(d0 >> 8) & 3]; cc.swz[1] = SWZ[(d0 >> 6) & 3];
        cc.swz[2] = SWZ[(d0 >> 4) & 3]; cc.swz[3] = SWZ[(d0 >> 2) & 3];
        const int cc_update = ((d0 >> 14) & 1) && ((d0 >> 29) & 1);
        if (cc.test) n_cond_skipped++;

        /* ---- vector ALU ---- */
        if ((vmx|vmy|vmz|vmw) && vec_op != 0x00) {
            char rhs[512];
            int handled = 1;
            switch (vec_op) {
            case 0x01: snprintf(rhs,sizeof rhs,"%s",A); break;                 /* MOV */
            case 0x02: snprintf(rhs,sizeof rhs,"vp_mul((%s),(%s))",A,B); break;  /* MUL */
            case 0x03: snprintf(rhs,sizeof rhs,"(%s)+(%s)",A,C); break;        /* ADD: src0 + src2 */
            case 0x04: snprintf(rhs,sizeof rhs,"vp_mul((%s),(%s))+(%s)",A,B,C); break; /* MAD */
            case 0x05: snprintf(rhs,sizeof rhs,"vp_dot3((%s),(%s))",A,B); break; /* DP3 */
            case 0x06: snprintf(rhs,sizeof rhs,"(vp_dot3((%s),(%s))+(%s).w)",A,B,B); break; /* DPH */
            case 0x07: snprintf(rhs,sizeof rhs,"vp_dot4((%s),(%s))",A,B); break; /* DP4 */
            case 0x08: snprintf(rhs,sizeof rhs,"float4(1,(%s).y*(%s).y,(%s).z,(%s).w)",A,B,A,B); break; /* DST */
            case 0x09: snprintf(rhs,sizeof rhs,"min((%s),(%s))",A,B); break;   /* MIN */
            case 0x0A: snprintf(rhs,sizeof rhs,"max((%s),(%s))",A,B); break;   /* MAX */
            case 0x0B: snprintf(rhs,sizeof rhs,"(float4)((%s)<(%s))",A,B); break;  /* SLT */
            case 0x0C: snprintf(rhs,sizeof rhs,"(float4)((%s)>=(%s))",A,B); break; /* SGE */
            case 0x0E: snprintf(rhs,sizeof rhs,"frac(%s)",A); break;           /* FRC */
            case 0x0F: snprintf(rhs,sizeof rhs,"floor(%s)",A); break;          /* FLR */
            case 0x10: snprintf(rhs,sizeof rhs,"(float4)((%s)==(%s))",A,B); break; /* SEQ */
            case 0x11: snprintf(rhs,sizeof rhs,"(float4)0"); break;            /* SFL */
            case 0x12: snprintf(rhs,sizeof rhs,"(float4)((%s)>(%s))",A,B); break;  /* SGT */
            case 0x13: snprintf(rhs,sizeof rhs,"(float4)((%s)<=(%s))",A,B); break; /* SLE */
            case 0x14: snprintf(rhs,sizeof rhs,"(float4)((%s)!=(%s))",A,B); break; /* SNE */
            case 0x15: snprintf(rhs,sizeof rhs,"float4(1,1,1,1)"); break;      /* STR */
            case 0x16: snprintf(rhs,sizeof rhs,"sign(%s)",A); break;           /* SSG */
            case 0x19: {
                const u32 tex_unit = (d2 >> 8) & 3u;
                if ((vtex_mask >> tex_unit) & 1u)
                    snprintf(rhs, sizeof rhs,
                        "rsx_vtex%u.SampleLevel(rsx_vsamp%u, (%s).xy, 0.0)",
                        tex_unit, tex_unit, A);
                else
                    snprintf(rhs, sizeof rhs, "float4(0,0,0,0)");
                break;
            }
            case 0x0D: /* ARL: address register load, rounds down */
                if (vmx|vmy|vmz|vmw) {
                    char m[6]; mask_str(vmx,vmy,vmz,vmw,m);
                    char line[256];
                    snprintf(line,sizeof line,
                        "    { int4 _a = (int4)floor(%s); a%u.%s = _a.%s; }\n",
                        A, addr_sel, m, m);
                    emit(&b, line);
                }
                handled = 0;
                break;
            default:
                n_flow_skipped++;
                emit(&b, "    /* TODO: unhandled VP vec op */\n");
                handled = 0;
                break;
            }

            if (handled) {
                char m[6]; mask_str(vmx,vmy,vmz,vmw,m);
                char line[600];
                snprintf(line,sizeof line,"    { float4 _v = (float4)(%s);%s\n",
                         rhs, saturate ? " _v = saturate(_v);" : "");
                emit(&b, line);
                if (vec_result && dst_out != 0x1F)
                    emit_store_cc(&b, "o[%u]", dst_out & 15, m, &cc);
                if (dst_tmp != 0x3F)
                    emit_store_cc(&b, "r[%u]", dst_tmp & 31, m, &cc);
                if (cc_update)
                    emit_store_cc(&b, "cc[%u]", cc.sel, m, &cc);
                emit(&b, "    }\n");
            }
        }

        /* Flow control has no write mask, so the ALU path below skips it
         * silently. Mark it, with the decoded target, so a dump shows where a
         * program branches. */
        char flow_term[256] = "";
        if (vp_is_flow(sca_op)) {
            const u32 tgt = vp_branch_target(d0, d2, d3);
            char line[160];
            snprintf(line, sizeof line, "    /* FLOW %s @%d -> %u cond=%u test=%d swz=%c%c%c%c */\n",
                     rsx_vp_sca_name(sca_op), instrs - 1, tgt, cond, cond_test,
                     SWZ[(d0 >> 8) & 3], SWZ[(d0 >> 6) & 3], SWZ[(d0 >> 4) & 3], SWZ[(d0 >> 2) & 3]);
            emit(&b, line);
            /* The condition applies whether or not cond_test is set: every
             * branch in these programs has test=0 with a real cond. */
            static const char* cmp[8] = { 0, "<", "==", "<=", ">", "!=", ">=", 0 };
            char c[48];
            if (cond == 7)      snprintf(c, sizeof c, "true");
            else if (cond == 0) snprintf(c, sizeof c, "false");
            else snprintf(c, sizeof c, "(cc[%u].%c %s 0.0)", (d0 >> 25) & 1,
                          SWZ[(d0 >> 8) & 3], cmp[cond]);
            const int next = instrs;
            if (sca_op == 0x09 || sca_op == 0x08)          /* BRI, BRA */
                snprintf(flow_term, sizeof flow_term, "        _pc = %s ? %u : %d;\n", c, tgt, next);
            else if (sca_op == 0x0A || sca_op == 0x0B)     /* CAL, CLI */
                snprintf(flow_term, sizeof flow_term,
                         "        if (%s) { _cs[_csp] = %d; _csp = min(_csp + 1, 7); _pc = %u; } else _pc = %d;\n",
                         c, next, tgt, next);
            else if (sca_op == 0x0C)                       /* RET */
                snprintf(flow_term, sizeof flow_term,
                         "        if (%s) { if (_csp > 0) { _csp--; _pc = _cs[_csp]; } else _pc = -1; } else _pc = %d;\n",
                         c, next);
            else {                                         /* BRB/CLB: boolean-register branches */
                n_flow_skipped++;
                snprintf(flow_term, sizeof flow_term,
                         "        _pc = %d; /* TODO: %s not modelled */\n", next, rsx_vp_sca_name(sca_op));
            }
        }
        /* ---- scalar ALU (reads SRC2) ---- */
        if ((smx|smy|smz|smw) && sca_op != 0x00) {
            char rhs[256];
            switch (sca_op) {
            case 0x01: snprintf(rhs,sizeof rhs,"%s",C); break;                /* MOV */
            case 0x02: snprintf(rhs,sizeof rhs,"(1.0/(%s).x)",C); break;      /* RCP */
            case 0x03: snprintf(rhs,sizeof rhs,"clamp(1.0/(%s).x, 5.42101e-20, 1.884467e19)",C); break; /* RCC */
            case 0x04: snprintf(rhs,sizeof rhs,"rsqrt(max(abs((%s).x), 1e-10))",C); break; /* RSQ */
            case 0x05: snprintf(rhs,sizeof rhs,"exp2((%s).x)",C); break;      /* EXP */
            case 0x06: snprintf(rhs,sizeof rhs,"log2(max(abs((%s).x), 1e-10))",C); break; /* LOG */
            case 0x0D: snprintf(rhs,sizeof rhs,"log2(max(abs((%s).x), 1e-10))",C); break; /* LG2 */
            case 0x0E: snprintf(rhs,sizeof rhs,"exp2((%s).x)",C); break;      /* EX2 */
            case 0x0F: snprintf(rhs,sizeof rhs,"sin((%s).x)",C); break;       /* SIN */
            case 0x10: snprintf(rhs,sizeof rhs,"cos((%s).x)",C); break;       /* COS */
            case 0x07: /* LIT: (1, max(s.x,0), s.x>0 ? 2^(s.w*log2(max(s.y,eps))) : 0, 1) */
                snprintf(rhs,sizeof rhs,
                    "float4(1.0, max((%s).x, 0.0), ((%s).x > 0.0) ? "
                    "exp2(clamp((%s).w, -127.996, 127.996) * log2(max((%s).y, 1e-10))) : 0.0, 1.0)",
                    C, C, C, C);
                break;
            default:
                n_flow_skipped++;
                emit(&b, "    /* TODO: VP flow-control op skipped */\n");
                rhs[0]='\0';
                break;
            }
            if (rhs[0]) {
                char m[6]; mask_str(smx,smy,smz,smw,m);
                char line[600];
                snprintf(line,sizeof line,"    { float4 _v = (float4)(%s);%s\n",
                         rhs, saturate ? " _v = saturate(_v);" : "");
                emit(&b, line);
                /* SCA writes the output register when the VEC unit does not
                 * own it; otherwise it targets its own temp. */
                if (!vec_result && dst_out != 0x1F)
                    emit_store_cc(&b, "o[%u]", dst_out & 15, m, &cc);
                if (sca_dst_tmp != 0x3F)
                    emit_store_cc(&b, "r[%u]", sca_dst_tmp & 31, m, &cc);
                emit(&b, "    }\n");
            }
        }

        if (has_flow && flow_term[0]) {
            emit(&b, flow_term);
            emit(&b, "    }\n");
            block_open = 0;
        }
        if (d3 & 1u) break; /* end */
    }
    if (block_open) emit(&b, "        _pc = -1;\n    }\n");

    if (b.overflow) return -1;

    /* ---- assemble full shader ---- */
    Out o = { out, out_size, 0, 0 };
    if (!compact_inputs) {
        emit(&o,
            /* All 16 RSX vertex attributes arrive as float4 (the harness
             * fetches and converts them on the CPU). */
            "struct VSInput {\n"
            "    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n"
            "    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n"
            "    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n"
            "    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n"
            "};\n");
    } else {
        emit(&o, "struct VSInput {\n");
        if (!(input_mask & 0xFFFFu))
            emit(&o, "    uint vertex_id:SV_VertexID;\n");
        for (u32 attr = 0; attr < 16; attr++) {
            if (!(input_mask & (1u << attr))) continue;
            char declaration[64];
            snprintf(declaration, sizeof(declaration),
                     "    float4 a%u:ATTR%u;\n", attr, attr);
            emit(&o, declaration);
        }
        emit(&o, "};\n");
    }
    emit(&o,
        "struct VSOutput {\n"
        "    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n"
        "    float4 fog:FOG;\n"
        "    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
        "    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n"
        "    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n"
        "};\n"
        /* b0: 512 vec4 transform constants + the RSX viewport transform,
         * pre-mapped by the harness to D3D clip space:
         *   ndc.xyz = clip.xyz * vp_posscale.xyz + clip.w * vp_posoffset.xyz */
        "cbuffer VPConst : register(b0) {\n"
        "    float4 vp_c[512];\n"
        "    float4 vp_posscale;\n"
        "    float4 vp_posoffset;\n"
        "};\n"
        /* NV vertex programs multiply by the legacy rule: 0 times anything,
         * INF and NaN included, is 0. IEEE gives NaN, and one RCP of a zero
         * distance then poisons a whole lighting sum -- Tornado Outbreak's UI
         * text came out NaN, which the FP's NaN guard turned into black. */
        /* Scalar logic per component: glslang's HLSL front end (the Metal
         * path) does not take || on vectors. */
        "float vp_mul1(float a, float b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }\n"
        "float4 vp_mul(float4 a, float4 b) { return float4(vp_mul1(a.x, b.x), vp_mul1(a.y, b.y),"
        " vp_mul1(a.z, b.z), vp_mul1(a.w, b.w)); }\n"
        "float vp_dot3(float4 a, float4 b) { float4 m = vp_mul(a, b); return m.x + m.y + m.z; }\n"
        "float vp_dot4(float4 a, float4 b) { float4 m = vp_mul(a, b); return m.x + m.y + m.z + m.w; }\n");

    for (u32 vtu = 0; vtu < 4; vtu++) {
        if (!((vtex_mask >> vtu) & 1u)) continue;
        char decl[128];
        snprintf(decl, sizeof(decl),
            "Texture2D rsx_vtex%u : register(t%u);\n"
            "SamplerState rsx_vsamp%u : register(s%u);\n",
            vtu, 16u + vtu, vtu, vtu);
        emit(&o, decl);
    }

    emit(&o, "VSOutput main(VSInput input) {\n");
    if (!compact_inputs) {
        emit(&o,
            "    float4 v[16];\n"
            "    v[0]=input.a0;  v[1]=input.a1;  v[2]=input.a2;  v[3]=input.a3;\n"
            "    v[4]=input.a4;  v[5]=input.a5;  v[6]=input.a6;  v[7]=input.a7;\n"
            "    v[8]=input.a8;  v[9]=input.a9;  v[10]=input.a10; v[11]=input.a11;\n"
            "    v[12]=input.a12; v[13]=input.a13; v[14]=input.a14; v[15]=input.a15;\n");
    } else {
        emit(&o,
            "    float4 v[16];\n"
            "    [unroll] for (int _k=0;_k<16;_k++) v[_k]=float4(0,0,0,1);\n");
        for (u32 attr = 0; attr < 16; attr++) {
            if (!(input_mask & (1u << attr))) continue;
            char assignment[64];
            snprintf(assignment, sizeof(assignment),
                     "    v[%u]=input.a%u;\n", attr, attr);
            emit(&o, assignment);
        }
    }
    emit(&o,
        "    float4 r[32]; float4 o[16];\n"
        "    [unroll] for (int _i=0;_i<32;_i++) r[_i]=(float4)0;\n"
        "    [unroll] for (int _j=0;_j<16;_j++) o[_j]=float4(0,0,0,1);\n"
        "    int4 a0 = (int4)0; int4 a1 = (int4)0;\n"
        "    float4 cc[2]; cc[0] = (float4)0; cc[1] = (float4)0;\n");

    if (has_flow)
        emit(&o, "    int _pc = 0; int _cs[8]; int _csp = 0;\n"
                 "    [loop] for (int _it = 0; _it < 16384 && _pc >= 0; _it++) {\n");
    emit(&o, body);
    if (has_flow) emit(&o, "    }\n");

    /* Output register map (see header comment): o0 = HPOS through the RSX
     * viewport transform, o1/o2 = colors, o5.x = fog, o7..o14 = TEX0..7,
     * o15 = TEX8, o6 = TEX9 (RPCS3's reg_table: TEX9 shares the point-size
     * register). */
    emit(&o,
        "    VSOutput Out;\n"
        "    float4 _p = o[0];\n"
        "    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
        "    Out.col0 = o[1]; Out.col1 = o[2]; Out.fog = o[5].xxxx;\n"
        "    Out.t0=o[7];  Out.t1=o[8];  Out.t2=o[9];  Out.t3=o[10];\n"
        "    Out.t4=o[11]; Out.t5=o[12]; Out.t6=o[13]; Out.t7=o[14];\n"
        "    Out.t8=o[15]; Out.t9=o[6];\n"
        "    return Out;\n"
        "}\n");

    (void)n_cond_skipped;
    (void)n_flow_skipped;
    if (o.overflow) return -1;
    return instrs;
}

/* See rsx_vp_decompiler.h. The distances go after the last declared output,
 * so the user varyings keep their locations. */
int rsx_vp_apply_user_clip(char* hlsl, size_t cap, u32 ops)
{
    if (!ops) return 0;
    if (!hlsl) return -1;
    static const char decl_at[] = "    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n";
    static const char ret_at[] = "    return Out;\n";
    char* d = strstr(hlsl, decl_at);
    char* r = NULL;
    for (char* q = strstr(hlsl, ret_at); q; q = strstr(q + 1, ret_at)) r = q;
    if (!d || !r || r < d) return -1;
    const int hi = (ops >> 8) != 0;   /* planes 4/5 */
    char decl[128], body[512];
    snprintf(decl, sizeof decl, "    float4 clipd0:SV_ClipDistance0;%s\n",
             hi ? " float2 clipd1:SV_ClipDistance1;" : "");
    static const char* comp[6] = { "o[5].y", "o[5].z", "o[5].w", "o[6].y", "o[6].z", "o[6].w" };
    char lane[6][48];
    for (u32 p = 0; p < 6; p++) {
        const u32 op = (ops >> (p * 2u)) & 3u;
        if (op == 2u)      snprintf(lane[p], sizeof lane[p], "%s", comp[p]);
        else if (op == 1u) snprintf(lane[p], sizeof lane[p], "-(%s)", comp[p]);
        else               snprintf(lane[p], sizeof lane[p], "0.5");
    }
    int n = snprintf(body, sizeof body, "    Out.clipd0 = float4(%s, %s, %s, %s);\n",
                     lane[0], lane[1], lane[2], lane[3]);
    if (hi) snprintf(body + n, sizeof body - (size_t)n, "    Out.clipd1 = float2(%s, %s);\n", lane[4], lane[5]);
    const size_t len = strlen(hlsl), dl = strlen(decl), bl = strlen(body);
    if (len + dl + bl + 1 > cap) return -1;
    const size_t doff = (size_t)(d - hlsl) + sizeof decl_at - 1, roff = (size_t)(r - hlsl);
    /* The body first (it is further on), then the declaration. */
    memmove(hlsl + roff + bl, hlsl + roff, len - roff + 1);
    memcpy(hlsl + roff, body, bl);
    memmove(hlsl + doff + dl, hlsl + doff, len + bl - doff + 1);
    memcpy(hlsl + doff, decl, dl);
    return 0;
}

/* See rsx_vp_decompiler.h. */
int rsx_vp_screen_texcoord(const char* hlsl, u32 tc, u32* const_index)
{
    if (!hlsl || tc > 8u) return 0;
    const char* mainp = strstr(hlsl, "VSOutput main(");
    if (!mainp) return 0;
    const char* body = strchr(mainp, '{');
    if (!body) return 0;
    /* The body without white space, so the match does not hang on layout. */
    const size_t cap = strlen(body) + 1;
    char* t = (char*)malloc(cap);
    if (!t) return 0;
    size_t n = 0;
    for (const char* q = body; *q; q++)
        if (*q != ' ' && *q != '\t' && *q != '\n' && *q != '\r') t[n++] = *q;
    t[n] = 0;
    int ok = 0;
    const u32 o = 7u + tc;
    char* end = strstr(t, "VSOutputOut;");
    if (!end) goto done;
    /* The epilogue hands o[0] on as the position and o[7 + tc] as the
     * texcoord, whole. */
    { char want[64];
      if (!strstr(end, "float4_p=o[0];")) goto done;
      snprintf(want, sizeof want, "Out.t%u=o[%u];", tc, o);
      if (!strstr(end, want)) goto done; }
    /* The program's last six statements. */
    static const char stmt[] = "{float4_v=(float4)(";
    char* s6[6]; int ns = 0;
    for (char* q = end; q > t && ns < 6; ) {
        q--;
        if (!strncmp(q, stmt, sizeof stmt - 1)) s6[5 - ns++] = q;
    }
    if (ns != 6) goto done;
    /* ... which must be at the top level of main, one after the other. */
    { int depth = 0;
      for (const char* q = t; q < s6[0]; q++) { if (*q == '{') depth++; else if (*q == '}') depth--; }
      if (depth != 1) goto done; }
    {
        unsigned a = 0, b = 0, c = 0;
        /* position = r[A] and r[B].x = 1 / r[A].w, in either order */
        int form = -1;
        if (sscanf(s6[0], "{float4_v=(float4)((r[%u]).xyzw);o[0].xyzw=_v.xyzw;}", &a) == 1 &&
            sscanf(s6[1], "{float4_v=(float4)((1.0/((r[%*u]).wwww).x));r[%u].x=_v.x;}", &b) == 1) form = 0;
        else if (sscanf(s6[1], "{float4_v=(float4)((r[%u]).xyzw);o[0].xyzw=_v.xyzw;}", &a) == 1 &&
                 sscanf(s6[0], "{float4_v=(float4)((1.0/((r[%*u]).wwww).x));r[%u].x=_v.x;}", &b) == 1) form = 1;
        if (form < 0 || a >= 32u || b >= 32u || a == b) goto done;
        if (sscanf(s6[3], "{float4_v=(float4)(vp_mul(((r[%*u]).xyxx),((vp_c[%u]).xyxx))", &c) != 1 || c >= 512u) goto done;
        /* Now the exact text, with those three numbers. */
        const size_t wcap = 1024;
        char* want = (char*)malloc(wcap);
        if (!want) goto done;
        char pos[96], rcp[96];
        snprintf(pos, sizeof pos, "{float4_v=(float4)((r[%u]).xyzw);o[0].xyzw=_v.xyzw;}", a);
        snprintf(rcp, sizeof rcp, "{float4_v=(float4)((1.0/((r[%u]).wwww).x));r[%u].x=_v.x;}", a, b);
        snprintf(want, wcap,
                 "%s%s"
                 "{float4_v=(float4)(vp_mul(((r[%u]).xyxx),((r[%u]).xxxx)));r[%u].xy=_v.xy;}"
                 "{float4_v=(float4)(vp_mul(((r[%u]).xyxx),((vp_c[%u]).xyxx))+((vp_c[%u]).zwzz));r[%u].xy=_v.xy;}"
                 "{float4_v=(float4)((r[%u]).wwww);o[%u].z=_v.z;}"
                 "{float4_v=(float4)(vp_mul(((r[%u]).wwww),((r[%u]).xyxx)));o[%u].xy=_v.xy;}"
                 "VSOutputOut;",
                 form ? rcp : pos, form ? pos : rcp, a, b, a, a, c, c, a, a, o, a, a, o);
        const int same = !strncmp(s6[0], want, strlen(want));
        free(want);
        if (!same) goto done;
        /* o[0] is written by that statement alone, o[7 + tc] by those two. */
        u32 w0 = 0, wt = 0;
        char name[16]; snprintf(name, sizeof name, "o[%u].", o);
        for (const char* q = t; q < end && (q = strstr(q, "o[0].")) != NULL && q < end; q += 5) w0++;
        for (const char* q = t; q < end && (q = strstr(q, name)) != NULL && q < end; q += strlen(name)) wt++;
        if (w0 != 1 || wt != 2) goto done;
        if (const_index) *const_index = c;
        ok = 1;
    }
done:
    free(t);
    return ok;
}

/* ---- rsx_vp_screen_texcoord_w ------------------------------------------------
 * A small data-flow check over the decompiled text. main's body, after its
 * declarations, is a row of blocks
 *     { float4 _v = (float4)(EXPR); DEST.mask = _v.mask; ... }
 * each with one value and one or more writes, a write being unconditional
 * ("r[N].m = _v.m;") or under a condition code ("if (cc...) r[N].m = _v.m;").
 * The check names six of those blocks by what they compute and requires each
 * operand to be the value another of them wrote, with no write in between. */
enum { VPW_MAX_WRITES = 2048 };
typedef struct {
    char reg; unsigned idx; unsigned mask;   /* 'r' or 'o'; x=1 y=2 z=4 w=8 */
    int  cond;                               /* under a condition: the value is not known */
    const char* expr; size_t expr_len;       /* the block's EXPR */
} vpw_write;

static unsigned vpw_mask(const char* m, size_t n)
{
    unsigned k = 0;
    for (size_t i = 0; i < n; i++)
        k |= m[i] == 'x' ? 1u : m[i] == 'y' ? 2u : m[i] == 'z' ? 4u : m[i] == 'w' ? 8u : 16u;
    return k;
}

/* The write that gave register `reg`[idx] every component in `mask` its
 * value as seen by write `before` (an index into w[]): its index, -1 when
 * nothing wrote any of them (the register's initial value), -2 when the
 * components come from different writes or from a conditional one. */
static int vpw_last(const vpw_write* w, int before, char reg, unsigned idx, unsigned mask)
{
    int found = -1; unsigned left = mask;
    for (int i = before - 1; i >= 0 && left; i--) {
        if (w[i].reg != reg || w[i].idx != idx || !(w[i].mask & left)) continue;
        if (w[i].cond) return -2;
        if (found >= 0 || (w[i].mask & left) != left) return -2;   /* pieces from two writes */
        found = i; left = 0;
    }
    return found;
}

static int vpw_expr_is(const vpw_write* w, const char* text)
{
    return strlen(text) == w->expr_len && !strncmp(w->expr, text, w->expr_len);
}

/* See rsx_vp_decompiler.h. */
int rsx_vp_screen_texcoord_w(const char* hlsl, u32 tc, u32* const_index)
{
    if (!hlsl || tc > 8u) return 0;
    const char* mainp = strstr(hlsl, "VSOutput main(");
    if (!mainp) return 0;
    const char* body = strchr(mainp, '{');
    if (!body) return 0;
    const size_t cap = strlen(body) + 1;
    char* t = (char*)malloc(cap);
    vpw_write* w = (vpw_write*)malloc(sizeof(vpw_write) * VPW_MAX_WRITES);
    int ok = 0, nw = 0;
    if (!t || !w) goto done;
    { size_t n = 0;
      for (const char* q = body; *q; q++)
          if (*q != ' ' && *q != '\t' && *q != '\n' && *q != '\r') t[n++] = *q;
      t[n] = 0; }
    const u32 o = 7u + tc;
    char* end = strstr(t, "VSOutputOut;");
    if (!end) goto done;
    /* The epilogue hands o[0] on as the position (w untouched) and
     * o[7 + tc] as the texcoord, whole. */
    { char want[64];
      if (!strstr(end, "float4_p=o[0];")) goto done;
      if (!strstr(end, "Out.pos=float4(_p.xyz*vp_posscale.xyz+_p.w*vp_posoffset.xyz,_p.w);")) goto done;
      snprintf(want, sizeof want, "Out.t%u=o[%u];", tc, o);
      if (!strstr(end, want)) goto done; }
    /* The blocks: from the first one to the epilogue there is nothing else. */
    static const char head[] = "{float4_v=(float4)(";
    char* q = strstr(t, head);
    if (!q) goto done;
    /* Before the first block only declarations: no register write hides there
     * other than the [unroll] initialisers ("r[_i]=", "o[_j]="). */
    for (const char* c = t; c < q; c++)
        if ((c[0] == 'r' || c[0] == 'o') && c[1] == '[' && c[2] >= '0' && c[2] <= '9') {
            const char* e = c + 2;
            while (*e >= '0' && *e <= '9') e++;
            if (e[0] != ']' || e[1] != ';') goto done;     /* "float4 r[32];" and "float4 o[16];" only */
        }
    while (q < end) {
        if (strncmp(q, head, sizeof head - 1)) goto done;          /* something that is not a block */
        const char* expr = q + sizeof head - 1;
        const char* semi = strchr(expr, ';');
        if (!semi || semi >= end || semi == expr || semi[-1] != ')') goto done;
        const size_t expr_len = (size_t)(semi - 1 - expr);
        /* The writes, up to the block's closing brace. Every piece must be
         * one the decompiler writes: "_v=saturate(_v)" (first; the value is
         * then not EXPR and no proof statement may be this block), a store
         * "X[N].m=_v.m" or a predicated one "if(cc[K].c<op>0.0)X[N].c=_v.c",
         * X one of r, o, cc. */
        const char* c = semi + 1;
        int unknown = 0;
        if (!strncmp(c, "_v=saturate(_v);", 16)) { unknown = 1; c += 16; }
        while (*c && *c != '}') {
            const char* stmt_end = strchr(c, ';');
            if (!stmt_end || stmt_end >= end) goto done;
            int cond = unknown;
            const char* d = c;
            if (!strncmp(d, "if(cc[", 6)) {
                unsigned k = 0; int used = 0; char sw[4], op[4];
                if (sscanf(d, "if(cc[%u].%1[xyzw]%2[<=>!]0.0)%n", &k, sw, op, &used) != 3 || !used || k > 1u) goto done;
                cond = 1; d += used;
            }
            if (!strncmp(d, "cc[", 3)) {
                unsigned idx = 0; int used = 0; char m1[8], m2[8];
                if (sscanf(d, "cc[%u].%4[xyzw]=_v.%4[xyzw]%n", &idx, m1, m2, &used) != 3 ||
                    d + used != stmt_end || strcmp(m1, m2)) goto done;
            } else if ((d[0] == 'r' || d[0] == 'o') && d[1] == '[') {
                unsigned idx = 0; int used = 0; char m1[8], m2[8];
                if (sscanf(d + 1, "[%u].%4[xyzw]=_v.%4[xyzw]%n", &idx, m1, m2, &used) != 3 ||
                    d + 1 + used != stmt_end || strcmp(m1, m2)) goto done;
                if (nw >= VPW_MAX_WRITES) goto done;
                w[nw].reg = d[0]; w[nw].idx = idx; w[nw].mask = vpw_mask(m1, strlen(m1));
                w[nw].cond = cond; w[nw].expr = expr; w[nw].expr_len = expr_len;
                if (w[nw].mask & 16u) goto done;
                nw++;
            } else goto done;
            c = stmt_end + 1;
        }
        if (*c != '}') goto done;
        q = (char*)c + 1;
    }
    if (q != end) goto done;
    {
        /* S5: o[7 + tc].xy, written once and by one unconditional write;
         * no other write touches its x or y. */
        int s5 = -1;
        for (int i = 0; i < nw; i++)
            if (w[i].reg == 'o' && w[i].idx == o && (w[i].mask & 3u)) { if (s5 >= 0) goto done; s5 = i; }
        if (s5 < 0 || w[s5].cond || w[s5].mask != 3u) goto done;
        unsigned A = 0, B = 0; int used = 0;
        char text[160];
        if (sscanf(w[s5].expr, "vp_mul(((r[%u]).wwww),((r[%u]).xyxx))%n", &A, &B, &used) != 2 ||
            (size_t)used != w[s5].expr_len || A >= 32u || B >= 32u) goto done;
        /* S4: r[B].xy = r[E].xy * c.xy + c.zw */
        const int s4 = vpw_last(w, s5, 'r', B, 3u);
        if (s4 < 0 || w[s4].mask != 3u) goto done;
        unsigned E = 0, C = 0, C2 = 0;
        if (sscanf(w[s4].expr, "vp_mul(((r[%u]).xyxx),((vp_c[%u]).xyxx))+((vp_c[%u]).zwzz)%n", &E, &C, &C2, &used) != 3 ||
            (size_t)used != w[s4].expr_len || E >= 32u || C != C2 || C >= 512u) goto done;
        snprintf(text, sizeof text, "vp_mul(((r[%u]).xyxx),((vp_c[%u]).xyxx))+((vp_c[%u]).zwzz)", E, C, C);
        if (!vpw_expr_is(&w[s4], text)) goto done;
        /* S3: r[E].xy = r[F].xy * r[D].k (k one component) */
        const int s3 = vpw_last(w, s4, 'r', E, 3u);
        if (s3 < 0 || w[s3].mask != 3u) goto done;
        unsigned F = 0, D = 0; char kk[8];
        if (sscanf(w[s3].expr, "vp_mul(((r[%u]).xyxx),((r[%u]).%4[xyzw]))%n", &F, &D, kk, &used) != 3 ||
            (size_t)used != w[s3].expr_len || F >= 32u || D >= 32u || strlen(kk) != 4 ||
            kk[1] != kk[0] || kk[2] != kk[0] || kk[3] != kk[0]) goto done;
        const unsigned kbit = vpw_mask(kk, 1);
        /* S2: r[D].k = 1 / r[G].w */
        const int s2 = vpw_last(w, s3, 'r', D, kbit);
        if (s2 < 0 || w[s2].mask != kbit) goto done;
        unsigned G = 0;
        if (sscanf(w[s2].expr, "(1.0/((r[%u]).wwww).x)%n", &G, &used) != 1 || (size_t)used != w[s2].expr_len || G >= 32u) goto done;
        /* S0: o[0] = r[P], its only write. */
        int s0 = -1;
        for (int i = 0; i < nw; i++)
            if (w[i].reg == 'o' && w[i].idx == 0u) { if (s0 >= 0) goto done; s0 = i; }
        if (s0 < 0 || w[s0].cond || w[s0].mask != 15u) goto done;
        unsigned P = 0;
        if (sscanf(w[s0].expr, "(r[%u]).xyzw%n", &P, &used) != 1 || (size_t)used != w[s0].expr_len || P >= 32u) goto done;
        /* The operands are the position's own components: the same register,
         * and the same write behind them as behind what o[0] took. A
         * component nothing wrote (-1) is the initial zero in both places;
         * -2 (mixed or conditional) never passes. */
        if (A != P || G != P || F != P) goto done;
        const int pw = vpw_last(w, s0, 'r', P, 8u);
        const int px = vpw_last(w, s0, 'r', P, 1u), py = vpw_last(w, s0, 'r', P, 2u);
        if (pw == -2 || px == -2 || py == -2) goto done;
        if (vpw_last(w, s5, 'r', A, 8u) != pw) goto done;      /* the w that multiplies back */
        if (vpw_last(w, s2, 'r', G, 8u) != pw) goto done;      /* the w that divides */
        if (vpw_last(w, s3, 'r', F, 1u) != px || vpw_last(w, s3, 'r', F, 2u) != py) goto done;   /* clip.xy */
        /* The reciprocal the product at S3 used is S2's, and the screen
         * coordinate S5 used is S4's: vpw_last gave exactly those. */
        if (const_index) *const_index = C;
        ok = 1;
    }
done:
    free(t); free(w);
    return ok;
}
