#include "h3_dit.h"

#include "h3_dit_schedule.h"
#include "h3_disk_cache.h"
#include "h3_fasth3.h"
#include "h3_weights.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    TEXT_DIM = 5120,
    HIDDEN = 5376,
    HEADS = 56,
    HEAD_DIM = 128,
    INNER = HEADS * HEAD_DIM,
    FFN = 14336,
    VIDEO_CHANNELS = 24,
    VIDEO_PATCH = 96,
    AUDIO_CHANNELS = 32,
    AUDIO_STREAMS = 2,
    ROPE_FREQS = 16,
    ROPE_HALF = 48,
    SLOTS = 6,
    FINAL_SLOTS = 2
};

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *qkv_int8;
    h3_gpu_tensor *qkv_scales;
    h3_gpu_tensor *q_norm;
    h3_gpu_tensor *k_norm;
    h3_gpu_tensor *out;
    h3_gpu_tensor *out_int8;
    h3_gpu_tensor *out_scales;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *fc2;
    h3_gpu_tensor *fc1_int8;
    h3_gpu_tensor *fc1_scales;
    h3_gpu_tensor *fc2_int8;
    h3_gpu_tensor *fc2_scales;
    h3_gpu_tensor *qkv_fp8;
    h3_gpu_tensor *out_fp8;
    h3_gpu_tensor *fc1_fp8;
    h3_gpu_tensor *fc2_fp8;
    h3_gpu_tensor *gate_compress;
    h3_gpu_tensor *gate_int8;
    h3_gpu_tensor *gate_scales;
} h3_dit_block;

enum {
    STREAM_QKV,
    STREAM_OUT,
    STREAM_FC1,
    STREAM_FC2,
    STREAM_MATRICES
};

typedef struct {
    const char *path;
    uint64_t file_offset;
    size_t elements;
    unsigned field;
} h3_dit_stream_source;

typedef struct {
    h3_dit_stream_source sources[STREAM_MATRICES];
} h3_dit_stream_layer;

typedef struct {
    int8_t *qkv;
    int8_t *out;
    int8_t *fc1;
    int8_t *fc2;
    int8_t *gate;
    size_t qkv_n;
    size_t out_n;
    size_t fc1_n;
    size_t fc2_n;
    size_t gate_n;
} h3_dit_int8_host;

struct h3_dit {
    h3_gpu *gpu;
    const int *stop;
    h3_weight_store *weights;
    h3_dit_schedule *schedule;
    int fused_mlp;
    int nax_mlp;
    int int8_mlp;
    int int8_qkv;
    int int8_attention_out;
    int fp8_mlp;
    int fp8_qkv;
    int fp8_attention_out;
    int keep_bf16_qkv;
    int keep_bf16_attention_out;
    int use_slower_row_major_attention_output;
    int use_slower_unfused_int8_inputs;
    int use_slower_unfused_qkv_rope;
    int use_slower_scalar_qkv_rms;
    int use_slower_uncached_int8_scales;
    int use_slower_dynamic_fc1_k;
    int use_slower_grouped_quantizer;
    int use_int8_row_fc2;
    int ssd_streaming;
    /* H3_INT8_HOST=1: INT8 linears live in host RAM and each block is copied
     * to a device slot before it runs. Scales stay on device. With pinned host
     * copies (int8_host_pinned) two slots alternate: block N+1 is copied on the
     * copy queue while block N runs, ordered by GPU events. Otherwise one
     * slot is refilled after the previous block finishes. */
    int int8_host;
    int int8_host_pinned;
    int8_t *int8_host_arena;
    int int8_slot_used;
    h3_dit_int8_host int8_host_blocks[H3_DIT_BLOCKS];
    h3_dit_block int8_device_slot;
    h3_dit_block int8_device_slot2;
    int int8_slot_block[2];
    int int8_last_slot;
    h3_gpu_event *int8_copied[2];
    h3_gpu_event *int8_released[2];
    int keep_bf16_mlp;
    int activation_aliases;
    int fused_patch_projection;
    int fused_patch_pack;
    int token_reduction;
    int token_reduction_active;
    unsigned token_reduction_begin;
    unsigned token_reduction_end;
    unsigned token_reduction_early_steps;
    unsigned token_reduction_early_end;
    float token_reduction_scale;
    /* Per-step TR schedule: overrides begin/end based on denoising step. */
    struct { unsigned step; unsigned begin; unsigned end; }
        token_reduction_schedule[16];
    unsigned token_reduction_schedule_count;
    float spatial_rope_scale;
    int bf16_final;
    unsigned core_reuse_interval;
    unsigned core_forward_count;
    int core_residual_ready;
    /* First-block cache: always run the first active block, skip the rest
     * when its residual has barely moved. Independent of --reuse. */
    int fbc;
    int fbc_prev_ready;
    int fbc_tail_ready;
    float fbc_accum;
    unsigned fbc_full_count;
    unsigned fbc_skip_count;
    unsigned active_block_count;
    uint8_t block_active[H3_DIT_BLOCKS];
    h3_layout layout;
    h3_sigma_schedule sigmas;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    uint32_t text_rows;
    uint32_t video_condition_rows;
    uint32_t audio_condition_rows;
    uint32_t audio_rows;
    uint32_t video_rows;
    uint32_t video_total_rows;
    uint32_t audio_total_rows;
    uint32_t audio_target_start;
    uint32_t video_target_start;
    uint32_t sequence;
    int vsa;
    float vsa_sparsity;
    uint32_t vsa_prefix_n;
    uint32_t vsa_prefix[8];
    uint32_t reduced_sequence;
    uint32_t reduced_video_rows;
    uint32_t token_baseline_rows;
    h3_gpu_tensor *refined_text;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *reduced_rope_cos;
    h3_gpu_tensor *reduced_rope_sin;
    h3_gpu_tensor **row_maps;
    h3_gpu_tensor **reduced_row_maps;
    h3_gpu_tensor **final_audio_maps;
    h3_gpu_tensor **final_video_maps;
    h3_gpu_tensor *video_patch_w;
    h3_gpu_tensor *video_patch_b;
    h3_gpu_tensor *audio_patch_w;
    h3_gpu_tensor *audio_patch_b;
    h3_dit_block blocks[H3_DIT_BLOCKS];
    h3_dit_block stream_slots[2];
    h3_dit_stream_layer stream_layers[H3_DIT_BLOCKS];
    unsigned stream_ready_layer;
    unsigned stream_ready_slot;
    uint64_t stream_bytes;
    double stream_read_seconds;
    double stream_wait_seconds;
    h3_gpu_tensor *final_norm;
    h3_gpu_tensor *final_video_w;
    h3_gpu_tensor *final_video_b;
    h3_gpu_tensor *final_audio_w;
    h3_gpu_tensor *final_audio_b;
    h3_gpu_tensor *video_input;
    h3_gpu_tensor *audio_input;
    h3_gpu_tensor *video_projected_f32;
    h3_gpu_tensor *audio_projected_f32;
    h3_gpu_tensor *video_projected;
    h3_gpu_tensor *audio_projected;
    h3_gpu_tensor *video_projection_map;
    h3_gpu_tensor *audio_projection_map;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *core_input;
    h3_gpu_tensor *core_residual;
    h3_gpu_tensor *fbc_anchor;
    h3_gpu_tensor *fbc_residual;
    h3_gpu_tensor *fbc_prev;
    h3_gpu_tensor *fbc_tail;
    h3_gpu_tensor *fbc_sq;
    h3_gpu_tensor *mod_attention;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *attention_heads;
    h3_gpu_tensor *vsa_gate;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *token_pool_pairs;
    h3_gpu_tensor *token_baseline_indices;
    h3_gpu_tensor *token_expand_parents;
    h3_gpu_tensor *token_original;
    int token_original_in_qkv;
    size_t token_original_offset;
    size_t token_baseline_offset;
    h3_gpu_tensor *mod_mlp;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *mlp_output;
    h3_gpu_tensor *int8_activation;
    h3_gpu_tensor *int8_activation_scales;
    h3_gpu_tensor *int8_mlp_ws;
    h3_gpu_tensor *int8_qkv_ws;
    h3_gpu_tensor *int8_adaln_ws;
    h3_gpu_tensor *int8_attention_head_scales;
    h3_gpu_tensor *int8_attention_row_scales;
    h3_gpu_tensor *final_audio_input;
    h3_gpu_tensor *final_video_input;
    h3_gpu_tensor *final_audio_inverse;
    h3_gpu_tensor *final_video_inverse;
    h3_gpu_tensor *final_audio_norm;
    h3_gpu_tensor *final_video_norm;
    h3_gpu_tensor *final_audio_f32;
    h3_gpu_tensor *final_video_f32;
    h3_gpu_tensor *audio_output;
    h3_gpu_tensor *video_output;
    h3_gpu_tensor *audio_output_bf16;
    h3_gpu_tensor *video_output_bf16;
    h3_gpu_tensor *previous_audio_velocity;
    h3_gpu_tensor *previous_video_velocity;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static unsigned command_block_interval(const h3_dit *dit) {
    const char *value = getenv("H3_DIT_COMMAND_BLOCKS");
    if (value && *value) {
        char *end = NULL;
        long parsed = strtol(value, &end, 10);
        return end != value && !*end && parsed >= 0 &&
               parsed <= H3_DIT_BLOCKS ? (unsigned)parsed : 0;
    }
    if (h3_gpu_is_m5(dit->gpu))
        return dit->active_block_count * 3 / 5;
    return dit->active_block_count == H3_DIT_BLOCKS ? 30u : 0u;
}

static int gpu_op(h3_dit *dit, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(dit->gpu));
    return 0;
}

static void report(h3_dit_progress progress, void *opaque, const char *phase,
                   int completed, int total) {
    if (progress) progress(phase, completed, total, opaque);
}

void h3_dit_set_stop_flag(h3_dit *dit, const int *stop) {
    if (dit) dit->stop = stop;
}

static int stop_requested(const h3_dit *dit, int step, char *error,
                          size_t error_size) {
    if (!dit->stop || !*dit->stop) return 0;
    fail(error, error_size, "denoising cancelled before step %d", step);
    return 1;
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static h3_gpu_tensor *bf1(h3_dit *dit, const char *name, uint64_t width,
                          char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 1, shape,
                               error, error_size);
}

static h3_gpu_tensor *bf2(h3_dit *dit, const char *name, uint64_t rows,
                          uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 2, shape,
                               error, error_size);
}

static h3_gpu_tensor *f1(h3_dit *dit, const char *name, uint64_t width,
                         char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 1, shape,
                              error, error_size);
}

static h3_gpu_tensor *f2(h3_dit *dit, const char *name, uint64_t rows,
                         uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 2, shape,
                              error, error_size);
}

static int copy_layout(h3_dit *dit, const h3_layout *layout,
                       char *error, size_t error_size) {
    dit->layout = *layout;
    dit->layout.segments = NULL;
    dit->layout.positions = NULL;
    if (layout->segment_count) {
        dit->layout.segments = malloc(layout->segment_count *
                                      sizeof(*layout->segments));
        if (!dit->layout.segments) goto oom;
        memcpy(dit->layout.segments, layout->segments,
               layout->segment_count * sizeof(*layout->segments));
    }
    if (layout->seq_len) {
        dit->layout.positions = malloc(layout->seq_len *
                                       sizeof(*layout->positions));
        if (!dit->layout.positions) goto oom;
        memcpy(dit->layout.positions, layout->positions,
               layout->seq_len * sizeof(*layout->positions));
    }
    return 1;
oom:
    fail(error, error_size, "out of memory copying packed H3 layout");
    h3_layout_free(&dit->layout);
    return 0;
}

static int validate_layout(h3_dit *dit, const h3_text_embedding *text,
                           char *error, size_t error_size) {
    const h3_layout *layout = &dit->layout;
    if (!text || !text->values || text->width != TEXT_DIM || !text->tokens ||
        layout->signature[0] != (int)text->tokens ||
        !layout->segments || layout->segment_count < 3 ||
        layout->segments[0].kind != H3_SEG_TEXT ||
        layout->segments[layout->segment_count - 1].kind != H3_SEG_VIDEO ||
        layout->signature[1] < 1 || layout->signature[2] < 2 ||
        layout->signature[3] < 2 || layout->signature[4] < 1 ||
        layout->signature[2] % 2 || layout->signature[3] % 2 ||
        layout->seq_len > UINT32_MAX || text->tokens > UINT32_MAX ||
        layout->img_cond_rows > UINT32_MAX ||
        layout->audio_cond_rows > UINT32_MAX ||
        layout->audio_target_rows > UINT32_MAX ||
        layout->img_target_rows > UINT32_MAX) {
        fail(error, error_size,
             "DiT requires a valid contiguous H3 packed layout");
        return 0;
    }
    size_t cursor = 0, text_rows = 0, video_condition = 0;
    size_t audio_condition = 0, video_target = 0, audio_target = 0;
    unsigned target_video_segments = 0, target_audio_segments = 0;
    for (size_t index = 0; index < layout->segment_count; index++) {
        const h3_segment *segment = &layout->segments[index];
        if (segment->start != cursor || segment->stop < segment->start ||
            segment->stop > layout->seq_len) {
            fail(error, error_size, "DiT layout segments are not contiguous");
            return 0;
        }
        size_t rows = segment->stop - segment->start;
        switch (segment->kind) {
        case H3_SEG_TEXT: text_rows += rows; break;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE: video_condition += rows; break;
        case H3_SEG_REF_AUDIO: audio_condition += rows; break;
        case H3_SEG_AUDIO:
            audio_target += rows;
            target_audio_segments++;
            dit->audio_target_start = (uint32_t)segment->start;
            break;
        case H3_SEG_VIDEO:
            video_target += rows;
            target_video_segments++;
            dit->video_target_start = (uint32_t)segment->start;
            break;
        default:
            fail(error, error_size, "DiT layout contains an unknown segment");
            return 0;
        }
        cursor = segment->stop;
    }
    if (cursor != layout->seq_len || text_rows != text->tokens ||
        video_condition != layout->img_cond_rows ||
        audio_condition != layout->audio_cond_rows ||
        video_target != layout->img_target_rows ||
        audio_target != layout->audio_target_rows ||
        target_video_segments != 1 || target_audio_segments != 1 ||
        video_condition > UINT32_MAX - video_target ||
        audio_condition > UINT32_MAX - audio_target) {
        fail(error, error_size, "DiT layout row-source counts are inconsistent");
        return 0;
    }
    if (text->tags) {
        for (size_t index = 0; index < text->tokens; index++) {
            if (text->tags[index] >= H3_DIT_MODALITIES) {
                fail(error, error_size, "DiT text presentation has an invalid tag");
                return 0;
            }
        }
    }
    dit->latent_t = layout->signature[1];
    dit->latent_h = layout->signature[2];
    dit->latent_w = layout->signature[3];
    dit->audio_t = layout->signature[4];
    dit->text_rows = (uint32_t)text->tokens;
    dit->video_condition_rows = (uint32_t)video_condition;
    dit->audio_condition_rows = (uint32_t)audio_condition;
    dit->audio_rows = (uint32_t)layout->audio_target_rows;
    dit->video_rows = (uint32_t)layout->img_target_rows;
    dit->video_total_rows = (uint32_t)(video_condition + video_target);
    dit->audio_total_rows = (uint32_t)(audio_condition + audio_target);
    dit->sequence = (uint32_t)layout->seq_len;
    return 1;
}

static int configure_token_reduction(h3_dit *dit, int requested,
                                     char *error, size_t error_size) {
    const char *enabled = getenv("H3_TOKEN_REDUCTION");
    const char *sched_env = getenv("H3_TOKEN_REDUCTION_SCHEDULE");
    if (!requested &&
        (!enabled || !*enabled || !strcmp(enabled, "0")) &&
        (!sched_env || !*sched_env)) return 1;
    unsigned begin = 4, end = 30;
    const char *range = getenv("H3_TOKEN_REDUCTION_BLOCKS");
    if (range && *range) {
        char *middle = NULL;
        unsigned long parsed_begin = strtoul(range, &middle, 10);
        if (middle == range || *middle != ':') {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_BLOCKS must be BEGIN:END");
            return 0;
        }
        char *tail = NULL;
        unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
        if (tail == middle + 1 || *tail || parsed_begin >= parsed_end ||
            parsed_end > H3_DIT_BLOCKS) {
            fail(error, error_size,
                 "token-reduction block range must satisfy 0 <= BEGIN < END <= 50");
            return 0;
        }
        begin = (unsigned)parsed_begin;
        end = (unsigned)parsed_end;
    }
    /* Coarse structure is tolerant of a deeper reduced stack while the first
     * noisy samples form. Restore earlier once fine detail starts resolving. */
    unsigned early_steps = end < 40 ? 10 : 0;
    unsigned early_end = end < 40 ? 40 : end;
    const char *early = getenv("H3_TOKEN_REDUCTION_EARLY");
    if (early && *early) {
        if (!strcmp(early, "0")) {
            early_steps = 0;
            early_end = end;
        } else {
            char *middle = NULL;
            unsigned long parsed_steps = strtoul(early, &middle, 10);
            if (middle == early || *middle != ':') {
                fail(error, error_size,
                     "H3_TOKEN_REDUCTION_EARLY must be STEPS:END");
                return 0;
            }
            char *tail = NULL;
            unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
            if (tail == middle + 1 || *tail || !parsed_steps ||
                parsed_steps > 1000 || parsed_end <= end ||
                parsed_end > H3_DIT_BLOCKS) {
                fail(error, error_size,
                     "early token reduction requires STEPS > 0 and "
                     "base END < END <= 50");
                return 0;
            }
            early_steps = (unsigned)parsed_steps;
            early_end = (unsigned)parsed_end;
        }
    }
    float scale = 1.0f;
    const char *scale_text = getenv("H3_TOKEN_REDUCTION_SCALE");
    if (scale_text && *scale_text) {
        char *tail = NULL;
        scale = strtof(scale_text, &tail);
        if (tail == scale_text || *tail || !isfinite(scale) ||
            scale < 0.0f || scale > 2.0f) {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_SCALE must be in [0, 2]");
            return 0;
        }
    }
    uint32_t spatial_height = (uint32_t)dit->latent_h / 2;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint64_t reduced_video =
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * reduced_width;
    if (!spatial_height || !spatial_width ||
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * spatial_width !=
            dit->video_rows ||
        dit->video_target_start + dit->video_rows != dit->sequence ||
        reduced_video > UINT32_MAX ||
        reduced_video > UINT32_MAX - dit->video_target_start) {
        fail(error, error_size,
             "token reduction requires the target video to end the packed layout");
        return 0;
    }
    dit->token_reduction = 1;
    dit->token_reduction_begin = begin;
    dit->token_reduction_end = end;
    dit->token_reduction_early_steps = early_steps;
    dit->token_reduction_early_end = early_end;
    dit->token_reduction_scale = scale;
    /* Parse optional per-step TR schedule: "STEP:BEGIN:END,STEP:BEGIN:END,..." */
    dit->token_reduction_schedule_count = 0;
    if (sched_env && *sched_env) {
        char buf[256];
        strncpy(buf, sched_env, sizeof(buf) - 1);
        buf[sizeof(buf) - 1] = '\0';
        char *save = NULL;
        char *tok = strtok_r(buf, ",", &save);
        while (tok && dit->token_reduction_schedule_count < 16) {
            unsigned long s = strtoul(tok, &tok, 10);
            if (*tok != ':') goto sched_fail;
            tok++;
            unsigned long b = strtoul(tok, &tok, 10);
            if (*tok != ':') goto sched_fail;
            tok++;
            unsigned long e = strtoul(tok, NULL, 10);
            if (e > H3_DIT_BLOCKS || (b == 0 && e == 0)) {
                /* STEP:0:0 is a special "disable TR from this step" marker. */
            } else if (b >= e) goto sched_fail;
            dit->token_reduction_schedule[
                dit->token_reduction_schedule_count].step = (unsigned)s;
            dit->token_reduction_schedule[
                dit->token_reduction_schedule_count].begin = (unsigned)b;
            dit->token_reduction_schedule[
                dit->token_reduction_schedule_count].end = (unsigned)e;
            dit->token_reduction_schedule_count++;
            tok = strtok_r(NULL, ",", &save);
        }
        if (dit->token_reduction_schedule_count == 0) {
sched_fail:
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_SCHEDULE must be STEP:BEGIN:END,...");
            return 0;
        }
    }
    dit->reduced_video_rows = (uint32_t)reduced_video;
    dit->token_baseline_rows = dit->video_rows - dit->reduced_video_rows;
    dit->reduced_sequence = dit->video_target_start +
                            dit->reduced_video_rows;
    return 1;
}

static void token_pool_sources(const h3_dit *dit, uint32_t reduced_row,
                               uint32_t *first, uint32_t *second) {
    if (reduced_row < dit->video_target_start) {
        *first = reduced_row;
        *second = reduced_row;
        return;
    }
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = reduced_row - dit->video_target_start;
    uint32_t source = dit->video_target_start +
        (local / reduced_width) * spatial_width +
        (local % reduced_width) * 2;
    *first = source;
    *second = source + ((source - dit->video_target_start) % spatial_width + 1 <
                        spatial_width ? 1u : 0u);
}

static uint32_t token_reduced_parent(const h3_dit *dit, uint32_t full_row) {
    if (full_row < dit->video_target_start) return full_row;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = full_row - dit->video_target_start;
    return dit->video_target_start + (local / spatial_width) * reduced_width +
           (local % spatial_width) / 2;
}

typedef struct {
    h3_dit *dit;
    char name[160];
    uint64_t rows;
    uint64_t columns;
    h3_gpu_tensor **dst;
    char error[256];
    int ok;
} h3_dit_bf2_job;

static void *h3_dit_bf2_worker(void *arg) {
    h3_dit_bf2_job *job = (h3_dit_bf2_job *)arg;
    *job->dst = bf2(job->dit, job->name, job->rows, job->columns, job->error,
                    sizeof(job->error));
    job->ok = *job->dst != NULL;
    return NULL;
}

static int load_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
#undef LOAD1

    /* Parallel-load the four large BF16 matrices (qkv/out/fc1/fc2). */
    h3_dit_bf2_job jobs[4];
    memset(jobs, 0, sizeof(jobs));
    snprintf(jobs[0].name, sizeof(jobs[0].name), "%s%s", prefix,
             "attn.qkv_proj.weight");
    jobs[0].dit = dit;
    jobs[0].rows = INNER * 3;
    jobs[0].columns = HIDDEN;
    jobs[0].dst = &block->qkv;
    snprintf(jobs[1].name, sizeof(jobs[1].name), "%s%s", prefix,
             "attn.out_proj.weight");
    jobs[1].dit = dit;
    jobs[1].rows = HIDDEN;
    jobs[1].columns = INNER;
    jobs[1].dst = &block->out;
    snprintf(jobs[2].name, sizeof(jobs[2].name), "%s%s", prefix,
             "mlp.fc1.weight");
    jobs[2].dit = dit;
    jobs[2].rows = FFN * 2;
    jobs[2].columns = HIDDEN;
    jobs[2].dst = &block->fc1;
    snprintf(jobs[3].name, sizeof(jobs[3].name), "%s%s", prefix,
             "mlp.fc2.weight");
    jobs[3].dit = dit;
    jobs[3].rows = HIDDEN;
    jobs[3].columns = FFN;
    jobs[3].dst = &block->fc2;

    if (getenv("H3_DIT_LOAD_SERIAL")) {
        for (unsigned i = 0; i < 4; i++) {
            h3_dit_bf2_worker(&jobs[i]);
            if (!jobs[i].ok) {
                fail(error, error_size, "%s", jobs[i].error);
                return 0;
            }
        }
        return 1;
    }

    pthread_t threads[4];
    int started[4] = {0, 0, 0, 0};
    for (unsigned i = 0; i < 4; i++) {
        started[i] = pthread_create(&threads[i], NULL, h3_dit_bf2_worker,
                                    &jobs[i]) == 0;
        if (!started[i]) h3_dit_bf2_worker(&jobs[i]);
    }
    for (unsigned i = 0; i < 4; i++) {
        if (started[i]) pthread_join(threads[i], NULL);
        if (!jobs[i].ok) {
            fail(error, error_size, "%s", jobs[i].error);
            return 0;
        }
    }
    return 1;
}

static int fasth3_block(h3_gpu *gpu, const h3_dit_block *block,
                        const char *prefix, char *error, size_t error_size) {
    char name[160];
#define APPLY(field, suffix, rows, cols) do {                                  \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                     \
    if (!h3_fasth3_apply(gpu, block->field, name, (uint32_t)(rows),            \
                         (uint32_t)(cols), 0, error, error_size))              \
        return 0;                                                              \
} while (0)
    APPLY(qkv, "attn.qkv_proj.weight", INNER * 3, HIDDEN);
    APPLY(out, "attn.out_proj.weight", HIDDEN, INNER);
    APPLY(fc1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    APPLY(fc2, "mlp.fc2.weight", HIDDEN, FFN);
    APPLY(norm1, "norm1.weight", HIDDEN, 1);
    APPLY(norm2, "norm2.weight", HIDDEN, 1);
#undef APPLY
    return 1;
}

static int load_block_norms(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
#undef LOAD1
    return 1;
}

static void free_block(h3_dit_block *block) {
    free_tensor(&block->norm1);
    free_tensor(&block->norm2);
    free_tensor(&block->qkv);
    free_tensor(&block->qkv_int8);
    free_tensor(&block->qkv_scales);
    free_tensor(&block->q_norm);
    free_tensor(&block->k_norm);
    free_tensor(&block->out);
    free_tensor(&block->out_int8);
    free_tensor(&block->out_scales);
    free_tensor(&block->fc1);
    free_tensor(&block->fc2);
    free_tensor(&block->fc1_int8);
    free_tensor(&block->fc1_scales);
    free_tensor(&block->fc2_int8);
    free_tensor(&block->fc2_scales);
    free_tensor(&block->qkv_fp8);
    free_tensor(&block->out_fp8);
    free_tensor(&block->fc1_fp8);
    free_tensor(&block->fc2_fp8);
    free_tensor(&block->gate_compress);
    free_tensor(&block->gate_int8);
    free_tensor(&block->gate_scales);
}

static double stream_now(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int compare_stream_sources(const void *left, const void *right) {
    const h3_dit_stream_source *a = left;
    const h3_dit_stream_source *b = right;
    int path = strcmp(a->path, b->path);
    if (path) return path;
    if (a->file_offset < b->file_offset) return -1;
    return a->file_offset > b->file_offset;
}

static int prepare_stream_source(h3_dit *dit,
                                 h3_dit_stream_source *source,
                                 const char *name, uint64_t rows,
                                 uint64_t columns, unsigned field,
                                 char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, &header);
    if (!tensor) {
        fail(error, error_size, "required streaming weight is absent: %s",
             name);
        return 0;
    }
    if (!header || tensor->dtype != H3_DTYPE_BF16 || tensor->ndim != 2 ||
        tensor->shape[0] != rows || tensor->shape[1] != columns ||
        rows > SIZE_MAX / columns) {
        fail(error, error_size, "streaming weight has the wrong schema: %s",
             name);
        return 0;
    }
    source->path = header->path;
    source->file_offset = tensor->file_offset;
    source->elements = (size_t)(rows * columns);
    source->field = field;
    return 1;
}

static int prepare_stream_layer(h3_dit *dit, unsigned layer,
                                char *error, size_t error_size) {
    char name[160];
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
#define SOURCE(index, suffix, rows, columns, field) do {                        \
    snprintf(name, sizeof(name), "blocks.%u.%s", layer, suffix);              \
    if (!prepare_stream_source(dit, &stream->sources[index], name,             \
                               rows, columns, field, error, error_size))        \
        return 0;                                                               \
} while (0)
    SOURCE(0, "attn.qkv_proj.weight", INNER * 3, HIDDEN, STREAM_QKV);
    SOURCE(1, "attn.out_proj.weight", HIDDEN, INNER, STREAM_OUT);
    SOURCE(2, "mlp.fc1.weight", FFN * 2, HIDDEN, STREAM_FC1);
    SOURCE(3, "mlp.fc2.weight", HIDDEN, FFN, STREAM_FC2);
#undef SOURCE
    qsort(stream->sources, STREAM_MATRICES, sizeof(stream->sources[0]),
          compare_stream_sources);
    return 1;
}

/* Slot buffers are filled from disk on I/O threads and read only by kernels, so
 * they take the weight allocation and skip page-locking 30.8 GiB per run. */
static int allocate_stream_slot(h3_dit *dit, h3_dit_block *slot,
                                char *error, size_t error_size) {
    slot->qkv = h3_gpu_tensor_new_bf16_device(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    slot->out = h3_gpu_tensor_new_bf16_device(
        dit->gpu, (size_t)HIDDEN * INNER);
    slot->fc1 = h3_gpu_tensor_new_bf16_device(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    slot->fc2 = h3_gpu_tensor_new_bf16_device(
        dit->gpu, (size_t)HIDDEN * FFN);
    if (!slot->qkv || !slot->out || !slot->fc1 || !slot->fc2) {
        fail(error, error_size, "cannot allocate BF16 SSD layer slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static h3_gpu_tensor *stream_slot_target(h3_dit_block *slot,
                                         unsigned field) {
    if (field == STREAM_QKV) return slot->qkv;
    if (field == STREAM_OUT) return slot->out;
    if (field == STREAM_FC1) return slot->fc1;
    if (field == STREAM_FC2) return slot->fc2;
    return NULL;
}

typedef struct {
    h3_dit *dit;
    unsigned layer;
    unsigned slot;
    int ok;
    uint64_t bytes;
    double seconds;
    char error[512];
} h3_dit_stream_job;

static int read_stream_layer(h3_dit_stream_job *job) {
    h3_dit_stream_layer *layer = &job->dit->stream_layers[job->layer];
    h3_dit_block *slot = &job->dit->stream_slots[job->slot];
    double started = stream_now();
    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    for (unsigned index = 0; index < STREAM_MATRICES; index++) {
        const h3_dit_stream_source *source = &layer->sources[index];
        h3_gpu_tensor *target = stream_slot_target(slot, source->field);
        if (!target || !h3_gpu_tensor_stream_file_bf16(
                target, source->path, source->file_offset, source->elements,
                job->error, sizeof(job->error))) {
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error),
                         "invalid BF16 streaming destination");
            job->ok = 0;
            break;
        }
        job->bytes += (uint64_t)source->elements * sizeof(uint16_t);
    }
    job->seconds = stream_now() - started;
    return job->ok;
}

static void *read_stream_layer_thread(void *opaque) {
    read_stream_layer(opaque);
    return NULL;
}

/* The quantized weights are the DiT's resident footprint (13.4 GiB across 35
 * layers) and no host code ever looks at them: the quantize kernel writes them
 * and the GEMMs read them. Keeping them in device memory is what stops the
 * phase page-locking its whole working set. */
static int quantize_block_mlp(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->fc1_int8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    block->fc1_scales = h3_gpu_tensor_new_f32_device(dit->gpu, FFN * 2);
    block->fc2_int8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)HIDDEN * FFN);
    block->fc2_scales = h3_gpu_tensor_new_f32_device(dit->gpu, HIDDEN);
    int ok = block->fc1_int8 && block->fc1_scales &&
             block->fc2_int8 && block->fc2_scales &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc1_int8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc2_int8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT MLP weights: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int quantize_block_mlp_fp8(h3_dit *dit, h3_dit_block *block,
                                  char *error, size_t error_size) {
    block->fc1_fp8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    block->fc1_scales = h3_gpu_tensor_new_f32_device(dit->gpu, FFN * 2);
    block->fc2_fp8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)HIDDEN * FFN);
    block->fc2_scales = h3_gpu_tensor_new_f32_device(dit->gpu, HIDDEN);
    int ok = block->fc1_fp8 && block->fc1_scales &&
             block->fc2_fp8 && block->fc2_scales &&
             h3_gpu_quantize_weight_fp8(
                 dit->gpu, block->fc1_fp8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             h3_gpu_quantize_weight_fp8(
                 dit->gpu, block->fc2_fp8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT MLP weights to FP8: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int quantize_block_qkv_fp8(h3_dit *dit, h3_dit_block *block,
                                  char *error, size_t error_size) {
    block->qkv_fp8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    block->qkv_scales = h3_gpu_tensor_new_f32_device(dit->gpu, INNER * 3);
    int ok = block->qkv_fp8 && block->qkv_scales &&
             h3_gpu_quantize_weight_fp8(
                 dit->gpu, block->qkv_fp8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT QKV weight to FP8: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int quantize_block_attention_out_fp8(h3_dit *dit, h3_dit_block *block,
                                            char *error, size_t error_size) {
    block->out_fp8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)HIDDEN * INNER);
    block->out_scales = h3_gpu_tensor_new_f32_device(dit->gpu, HIDDEN);
    int ok = block->out_fp8 && block->out_scales &&
             h3_gpu_quantize_weight_fp8(
                 dit->gpu, block->out_fp8, block->out_scales, block->out,
                 HIDDEN, INNER);
    if (!ok) {
        fail(error, error_size,
             "cannot quantize DiT attention-output weight to FP8: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int quantize_block_qkv(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->qkv_int8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    block->qkv_scales = h3_gpu_tensor_new_f32_device(dit->gpu, INNER * 3);
    int ok = block->qkv_int8 && block->qkv_scales &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->qkv_int8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT QKV weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int quantize_block_attention_out(h3_dit *dit, h3_dit_block *block,
                                        char *error, size_t error_size) {
    block->out_int8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)HIDDEN * INNER);
    block->out_scales = h3_gpu_tensor_new_f32_device(dit->gpu, HIDDEN);
    int ok = block->out_int8 && block->out_scales &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->out_int8, block->out_scales, block->out,
                 HIDDEN, INNER);
    if (!ok) {
        fail(error, error_size,
             "cannot quantize DiT attention-output weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int quantize_block_gate(h3_dit *dit, h3_dit_block *block,
                               char *error, size_t error_size) {
    if (!block->gate_compress) return 1;
    block->gate_int8 = h3_gpu_tensor_new_i8_device(
        dit->gpu, (size_t)INNER * HIDDEN);
    block->gate_scales = h3_gpu_tensor_new_f32_device(dit->gpu, INNER);
    int ok = block->gate_int8 && block->gate_scales &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->gate_int8, block->gate_scales,
                 block->gate_compress, INNER, HIDDEN);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT VSA gate weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void free_block_quant_sources(h3_dit *dit, h3_dit_block *block) {
    if (dit->fp8_mlp && !dit->keep_bf16_mlp) {
        free_tensor(&block->fc1);
        free_tensor(&block->fc2);
    } else if (dit->int8_mlp && !dit->keep_bf16_mlp) {
        free_tensor(&block->fc1);
        free_tensor(&block->fc2);
    }
    if (dit->fp8_qkv && !dit->keep_bf16_qkv)
        free_tensor(&block->qkv);
    else if (dit->int8_qkv && !dit->keep_bf16_qkv)
        free_tensor(&block->qkv);
    if (dit->fp8_attention_out && !dit->keep_bf16_attention_out)
        free_tensor(&block->out);
    else if (dit->int8_attention_out && !dit->keep_bf16_attention_out)
        free_tensor(&block->out);
    if (block->gate_int8) free_tensor(&block->gate_compress);
}

/* Flush a deferred INT8 quantize batch: sync stream, then drop BF16 sources.
 * Batching lets CPU shard I/O overlap GPU quantize for prior blocks. */
/* H3_DISK_CACHE_DIT_INT8=1 adds the quantized core weights to the disk
 * cache: 385 MB per block instead of 770 MB of BF16 reads plus quantize,
 * with the same bits. 45 blocks are ~17 GiB, so raise H3_CACHE_MAX_GIB
 * (default 8) to ~24 or the LRU evicts them. Only the all-INT8 path with
 * no LoRA and no VSA qualifies. */
static int core_cache_enabled(const h3_dit *dit) {
    static int wanted = -1;
    if (wanted < 0) {
        const char *value = getenv("H3_DISK_CACHE_DIT_INT8");
        wanted = value && !strcmp(value, "1");
    }
    const char *lora = getenv("H3_FASTH3_LORA");
    return wanted && h3_disk_cache_enabled() && dit->int8_mlp &&
           dit->int8_qkv && dit->int8_attention_out && !dit->fp8_mlp &&
           !dit->fp8_qkv && !dit->fp8_attention_out && !dit->keep_bf16_mlp &&
           !dit->keep_bf16_qkv && !dit->keep_bf16_attention_out &&
           !dit->vsa && !dit->ssd_streaming &&
           !(lora && lora[0] && strcmp(lora, "0"));
}

static void core_cache_key(const h3_dit *dit, unsigned index,
                           h3_disk_key *key) {
    static const char *const sources[] = {
        "attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight",
        "mlp.fc2.weight"};
    h3_disk_key_init(key, "dit-int8");
    h3_disk_key_add(key, "block=%u", index);
    for (size_t source = 0; source < sizeof(sources) / sizeof(*sources);
         source++) {
        char name[160];
        const h3_st_header *header = NULL;
        snprintf(name, sizeof(name), "blocks.%u.%s", index, sources[source]);
        const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, &header);
        if (!tensor || !header) {
            key->failed = 1;
            return;
        }
        h3_disk_key_add(key, "tensor=%s@%" PRIu64 ":%d", name,
                        tensor->file_offset, (int)tensor->dtype);
        h3_disk_key_add_file(key, header->path);
    }
}

typedef struct {
    h3_gpu_tensor **tensor;
    size_t elements;
    int is_i8;
} core_cache_part;

static size_t core_cache_parts(h3_dit_block *block, core_cache_part *parts) {
    parts[0] = (core_cache_part){&block->qkv_int8, (size_t)INNER * 3 * HIDDEN, 1};
    parts[1] = (core_cache_part){&block->qkv_scales, INNER * 3, 0};
    parts[2] = (core_cache_part){&block->out_int8, (size_t)HIDDEN * INNER, 1};
    parts[3] = (core_cache_part){&block->out_scales, HIDDEN, 0};
    parts[4] = (core_cache_part){&block->fc1_int8, (size_t)FFN * 2 * HIDDEN, 1};
    parts[5] = (core_cache_part){&block->fc1_scales, FFN * 2, 0};
    parts[6] = (core_cache_part){&block->fc2_int8, (size_t)HIDDEN * FFN, 1};
    parts[7] = (core_cache_part){&block->fc2_scales, HIDDEN, 0};
    return 8;
}

static size_t core_part_bytes(const core_cache_part *part) {
    return part->elements * (part->is_i8 ? 1u : sizeof(float));
}

static int core_cache_load(h3_dit *dit, h3_dit_block *block, unsigned index) {
    h3_disk_key key = {0};
    core_cache_key(dit, index, &key);
    void *payload = NULL;
    size_t size = 0;
    int ok = h3_disk_cache_load(&key, &payload, &size);
    h3_disk_key_free(&key);
    if (!ok) return 0;
    core_cache_part parts[8];
    size_t count = core_cache_parts(block, parts), expected = 0;
    for (size_t part = 0; part < count; part++)
        expected += core_part_bytes(&parts[part]);
    ok = size == expected;
    const unsigned char *cursor = payload;
    for (size_t part = 0; ok && part < count; part++) {
        core_cache_part *p = &parts[part];
        *p->tensor = p->is_i8
            ? h3_gpu_tensor_new_i8_device(dit->gpu, p->elements)
            : h3_gpu_tensor_new_f32_device(dit->gpu, p->elements);
        ok = *p->tensor &&
             (p->is_i8 ? h3_gpu_tensor_write_i8(*p->tensor,
                                                (const int8_t *)cursor,
                                                p->elements)
                       : h3_gpu_tensor_write_f32(*p->tensor,
                                                 (const float *)cursor,
                                                 p->elements));
        cursor += core_part_bytes(p);
    }
    free(payload);
    if (!ok)
        for (size_t part = 0; part < count; part++)
            free_tensor(parts[part].tensor);
    return ok;
}

static void core_cache_store(h3_dit *dit, unsigned index) {
    h3_disk_key key = {0};
    core_cache_key(dit, index, &key);
    core_cache_part parts[8];
    size_t count = core_cache_parts(&dit->blocks[index], parts);
    void *buffers[8] = {0};
    const void *views[8];
    size_t sizes[8];
    int ok = !key.failed;
    for (size_t part = 0; ok && part < count; part++) {
        core_cache_part *p = &parts[part];
        sizes[part] = core_part_bytes(p);
        buffers[part] = malloc(sizes[part]);
        views[part] = buffers[part];
        ok = buffers[part] &&
             (p->is_i8 ? h3_gpu_tensor_read_i8(*p->tensor, buffers[part],
                                               p->elements)
                       : h3_gpu_tensor_read_f32(*p->tensor, buffers[part],
                                                p->elements));
    }
    if (ok) h3_disk_cache_store(&key, views, sizes, count);
    for (size_t part = 0; part < count; part++) free(buffers[part]);
    h3_disk_key_free(&key);
}

static int flush_dit_quant_batch(h3_dit *dit, unsigned *pending,
                                 unsigned *n_pending, int *quant_open,
                                 char *error, size_t error_size) {
    if (!*n_pending) return 1;
    if (*quant_open && !h3_gpu_submit(dit->gpu)) {
        fail(error, error_size, "cannot submit DiT quantize: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    *quant_open = 0;
    for (unsigned i = 0; i < *n_pending; i++) {
        if (core_cache_enabled(dit)) core_cache_store(dit, pending[i]);
        free_block_quant_sources(dit, &dit->blocks[pending[i]]);
    }
    *n_pending = 0;
    return 1;
}

static int run_refiner_block(h3_dit *dit, const h3_dit_block *weight,
                             h3_gpu_tensor *hidden, h3_gpu_tensor *norm,
                             h3_gpu_tensor *qkv, h3_gpu_tensor *query,
                             h3_gpu_tensor *key, h3_gpu_tensor *value,
                             h3_gpu_tensor *heads, h3_gpu_tensor *branch,
                             h3_gpu_tensor *fc1, h3_gpu_tensor *activated,
                             char *error, size_t error_size) {
    uint32_t rows = dit->text_rows;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm1, rows,
                             HIDDEN, 1e-5f), "refiner attention norm");
    OP(h3_gpu_linear_bf16(dit->gpu, qkv, norm, weight->qkv, NULL, rows,
                           HIDDEN, INNER * 3), "refiner QKV");
    OP(h3_gpu_grouped_qkv_rope_bf16(
                             dit->gpu, query, key, value, qkv, weight->q_norm,
                             weight->k_norm, weight->q_norm, weight->q_norm,
                             rows, HEADS, HEAD_DIM, 0, 1e-5f),
       "refiner QK norm");
    OP(h3_gpu_sdpa_bf16(dit->gpu, heads, query, key, value, rows, HEADS,
                         HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
       "refiner attention");
    OP(h3_gpu_linear_bf16(dit->gpu, branch, heads, weight->out, NULL, rows,
                           INNER, HIDDEN), "refiner attention output");
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner attention residual");
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm2, rows,
                             HIDDEN, 1e-5f), "refiner MLP norm");
    OP(h3_gpu_linear_bf16(dit->gpu, fc1, norm, weight->fc1, NULL, rows,
                           HIDDEN, FFN * 2), "refiner MLP input");
    OP(h3_gpu_swiglu_bf16(dit->gpu, activated, fc1, rows, FFN),
       "refiner SwiGLU");
    OP(h3_gpu_linear_bf16(dit->gpu, branch, activated, weight->fc2, NULL,
                           rows, FFN, HIDDEN), "refiner MLP output");
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner MLP residual");
#undef OP
    return 1;
}

static int refine_text(h3_dit *dit, const h3_text_embedding *text,
                       char *error, size_t error_size) {
    h3_gpu_tensor *source = h3_gpu_tensor_from_bf16(
        dit->gpu, text->values, text->tokens * TEXT_DIM);
    h3_gpu_tensor *condition_w = bf2(dit, "condition_proj.weight", HIDDEN,
                                     TEXT_DIM, error, error_size);
    h3_gpu_tensor *condition_b = bf1(dit, "condition_proj.bias", HIDDEN,
                                     error, error_size);
    h3_dit_block refiner[2];
    memset(refiner, 0, sizeof(refiner));
    h3_gpu_tensor *final_norm = NULL;
    h3_gpu_tensor *norm = NULL, *qkv = NULL, *query = NULL, *key = NULL;
    h3_gpu_tensor *value = NULL, *heads = NULL, *branch = NULL, *fc1 = NULL;
    h3_gpu_tensor *activated = NULL;
    int ok = source && condition_w && condition_b &&
        load_block(dit, &refiner[0], "token_refiner.blocks.0.",
                   error, error_size) &&
        load_block(dit, &refiner[1], "token_refiner.blocks.1.",
                   error, error_size);
    if (ok) final_norm = bf1(dit, "token_refiner.final_norm.weight", HIDDEN,
                             error, error_size);
    size_t rows = dit->text_rows;
    if (ok && final_norm) {
        dit->refined_text = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * HIDDEN);
        norm = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * HIDDEN);
        qkv = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * INNER * 3);
        query = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * INNER);
        key = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * INNER);
        value = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * INNER);
        heads = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * INNER);
        branch = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * HIDDEN);
        fc1 = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * FFN * 2);
        activated = h3_gpu_tensor_new_bf16_device(dit->gpu, rows * FFN);
        ok = dit->refined_text && norm && qkv && query && key && value &&
             heads && branch && fc1 && activated;
    }
    if (ok) {
        ok = h3_fasth3_apply(dit->gpu, condition_w, "condition_proj.weight",
                             HIDDEN, TEXT_DIM, 0, error, error_size) &&
             h3_fasth3_apply(dit->gpu, condition_b, "condition_proj.bias",
                             HIDDEN, 1, 0, error, error_size) &&
             h3_fasth3_apply(dit->gpu, final_norm,
                             "token_refiner.final_norm.weight", HIDDEN, 1, 0,
                             error, error_size) &&
             fasth3_block(dit->gpu, &refiner[0], "token_refiner.blocks.0.",
                          error, error_size) &&
             fasth3_block(dit->gpu, &refiner[1], "token_refiner.blocks.1.",
                          error, error_size);
    }
    if (!ok) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate token-refiner tensors: %s",
                 h3_gpu_error(dit->gpu));
        goto cleanup;
    }
    ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                "begin token refinement") &&
         gpu_op(dit, h3_gpu_linear_bf16(
             dit->gpu, dit->refined_text, source, condition_w, condition_b,
             dit->text_rows, TEXT_DIM, HIDDEN), error, error_size,
             "condition projection") &&
         run_refiner_block(dit, &refiner[0], dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size) &&
         run_refiner_block(dit, &refiner[1], dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size) &&
         gpu_op(dit, h3_gpu_rms_norm_bf16(
             dit->gpu, dit->refined_text, dit->refined_text, final_norm,
             dit->text_rows, HIDDEN, 1e-5f), error, error_size,
             "refiner final norm") &&
         gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                "submit token refinement");
cleanup:
    free_tensor(&source);
    free_tensor(&condition_w);
    free_tensor(&condition_b);
    free_block(&refiner[0]);
    free_block(&refiner[1]);
    free_tensor(&final_norm);
    free_tensor(&norm);
    free_tensor(&qkv);
    free_tensor(&query);
    free_tensor(&key);
    free_tensor(&value);
    free_tensor(&heads);
    free_tensor(&branch);
    free_tensor(&fc1);
    free_tensor(&activated);
    return ok;
}

static int prepare_rope(h3_dit *dit, char *error, size_t error_size) {
    h3_gpu_tensor *inverse_tensor = f1(dit, "rope.inv_freq", ROPE_FREQS,
                                       error, error_size);
    float inverse[ROPE_FREQS];
    if (!inverse_tensor ||
        !h3_gpu_tensor_read_f32(inverse_tensor, inverse, ROPE_FREQS)) {
        free_tensor(&inverse_tensor);
        if (!error || !*error) fail(error, error_size, "cannot read RoPE frequencies");
        return 0;
    }
    free_tensor(&inverse_tensor);
    float spatial_scale = dit->spatial_rope_scale;
    size_t count = (size_t)dit->sequence * ROPE_HALF;
    size_t reduced_count = dit->token_reduction ?
        (size_t)dit->reduced_sequence * ROPE_HALF : 0;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    float *reduced_cosines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_cosines)) : NULL;
    float *reduced_sines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_sines)) : NULL;
    if (!cosines || !sines ||
        (reduced_count && (!reduced_cosines || !reduced_sines))) {
        free(cosines);
        free(sines);
        free(reduced_cosines);
        free(reduced_sines);
        fail(error, error_size, "out of memory allocating DiT RoPE tables");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++) {
        float axes[] = {(float)dit->layout.positions[row].t,
                        (float)dit->layout.positions[row].h * spatial_scale,
                        (float)dit->layout.positions[row].w * spatial_scale};
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                cosines[index] = cosf(angle);
                sines[index] = sinf(angle);
            }
        }
    }
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        uint32_t first, second;
        token_pool_sources(dit, row, &first, &second);
        float axes[] = {
            (float)((dit->layout.positions[first].t +
                     dit->layout.positions[second].t) * 0.5),
            (float)((dit->layout.positions[first].h +
                     dit->layout.positions[second].h) * 0.5) * spatial_scale,
            (float)((dit->layout.positions[first].w +
                     dit->layout.positions[second].w) * 0.5) * spatial_scale
        };
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                reduced_cosines[index] = cosf(angle);
                reduced_sines[index] = sinf(angle);
            }
        }
    }
    h3_gpu_tensor *cos_f32 = h3_gpu_tensor_from_f32(dit->gpu, cosines, count);
    h3_gpu_tensor *sin_f32 = h3_gpu_tensor_from_f32(dit->gpu, sines, count);
    h3_gpu_tensor *reduced_cos_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_cosines, reduced_count) : NULL;
    h3_gpu_tensor *reduced_sin_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_sines, reduced_count) : NULL;
    free(cosines);
    free(sines);
    free(reduced_cosines);
    free(reduced_sines);
    dit->rope_cos = h3_gpu_tensor_new_bf16(dit->gpu, count);
    dit->rope_sin = h3_gpu_tensor_new_bf16(dit->gpu, count);
    if (reduced_count) {
        dit->reduced_rope_cos = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
        dit->reduced_rope_sin = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
    }
    int ok = cos_f32 && sin_f32 && dit->rope_cos && dit->rope_sin &&
        (!reduced_count || (reduced_cos_f32 && reduced_sin_f32 &&
                            dit->reduced_rope_cos &&
                            dit->reduced_rope_sin));
    if (ok) {
        ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                    "begin RoPE setup") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_cos, cos_f32, (uint32_t)count),
                 error, error_size, "RoPE cosine cast") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_sin, sin_f32, (uint32_t)count),
                 error, error_size, "RoPE sine cast");
        if (ok && reduced_count) {
            ok = gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_cos, reduced_cos_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE cosine cast") &&
                 gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_sin, reduced_sin_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE sine cast");
        }
        if (ok) ok =
             gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit RoPE setup");
    } else if (!error || !*error) {
        fail(error, error_size, "cannot allocate DiT RoPE buffers: %s",
             h3_gpu_error(dit->gpu));
    }
    free_tensor(&cos_f32);
    free_tensor(&sin_f32);
    free_tensor(&reduced_cos_f32);
    free_tensor(&reduced_sin_f32);
    return ok;
}

static int prepare_maps(h3_dit *dit, const h3_text_embedding *text,
                        char *error, size_t error_size) {
    int steps = h3_dit_schedule_steps(dit->schedule);
    dit->row_maps = calloc((size_t)steps, sizeof(*dit->row_maps));
    if (dit->token_reduction)
        dit->reduced_row_maps = calloc((size_t)steps,
                                       sizeof(*dit->reduced_row_maps));
    dit->final_audio_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_audio_maps));
    dit->final_video_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_video_maps));
    uint32_t *rows = malloc((size_t)dit->sequence * sizeof(*rows));
    uint32_t *reduced = dit->token_reduction ?
        malloc((size_t)dit->reduced_sequence * sizeof(*reduced)) : NULL;
    uint32_t *audio = malloc((size_t)dit->audio_rows * sizeof(*audio));
    uint32_t *video = malloc((size_t)dit->video_rows * sizeof(*video));
    if (!dit->row_maps || !dit->final_audio_maps || !dit->final_video_maps ||
        (dit->token_reduction && (!dit->reduced_row_maps || !reduced)) ||
        !rows || !audio || !video) {
        fail(error, error_size, "out of memory allocating modulation row maps");
        free(rows); free(reduced); free(audio); free(video);
        return 0;
    }
    for (int step = 0; step < steps; step++) {
        if (!h3_dit_schedule_row_map(dit->schedule, step, &dit->layout,
                                     text->tags, text->tokens, rows,
                                     dit->sequence)) {
            fail(error, error_size, "cannot construct modulation row map");
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
        if (dit->token_reduction) {
            for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
                uint32_t first, second;
                token_pool_sources(dit, row, &first, &second);
                (void)second;
                reduced[row] = rows[first];
            }
            dit->reduced_row_maps[step] = h3_gpu_tensor_from_u32(
                dit->gpu, reduced, dit->reduced_sequence);
        }
        uint32_t audio_row = h3_dit_schedule_audio_row(dit->schedule, step);
        uint32_t video_row = h3_dit_schedule_video_row(dit->schedule, step);
        for (uint32_t index = 0; index < dit->audio_rows; index++)
            audio[index] = audio_row;
        for (uint32_t index = 0; index < dit->video_rows; index++)
            video[index] = video_row;
        dit->row_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, rows, dit->sequence);
        dit->final_audio_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_rows);
        dit->final_video_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_rows);
        if (!dit->row_maps[step] ||
            (dit->token_reduction && !dit->reduced_row_maps[step]) ||
            !dit->final_audio_maps[step] ||
            !dit->final_video_maps[step]) {
            fail(error, error_size, "cannot allocate modulation row maps: %s",
                 h3_gpu_error(dit->gpu));
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
    }
    free(rows); free(reduced); free(audio); free(video);
    return 1;
}

static int prepare_projection_maps(h3_dit *dit, char *error,
                                   size_t error_size) {
    unsigned video_segments = 0, audio_segments = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        h3_segment_kind kind = dit->layout.segments[index].kind;
        if (kind == H3_SEG_COND || kind == H3_SEG_REF_IMAGE ||
            kind == H3_SEG_VIDEO)
            video_segments++;
        else if (kind != H3_SEG_TEXT)
            audio_segments++;
    }
    uint32_t *video = video_segments > 1 ?
        malloc((size_t)dit->video_total_rows * sizeof(*video)) : NULL;
    uint32_t *audio = audio_segments > 1 ?
        malloc((size_t)dit->audio_total_rows * sizeof(*audio)) : NULL;
    if ((video_segments > 1 && !video) || (audio_segments > 1 && !audio)) {
        free(video); free(audio);
        fail(error, error_size, "out of memory allocating projection maps");
        return 0;
    }
    size_t video_offset = 0, audio_offset = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        const h3_segment *segment = &dit->layout.segments[index];
        size_t rows = segment->stop - segment->start;
        if (segment->kind == H3_SEG_COND ||
            segment->kind == H3_SEG_REF_IMAGE ||
            segment->kind == H3_SEG_VIDEO) {
            for (size_t row = 0; video && row < rows; row++)
                video[video_offset + row] = (uint32_t)(segment->start + row);
            video_offset += rows;
        } else if (segment->kind != H3_SEG_TEXT) {
            for (size_t row = 0; audio && row < rows; row++)
                audio[audio_offset + row] = (uint32_t)(segment->start + row);
            audio_offset += rows;
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        free(video); free(audio);
        fail(error, error_size, "projection map rows are inconsistent");
        return 0;
    }
    if (video)
        dit->video_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_total_rows);
    if (audio)
        dit->audio_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_total_rows);
    free(video); free(audio);
    if ((video_segments > 1 && !dit->video_projection_map) ||
        (audio_segments > 1 && !dit->audio_projection_map)) {
        fail(error, error_size, "cannot allocate projection map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int prepare_token_reduction_maps(h3_dit *dit, char *error,
                                        size_t error_size) {
    if (!dit->token_reduction) return 1;
    size_t pair_count = (size_t)dit->reduced_sequence * 2;
    uint32_t *pairs = malloc(pair_count * sizeof(*pairs));
    uint32_t *baseline_indices = malloc(
        (size_t)dit->reduced_sequence * sizeof(*baseline_indices));
    uint32_t *parents = malloc((size_t)dit->sequence * sizeof(*parents));
    if (!pairs || !baseline_indices || !parents) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size,
             "out of memory allocating token-reduction maps");
        return 0;
    }
    uint32_t baseline_row = 0;
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        token_pool_sources(dit, row, &pairs[(size_t)row * 2],
                           &pairs[(size_t)row * 2 + 1]);
        baseline_indices[row] =
            row >= dit->video_target_start &&
            pairs[(size_t)row * 2] != pairs[(size_t)row * 2 + 1] ?
                baseline_row++ : UINT32_MAX;
    }
    if (baseline_row != dit->token_baseline_rows) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size, "token-reduction baseline map is inconsistent");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++)
        parents[row] = token_reduced_parent(dit, row);
    dit->token_pool_pairs = h3_gpu_tensor_from_u32(
        dit->gpu, pairs, pair_count);
    dit->token_baseline_indices = h3_gpu_tensor_from_u32(
        dit->gpu, baseline_indices, dit->reduced_sequence);
    dit->token_expand_parents = h3_gpu_tensor_from_u32(
        dit->gpu, parents, dit->sequence);
    free(pairs);
    free(baseline_indices);
    free(parents);
    if (!dit->token_pool_pairs || !dit->token_baseline_indices ||
        !dit->token_expand_parents) {
        fail(error, error_size,
             "cannot allocate token-reduction map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void configure_active_blocks(h3_dit *dit, unsigned active) {
    memset(dit->block_active, 1, sizeof(dit->block_active));
    dit->active_block_count = active;
    unsigned skipped = H3_DIT_BLOCKS - active;
    for (unsigned index = 0; index < skipped; index++) {
        unsigned block = ((2 * index + 1) * H3_DIT_BLOCKS) / (2 * skipped);
        if (block == 0) block = 1;
        if (block >= H3_DIT_BLOCKS - 1) block = H3_DIT_BLOCKS - 2;
        dit->block_active[block] = 0;
    }
}

static unsigned first_active_block(const h3_dit *dit) {
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static unsigned next_active_block(const h3_dit *dit, unsigned current) {
    for (unsigned block = current + 1; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static void configure_gate_ranked_blocks(h3_dit *dit) {
    const char *policy = getenv("H3_DIT_LAYER_POLICY");
    if ((policy && !strcmp(policy, "uniform")) ||
        dit->active_block_count == H3_DIT_BLOCKS) return;
    typedef struct { unsigned block; double score; } block_score;
    /* The first two and final blocks establish/close the residual stream.
     * Block 1 has a small gate but proved structurally essential in decoded
     * A/B renders, so magnitude ranking must not treat it as disposable. */
    block_score scores[H3_DIT_BLOCKS - 3];
    for (unsigned block = 2; block + 1 < H3_DIT_BLOCKS; block++) {
        double score = h3_dit_schedule_gate_score(dit->schedule, block);
        if (score < 0.0) return;
        scores[block - 2] = (block_score){block, score};
    }
    unsigned count = H3_DIT_BLOCKS - 3;
    for (unsigned left = 0; left < count; left++) {
        unsigned least = left;
        for (unsigned right = left + 1; right < count; right++)
            if (scores[right].score < scores[least].score) least = right;
        block_score temporary = scores[left];
        scores[left] = scores[least];
        scores[least] = temporary;
    }
    memset(dit->block_active, 1, sizeof(dit->block_active));
    unsigned skipped = H3_DIT_BLOCKS - dit->active_block_count;
    for (unsigned index = 0; index < skipped; index++)
        dit->block_active[scores[index].block] = 0;
    if (getenv("H3_PROFILE")) {
        fprintf(stderr, "h3: gate-ranked DiT skips");
        for (unsigned index = 0; index < skipped; index++)
            fprintf(stderr, " %u(%.4g)", scores[index].block,
                    scores[index].score);
        fputc('\n', stderr);
    }
}

/* There used to be a cross-block read-ahead thread here, on the theory that the
 * next block's weights could be read while the current one was quantized. It is
 * gone: once weight buffers moved to device memory the quantize batch fell from
 * 5.6s to 0.12s, so there is nothing left to hide a read behind, and the arms
 * measure identical (core stage 19.20s serial versus 19.23s pipelined over two
 * interleaved pairs at 16 pread streams). The read concurrency that does matter
 * is per tensor, inside h3_hip_pread_all. */
/* With a pinned arena every parked tensor is a slice of it; otherwise each
 * one is its own malloc. */
static int park_i8_tensor(h3_dit *dit, h3_gpu_tensor **tensor, int8_t **host,
                          size_t *count, size_t *arena_used, char *error,
                          size_t error_size, const char *what) {
    if (!*tensor) return 1;
    size_t elements = h3_gpu_tensor_elements(*tensor);
    int8_t *copy;
    if (dit->int8_host_arena) {
        copy = dit->int8_host_arena + *arena_used;
        *arena_used += elements;
    } else {
        copy = malloc(elements ? elements : 1);
    }
    if (!copy || !h3_gpu_tensor_read_i8(*tensor, copy, elements)) {
        if (!dit->int8_host_arena) free(copy);
        fail(error, error_size, "cannot park %s in host RAM", what);
        return 0;
    }
    *host = copy;
    *count = elements;
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
    return 1;
}

static int alloc_i8_slot(h3_dit *dit, h3_gpu_tensor **slot, size_t elements,
                         char *error, size_t error_size, const char *what) {
    if (!elements) return 1;
    *slot = h3_gpu_tensor_new_i8_device(dit->gpu, elements);
    if (*slot) return 1;
    fail(error, error_size, "cannot allocate INT8 device slot for %s: %s",
         what, h3_gpu_error(dit->gpu));
    return 0;
}

static size_t i8_elements(const h3_gpu_tensor *tensor) {
    return tensor ? h3_gpu_tensor_elements(tensor) : 0;
}

static int alloc_int8_slot(h3_dit *dit, h3_dit_block *slot, size_t qkv_n,
                           size_t out_n, size_t fc1_n, size_t fc2_n,
                           size_t gate_n, char *error, size_t error_size) {
    return alloc_i8_slot(dit, &slot->qkv_int8, qkv_n, error, error_size,
                         "QKV") &&
           alloc_i8_slot(dit, &slot->out_int8, out_n, error, error_size,
                         "attention out") &&
           alloc_i8_slot(dit, &slot->fc1_int8, fc1_n, error, error_size,
                         "FC1") &&
           alloc_i8_slot(dit, &slot->fc2_int8, fc2_n, error, error_size,
                         "FC2") &&
           alloc_i8_slot(dit, &slot->gate_int8, gate_n, error, error_size,
                         "VSA gate");
}

/* Move every resident INT8 linear off the device. The forward copies a block
 * into a device slot before running it. A pinned arena lets two slots
 * alternate on the copy queue; H3_INT8_HOST_OVERLAP=0, or a failed pinned
 * allocation, keeps the single synchronous slot. */
static int park_int8_weights(h3_dit *dit, char *error, size_t error_size) {
    if (!dit->int8_mlp && !dit->int8_qkv && !dit->int8_attention_out) {
        fail(error, error_size,
             "H3_INT8_HOST=1 needs the INT8 DiT (leave H3_INT8_MLP unset)");
        return 0;
    }
    size_t total = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (!dit->block_active[block]) continue;
        const h3_dit_block *weights = &dit->blocks[block];
        total += i8_elements(weights->qkv_int8) +
                 i8_elements(weights->out_int8) +
                 i8_elements(weights->fc1_int8) +
                 i8_elements(weights->fc2_int8) +
                 i8_elements(weights->gate_int8);
    }
    const char *overlap = getenv("H3_INT8_HOST_OVERLAP");
    if (!(overlap && !strcmp(overlap, "0")) && total) {
        dit->int8_host_arena = h3_gpu_host_pinned_alloc(total);
        for (int s = 0; s < 2 && dit->int8_host_arena; s++) {
            dit->int8_copied[s] = h3_gpu_event_new(dit->gpu);
            dit->int8_released[s] = h3_gpu_event_new(dit->gpu);
            if (!dit->int8_copied[s] || !dit->int8_released[s]) {
                h3_gpu_host_pinned_free(dit->int8_host_arena);
                dit->int8_host_arena = NULL;
            }
        }
    }
    dit->int8_host_pinned = dit->int8_host_arena != NULL;
    size_t parked = 0, arena_used = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (!dit->block_active[block]) continue;
        h3_dit_block *weights = &dit->blocks[block];
        h3_dit_int8_host *host = &dit->int8_host_blocks[block];
        if (!park_i8_tensor(dit, &weights->qkv_int8, &host->qkv, &host->qkv_n,
                            &arena_used, error, error_size, "QKV") ||
            !park_i8_tensor(dit, &weights->out_int8, &host->out, &host->out_n,
                            &arena_used, error, error_size, "attention out") ||
            !park_i8_tensor(dit, &weights->fc1_int8, &host->fc1, &host->fc1_n,
                            &arena_used, error, error_size, "FC1") ||
            !park_i8_tensor(dit, &weights->fc2_int8, &host->fc2, &host->fc2_n,
                            &arena_used, error, error_size, "FC2") ||
            !park_i8_tensor(dit, &weights->gate_int8, &host->gate,
                            &host->gate_n, &arena_used, error, error_size,
                            "VSA gate"))
            return 0;
        parked += host->qkv_n + host->out_n + host->fc1_n + host->fc2_n +
                  host->gate_n;
    }
    size_t qkv_n = 0, out_n = 0, fc1_n = 0, fc2_n = 0, gate_n = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        h3_dit_int8_host *host = &dit->int8_host_blocks[block];
        if (host->qkv_n > qkv_n) qkv_n = host->qkv_n;
        if (host->out_n > out_n) out_n = host->out_n;
        if (host->fc1_n > fc1_n) fc1_n = host->fc1_n;
        if (host->fc2_n > fc2_n) fc2_n = host->fc2_n;
        if (host->gate_n > gate_n) gate_n = host->gate_n;
    }
    if (!alloc_int8_slot(dit, &dit->int8_device_slot, qkv_n, out_n, fc1_n,
                         fc2_n, gate_n, error, error_size) ||
        (dit->int8_host_pinned &&
         !alloc_int8_slot(dit, &dit->int8_device_slot2, qkv_n, out_n, fc1_n,
                          fc2_n, gate_n, error, error_size)))
        return 0;
    dit->int8_slot_block[0] = dit->int8_slot_block[1] = -1;
    dit->int8_last_slot = 1;
    fprintf(stderr,
            "h3: INT8 DiT weights parked in host RAM, %.2f GiB "
            "(H3_INT8_HOST=1, %s)\n",
            (double)parked / (1024.0 * 1024.0 * 1024.0),
            dit->int8_host_pinned ? "pinned, 2 overlapped slots"
                                  : "1 synchronous slot");
    return 1;
}

static int upload_i8(h3_gpu_tensor *slot, const int8_t *host, size_t count,
                     unsigned block, const char *what, char *error,
                     size_t error_size) {
    if (!count) return 1;
    if (slot && h3_gpu_tensor_write_i8(slot, host, count)) return 1;
    fail(error, error_size, "cannot upload INT8 %s for block %u", what, block);
    return 0;
}

static h3_dit_block *int8_slot(h3_dit *dit, int slot) {
    return slot ? &dit->int8_device_slot2 : &dit->int8_device_slot;
}

static void view_int8_slot(const h3_dit *dit, unsigned block,
                           const h3_dit_block *slot, h3_dit_block *staged) {
    const h3_dit_int8_host *host = &dit->int8_host_blocks[block];
    *staged = dit->blocks[block];
    if (host->qkv_n) staged->qkv_int8 = slot->qkv_int8;
    if (host->out_n) staged->out_int8 = slot->out_int8;
    if (host->fc1_n) staged->fc1_int8 = slot->fc1_int8;
    if (host->fc2_n) staged->fc2_int8 = slot->fc2_int8;
    if (host->gate_n) staged->gate_int8 = slot->gate_int8;
}

static int copy_i8_async(h3_dit *dit, h3_gpu_tensor *slot,
                         const int8_t *host, size_t count, unsigned block,
                         const char *what, char *error, size_t error_size) {
    if (!count) return 1;
    if (slot && h3_gpu_copy_to_device_async(dit->gpu, slot, host, count))
        return 1;
    fail(error, error_size, "cannot queue INT8 %s copy for block %u: %s", what,
         block, h3_gpu_error(dit->gpu));
    return 0;
}

/* Copy queue: wait until the slot's previous block has run, fill the slot,
 * then mark it filled for the compute queue. */
static int queue_int8_block(h3_dit *dit, unsigned block, int slot_index,
                            char *error, size_t error_size) {
    h3_dit_int8_host *host = &dit->int8_host_blocks[block];
    h3_dit_block *slot = int8_slot(dit, slot_index);
    if (!h3_gpu_copy_wait(dit->gpu, dit->int8_released[slot_index])) {
        fail(error, error_size, "cannot order INT8 copy after block: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!copy_i8_async(dit, slot->qkv_int8, host->qkv, host->qkv_n, block,
                       "QKV", error, error_size) ||
        !copy_i8_async(dit, slot->out_int8, host->out, host->out_n, block,
                       "attention out", error, error_size) ||
        !copy_i8_async(dit, slot->fc1_int8, host->fc1, host->fc1_n, block,
                       "FC1", error, error_size) ||
        !copy_i8_async(dit, slot->fc2_int8, host->fc2, host->fc2_n, block,
                       "FC2", error, error_size) ||
        !copy_i8_async(dit, slot->gate_int8, host->gate, host->gate_n, block,
                       "VSA gate", error, error_size))
        return 0;
    if (!h3_gpu_record_copy(dit->gpu, dit->int8_copied[slot_index])) {
        fail(error, error_size, "cannot mark INT8 copy for block %u: %s", block,
             h3_gpu_error(dit->gpu));
        return 0;
    }
    dit->int8_slot_block[slot_index] = (int)block;
    return 1;
}

/* Called after a block's kernels are queued: release its slot and prefetch
 * the next active block (wrapping to the next step) into the other slot. */
static int finish_int8_host_block(h3_dit *dit, unsigned block, char *error,
                                  size_t error_size) {
    if (!dit->int8_host || !dit->int8_host_pinned) return 1;
    int used = dit->int8_last_slot;
    if (!h3_gpu_record_compute(dit->gpu, dit->int8_released[used])) {
        fail(error, error_size, "cannot release INT8 slot after block %u: %s",
             block, h3_gpu_error(dit->gpu));
        return 0;
    }
    unsigned next = next_active_block(dit, block);
    if (next == H3_DIT_BLOCKS) next = first_active_block(dit);
    int other = 1 - used;
    if (next == block || next == H3_DIT_BLOCKS ||
        dit->int8_slot_block[other] == (int)next)
        return 1;
    return queue_int8_block(dit, next, other, error, error_size);
}

static int stage_int8_host_block(h3_dit *dit, unsigned block,
                                 h3_dit_block *staged, char *error,
                                 size_t error_size) {
    if (dit->int8_host_pinned) {
        int slot_index = dit->int8_slot_block[0] == (int)block ? 0 :
                         dit->int8_slot_block[1] == (int)block ? 1 : -1;
        if (slot_index < 0) {
            slot_index = 1 - dit->int8_last_slot;
            if (!queue_int8_block(dit, block, slot_index, error, error_size))
                return 0;
        }
        if (!h3_gpu_compute_wait(dit->gpu, dit->int8_copied[slot_index])) {
            fail(error, error_size, "cannot wait for INT8 block %u: %s", block,
                 h3_gpu_error(dit->gpu));
            return 0;
        }
        dit->int8_last_slot = slot_index;
        view_int8_slot(dit, block, int8_slot(dit, slot_index), staged);
        dit->int8_slot_used = 1;
        return 1;
    }
    if (dit->int8_slot_used &&
        !gpu_op(dit, h3_gpu_continue(dit->gpu), error, error_size,
                "sync before INT8 host upload"))
        return 0;
    h3_dit_int8_host *host = &dit->int8_host_blocks[block];
    h3_dit_block *slot = &dit->int8_device_slot;
    if (!upload_i8(slot->qkv_int8, host->qkv, host->qkv_n, block, "QKV",
                   error, error_size) ||
        !upload_i8(slot->out_int8, host->out, host->out_n, block,
                   "attention out", error, error_size) ||
        !upload_i8(slot->fc1_int8, host->fc1, host->fc1_n, block, "FC1",
                   error, error_size) ||
        !upload_i8(slot->fc2_int8, host->fc2, host->fc2_n, block, "FC2",
                   error, error_size) ||
        !upload_i8(slot->gate_int8, host->gate, host->gate_n, block, "VSA gate",
                   error, error_size))
        return 0;
    view_int8_slot(dit, block, slot, staged);
    dit->int8_slot_used = 1;
    return 1;
}

static int load_core(h3_dit *dit, h3_dit_progress progress, void *opaque,
                     char *error, size_t error_size) {
    /* Default batch=4: ~4GB BF16 peak, overlaps I/O with prior quantize.
     * H3_DIT_QUANT_BATCH=1 restores per-block sync. Cap at 8 for RAM.
     * batch=8 raised peak RSS without cutting load wall — keep 4. */
    unsigned quant_batch = 4;
    const char *batch_env = getenv("H3_DIT_QUANT_BATCH");
    if (batch_env && *batch_env) {
        int parsed = atoi(batch_env);
        if (parsed >= 1 && parsed <= 8) quant_batch = (unsigned)parsed;
    }
    unsigned pending[8];
    unsigned n_pending = 0;
    int quant_open = 0;
    int stage_timing = getenv("H3_PROFILE") != NULL;
    double wait_io = 0.0, wait_quant = 0.0;
    unsigned cache_hits = 0;
    int use_cache = core_cache_enabled(dit);
    for (unsigned index = 0; index < H3_DIT_BLOCKS; index++) {
        if (!dit->block_active[index]) {
            report(progress, opaque, "load transformer core", (int)index + 1,
                   H3_DIT_BLOCKS);
            continue;
        }
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "blocks.%u.", index);
        if (use_cache) {
            double io_start = stage_timing ? stream_now() : 0.0;
            int hit = core_cache_load(dit, &dit->blocks[index], index);
            if (hit && !load_block_norms(dit, &dit->blocks[index], prefix,
                                         error, error_size))
                goto core_failed;
            if (stage_timing) wait_io += stream_now() - io_start;
            if (hit) {
                cache_hits++;
                report(progress, opaque, "load transformer core",
                       (int)index + 1, H3_DIT_BLOCKS);
                continue;
            }
        }
        if (dit->ssd_streaming) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size) ||
                !prepare_stream_layer(dit, index, error, error_size))
                return 0;
        } else {
            double io_start = stage_timing ? stream_now() : 0.0;
            if (!load_block(dit, &dit->blocks[index], prefix, error,
                            error_size) ||
                !fasth3_block(dit->gpu, &dit->blocks[index], prefix, error,
                              error_size))
                return 0;
            if (dit->vsa &&
                !h3_fasth3_load_gate(dit->gpu, index, INNER, HIDDEN,
                                     &dit->blocks[index].gate_compress,
                                     error, error_size))
                return 0;
            if (stage_timing) wait_io += stream_now() - io_start;
            int need_quant = dit->int8_mlp || dit->int8_qkv ||
                             dit->int8_attention_out ||
                             dit->fp8_mlp || dit->fp8_qkv ||
                             dit->fp8_attention_out;
            /* Flush the previous quant batch *after* this block's I/O so GPU
             * quantize overlaps the next shard reads. Free BF16 only after
             * stream sync (see flush_dit_quant_batch). */
            double quant_start = stage_timing ? stream_now() : 0.0;
            if (need_quant && n_pending >= quant_batch &&
                !flush_dit_quant_batch(dit, pending, &n_pending,
                                       &quant_open, error, error_size))
                goto core_failed;
            if (need_quant) {
                if (!quant_open) {
                    if (!h3_gpu_begin(dit->gpu)) {
                        fail(error, error_size,
                             "cannot begin DiT quantize: %s",
                             h3_gpu_error(dit->gpu));
                        goto core_failed;
                    }
                    quant_open = 1;
                }
                if (dit->int8_mlp &&
                    !quantize_block_mlp(dit, &dit->blocks[index],
                                        error, error_size)) goto core_failed;
                if (dit->int8_qkv &&
                    !quantize_block_qkv(dit, &dit->blocks[index],
                                        error, error_size)) goto core_failed;
                if (dit->int8_attention_out &&
                    !quantize_block_attention_out(
                        dit, &dit->blocks[index], error, error_size))
                    goto core_failed;
                if ((dit->int8_mlp || dit->int8_qkv ||
                     dit->int8_attention_out) &&
                    !quantize_block_gate(dit, &dit->blocks[index], error,
                                         error_size))
                    goto core_failed;
                if (dit->fp8_mlp &&
                    !quantize_block_mlp_fp8(dit, &dit->blocks[index],
                                            error, error_size))
                    goto core_failed;
                if (dit->fp8_qkv &&
                    !quantize_block_qkv_fp8(dit, &dit->blocks[index],
                                            error, error_size))
                    goto core_failed;
                if (dit->fp8_attention_out &&
                    !quantize_block_attention_out_fp8(
                        dit, &dit->blocks[index], error, error_size))
                    goto core_failed;
                pending[n_pending++] = index;
            }
            if (stage_timing) wait_quant += stream_now() - quant_start;
        }
        report(progress, opaque, "load transformer core", (int)index + 1,
               H3_DIT_BLOCKS);
    }
    if (!flush_dit_quant_batch(dit, pending, &n_pending, &quant_open,
                               error, error_size))
        goto core_failed;
    if (stage_timing)
        fprintf(stderr, "h3 profile: H3 DiT core split   block-io=%7.3fs "
                        "quantize=%7.3fs cached-blocks=%u\n", wait_io,
                wait_quant, cache_hits);
    if (dit->int8_host && !park_int8_weights(dit, error, error_size))
        goto core_failed;
    if (dit->ssd_streaming) {
        if (!allocate_stream_slot(dit, &dit->stream_slots[0],
                                  error, error_size) ||
            !allocate_stream_slot(dit, &dit->stream_slots[1],
                                  error, error_size)) return 0;
        unsigned first = first_active_block(dit);
        if (first == H3_DIT_BLOCKS) {
            fail(error, error_size, "SSD stream has no active DiT block");
            return 0;
        }
        h3_dit_stream_job job = {
            .dit = dit, .layer = first, .slot = 0
        };
        if (!read_stream_layer(&job)) {
            fail(error, error_size, "cannot prime DiT SSD stream: %s",
                 job.error);
            return 0;
        }
        dit->stream_ready_layer = first;
        dit->stream_ready_slot = 0;
        dit->stream_bytes += job.bytes;
        dit->stream_read_seconds += job.seconds;
    }
    dit->video_patch_w = f2(dit, "video_patch_proj.weight", HIDDEN,
                            VIDEO_PATCH, error, error_size);
    dit->video_patch_b = f1(dit, "video_patch_proj.bias", HIDDEN,
                            error, error_size);
    dit->audio_patch_w = f2(dit, "audio_patch_proj.weight", HIDDEN,
                            AUDIO_CHANNELS, error, error_size);
    dit->audio_patch_b = f1(dit, "audio_patch_proj.bias", HIDDEN,
                            error, error_size);
    dit->final_norm = bf1(dit, "final_layer.norm.weight", HIDDEN,
                          error, error_size);
    dit->final_video_w = f2(dit, "final_layer.video_out.weight", VIDEO_PATCH,
                            HIDDEN, error, error_size);
    dit->final_video_b = f1(dit, "final_layer.video_out.bias", VIDEO_PATCH,
                            error, error_size);
    dit->final_audio_w = f2(dit, "final_layer.audio_out.weight", AUDIO_CHANNELS,
                            HIDDEN, error, error_size);
    dit->final_audio_b = f1(dit, "final_layer.audio_out.bias", AUDIO_CHANNELS,
                            error, error_size);
    if (dit->video_patch_w && dit->video_patch_b && dit->audio_patch_w &&
        dit->audio_patch_b && dit->final_norm && dit->final_video_w &&
        dit->final_video_b && dit->final_audio_w && dit->final_audio_b &&
        (!h3_fasth3_apply(dit->gpu, dit->video_patch_w,
                          "video_patch_proj.weight", HIDDEN, VIDEO_PATCH, 1,
                          error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->video_patch_b, "video_patch_proj.bias",
                          HIDDEN, 1, 1, error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->audio_patch_w,
                          "audio_patch_proj.weight", HIDDEN, AUDIO_CHANNELS, 1,
                          error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->audio_patch_b, "audio_patch_proj.bias",
                          HIDDEN, 1, 1, error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->final_norm, "final_layer.norm.weight",
                          HIDDEN, 1, 0, error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->final_video_w,
                          "final_layer.video_out.weight", VIDEO_PATCH, HIDDEN, 1,
                          error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->final_video_b,
                          "final_layer.video_out.bias", VIDEO_PATCH, 1, 1,
                          error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->final_audio_w,
                          "final_layer.audio_out.weight", AUDIO_CHANNELS,
                          HIDDEN, 1, error, error_size) ||
         !h3_fasth3_apply(dit->gpu, dit->final_audio_b,
                          "final_layer.audio_out.bias", AUDIO_CHANNELS, 1, 1,
                          error, error_size)))
        return 0;
    if (dit->bf16_final && dit->final_video_w && dit->final_video_b &&
        dit->final_audio_w && dit->final_audio_b) {
        h3_gpu_tensor *source[4] = {
            dit->final_video_w, dit->final_video_b,
            dit->final_audio_w, dit->final_audio_b
        };
        size_t elements[4] = {
            (size_t)VIDEO_PATCH * HIDDEN, VIDEO_PATCH,
            (size_t)AUDIO_CHANNELS * HIDDEN, AUDIO_CHANNELS
        };
        h3_gpu_tensor *target[4] = {0};
        int ok = 1;
        for (unsigned index = 0; index < 4; index++) {
            target[index] = h3_gpu_tensor_new_bf16(dit->gpu,
                                                    elements[index]);
            if (!target[index]) ok = 0;
        }
        if (ok) ok = h3_gpu_begin(dit->gpu);
        for (unsigned index = 0; ok && index < 4; index++)
            ok = h3_gpu_cast_f32_to_bf16(dit->gpu, target[index],
                                         source[index],
                                         (uint32_t)elements[index]);
        if (ok) ok = h3_gpu_submit(dit->gpu);
        if (ok) {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(source[index]);
            dit->final_video_w = target[0];
            dit->final_video_b = target[1];
            dit->final_audio_w = target[2];
            dit->final_audio_b = target[3];
        } else {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(target[index]);
            fail(error, error_size, "cannot convert DiT final weights: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return dit->video_patch_w && dit->video_patch_b && dit->audio_patch_w &&
           dit->audio_patch_b && dit->final_norm && dit->final_video_w &&
           dit->final_video_b && dit->final_audio_w && dit->final_audio_b;
core_failed:
    return 0;
}

static int allocate_activations(h3_dit *dit, char *error, size_t error_size) {
    size_t sequence = dit->sequence;
    size_t audio = dit->audio_rows;
    size_t video = dit->video_rows;
    size_t audio_total = dit->audio_total_rows;
    size_t video_total = dit->video_total_rows;
    dit->activation_aliases = !getenv("H3_DISABLE_DIT_ACTIVATION_ALIAS");
    dit->fused_patch_projection =
        !getenv("H3_DISABLE_FUSED_PATCH_CAST") && !getenv("H3_SCALAR_PATCH");
    dit->fused_patch_pack = dit->fused_patch_projection &&
        !getenv("H3_DISABLE_FUSED_PATCH_PACK");
#define BF(field, elements) (dit->field = h3_gpu_tensor_new_bf16_device(dit->gpu, (elements)))
#define F32(field, elements) (dit->field = h3_gpu_tensor_new_f32(dit->gpu, (elements)))
    h3_gpu_tensor *all[] = {
        F32(video_input, video_total * VIDEO_PATCH),
        F32(audio_input, audio_total * AUDIO_CHANNELS),
        BF(hidden, sequence * HIDDEN),
        BF(mod_attention, sequence * HIDDEN),
        BF(qkv, sequence * INNER * 3),
        BF(query, sequence * INNER),
        BF(key, sequence * INNER),
        BF(value, sequence * INNER),
        BF(attention_output, sequence * HIDDEN),
        F32(final_audio_inverse, audio),
        F32(final_video_inverse, video),
        BF(audio_output_bf16, audio * AUDIO_CHANNELS),
        BF(video_output_bf16, video * VIDEO_PATCH)
    };
#undef BF
#undef F32
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            fail(error, error_size, "cannot allocate DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_pack) {
        dit->video_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected || !dit->audio_projected) {
            fail(error, error_size,
                 "cannot allocate packed patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_projection) {
        dit->video_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected_f32 || !dit->audio_projected_f32) {
            fail(error, error_size,
                 "cannot allocate separate patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->activation_aliases) {
        dit->attention_heads = dit->qkv;
        dit->mod_mlp = dit->qkv;
        dit->mlp_output = NULL;
    } else {
        dit->attention_heads = h3_gpu_tensor_new_bf16_device(
            dit->gpu, sequence * INNER);
        dit->mod_mlp = h3_gpu_tensor_new_bf16_device(
            dit->gpu, sequence * HIDDEN);
        dit->mlp_output = h3_gpu_tensor_new_bf16_device(
            dit->gpu, sequence * HIDDEN);
    }
    if (!dit->attention_heads || !dit->mod_mlp ||
        (!dit->activation_aliases && !dit->mlp_output)) {
        fail(error, error_size,
             "cannot allocate DiT activation buffers: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (dit->vsa) {
        dit->vsa_gate = h3_gpu_tensor_new_bf16_device(
            dit->gpu, sequence * INNER);
        if (!dit->vsa_gate) {
            fail(error, error_size, "cannot allocate VSA gate activation: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_input = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_input = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_input || !dit->final_video_input) {
            fail(error, error_size,
                 "cannot allocate separate final DiT slices: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final || getenv("H3_DISABLE_FUSED_FINAL_HEAD") ||
        getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_norm || !dit->final_video_norm) {
            fail(error, error_size,
                 "cannot allocate separate final DiT normalization: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final) {
        dit->final_audio_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio * HIDDEN);
        dit->final_video_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video * HIDDEN);
        dit->audio_output = h3_gpu_tensor_new_f32(
            dit->gpu, audio * AUDIO_CHANNELS);
        dit->video_output = h3_gpu_tensor_new_f32(
            dit->gpu, video * VIDEO_PATCH);
        if (!dit->final_audio_f32 || !dit->final_video_f32 ||
            !dit->audio_output || !dit->video_output) {
            fail(error, error_size,
                 "cannot allocate F32 DiT final activations: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_mlp) {
        dit->fc1 = h3_gpu_tensor_new_bf16_device(dit->gpu, sequence * FFN * 2);
    }
    if (!dit->fused_mlp || dit->nax_mlp || dit->int8_mlp || dit->fp8_mlp) {
        dit->activated = h3_gpu_tensor_new_bf16_device(dit->gpu, sequence * FFN);
        if ((!dit->fused_mlp && !dit->fc1) || !dit->activated) {
            fail(error, error_size,
                 "cannot allocate diagnostic DiT MLP tensors: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->int8_mlp || dit->int8_qkv || dit->int8_attention_out ||
        dit->fp8_mlp || dit->fp8_qkv || dit->fp8_attention_out) {
        size_t padded_sequence = (sequence + 127) & ~(size_t)127;
        dit->int8_activation = h3_gpu_tensor_new_i8_device(
            dit->gpu, padded_sequence * FFN);
        dit->int8_activation_scales = h3_gpu_tensor_new_f32_device(
            dit->gpu, padded_sequence * (FFN / 1024));
        if (!dit->int8_activation || !dit->int8_activation_scales) {
            fail(error, error_size,
                 "cannot allocate int8/fp8 DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
        if (dit->int8_attention_out) {
            size_t padded_sequence = (sequence + 127) & ~(size_t)127;
            dit->int8_attention_head_scales = h3_gpu_tensor_new_f32_device(
                dit->gpu, (size_t)sequence * HEADS);
            dit->int8_attention_row_scales = h3_gpu_tensor_new_f32_device(
                dit->gpu, padded_sequence);
            if (!dit->int8_attention_head_scales ||
                !dit->int8_attention_row_scales) {
                fail(error, error_size,
                     "cannot allocate int8 attention scales: %s",
                     h3_gpu_error(dit->gpu));
                return 0;
            }
        }
    }
#ifndef H3_HIP
    /* HIP allocates this only if fused FC1+SwiGLU is unavailable. */
    if (dit->int8_mlp || dit->fp8_mlp) {
        dit->int8_mlp_ws = h3_gpu_tensor_new_bf16_device(
            dit->gpu, (size_t)sequence * FFN * 2);
        if (!dit->int8_mlp_ws) {
            fail(error, error_size,
                 "cannot allocate int8 MLP workspace: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
#endif
    if (dit->int8_qkv || dit->fp8_qkv) {
        dit->int8_qkv_ws = h3_gpu_tensor_new_bf16_device(
            dit->gpu, (size_t)sequence * INNER * 3);
        if (!dit->int8_qkv_ws) {
            fail(error, error_size,
                 "cannot allocate int8 QKV workspace: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->int8_qkv || dit->int8_mlp || dit->int8_attention_out ||
        dit->fp8_qkv || dit->fp8_mlp || dit->fp8_attention_out) {
        dit->int8_adaln_ws = h3_gpu_tensor_new_bf16_device(
            dit->gpu, (size_t)sequence * HIDDEN);
        if (!dit->int8_adaln_ws) {
            fail(error, error_size,
                 "cannot allocate int8 AdaLN workspace: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->token_reduction) {
        size_t full_elements = sequence * HIDDEN;
        size_t qkv_capacity = sequence * INNER * 3;
        size_t qkv_used = (size_t)dit->reduced_sequence * INNER * 3;
        size_t baseline_elements =
            (size_t)dit->token_baseline_rows * HIDDEN;
        size_t attention_capacity = sequence * HIDDEN;
        size_t attention_used =
            (size_t)dit->reduced_sequence * HIDDEN;
        dit->token_original_in_qkv =
            qkv_used <= qkv_capacity &&
            full_elements <= qkv_capacity - qkv_used &&
            qkv_used <= UINT32_MAX &&
            full_elements <= UINT32_MAX - qkv_used;
        if (dit->token_original_in_qkv)
            dit->token_original_offset = qkv_used;
        else
            dit->token_original = h3_gpu_tensor_new_bf16(
                dit->gpu, full_elements);
        dit->token_baseline_offset = attention_used;
        if (attention_used > attention_capacity ||
            baseline_elements > attention_capacity - attention_used ||
            attention_used > UINT32_MAX ||
            baseline_elements > UINT32_MAX - attention_used ||
            (!dit->token_original_in_qkv && !dit->token_original)) {
            fail(error, error_size,
                 "cannot allocate token-reduction residual state: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->core_reuse_interval > 1) {
        dit->core_input = h3_gpu_tensor_new_bf16_device(
            dit->gpu, sequence * HIDDEN);
        dit->core_residual = h3_gpu_tensor_new_bf16_device(
            dit->gpu, sequence * HIDDEN);
        if (!dit->core_input || !dit->core_residual) {
            fail(error, error_size,
                 "cannot allocate DiT core residual cache: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->fbc) {
        size_t hidden_elements = sequence * HIDDEN;
        dit->fbc_anchor = h3_gpu_tensor_new_bf16_device(
            dit->gpu, hidden_elements);
        dit->fbc_residual = h3_gpu_tensor_new_bf16_device(
            dit->gpu, hidden_elements);
        dit->fbc_prev = h3_gpu_tensor_new_bf16_device(
            dit->gpu, hidden_elements);
        dit->fbc_tail = h3_gpu_tensor_new_bf16_device(
            dit->gpu, hidden_elements);
        dit->fbc_sq = h3_gpu_tensor_new_f32_device(dit->gpu, 2);
        if (!dit->fbc_anchor || !dit->fbc_residual || !dit->fbc_prev ||
            !dit->fbc_tail || !dit->fbc_sq) {
            fail(error, error_size,
                 "cannot allocate first-block cache: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return 1;
}

typedef struct {
    h3_dit_progress callback;
    void *opaque;
} schedule_progress;

static void schedule_report(int completed, int total, void *opaque) {
    schedule_progress *state = opaque;
    report(state->callback, state->opaque, "precompute AdaLN", completed, total);
}

static int configure_vsa(h3_dit *dit, char *error, size_t error_size) {
    const char *env = getenv("H3_VSA");
    const char *sol;
    const char *sparsity_text;
    uint32_t sum = 0;
    uint32_t token_h;
    uint32_t token_w;
    if (!env || !env[0] || !strcmp(env, "0")) return 1;
    dit->vsa = 1;
    dit->vsa_sparsity = 0.9f;
    sparsity_text = getenv("H3_VSA_SPARSITY");
    if (sparsity_text && *sparsity_text) {
        char *tail = NULL;
        float parsed = strtof(sparsity_text, &tail);
        if (tail == sparsity_text || *tail || parsed < 0.0f || parsed >= 1.0f) {
            fail(error, error_size, "H3_VSA_SPARSITY must be in [0, 1)");
            return 0;
        }
        dit->vsa_sparsity = parsed;
    }
    sol = getenv("H3_SOL_ATTN");
    if (dit->token_reduction || dit->fbc || dit->ssd_streaming ||
        dit->core_reuse_interval > 1 ||
        (sol && sol[0] && strcmp(sol, "0") != 0)) {
        fail(error, error_size,
             "VSA cannot be combined with token reduction, sol-attn, "
             "first-block cache, SSD streaming, or core reuse");
        return 0;
    }
    token_h = (uint32_t)dit->latent_h / 2u;
    token_w = (uint32_t)dit->latent_w / 2u;
    if (!token_h || !token_w ||
        (uint64_t)(uint32_t)dit->latent_t * token_h * token_w !=
            dit->video_rows ||
        dit->video_target_start + dit->video_rows != dit->sequence) {
        fail(error, error_size,
             "VSA requires the target video to end the packed layout");
        return 0;
    }
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        const h3_segment *segment = &dit->layout.segments[index];
        uint32_t rows;
        if (segment->kind == H3_SEG_VIDEO) continue;
        if (segment->kind == H3_SEG_REF_IMAGE) {
            fail(error, error_size, "VSA does not support a reference image");
            return 0;
        }
        if (dit->vsa_prefix_n >= 8u) {
            fail(error, error_size, "VSA prefix has too many segments");
            return 0;
        }
        rows = (uint32_t)(segment->stop - segment->start);
        dit->vsa_prefix[dit->vsa_prefix_n++] = rows;
        sum += rows;
    }
    if (sum != dit->video_target_start) {
        fail(error, error_size, "VSA prefix does not match the video start");
        return 0;
    }
    return 1;
}

static h3_dit *load_dit(const char *weight_directory,
                        const char *shader_source_path,
                        const h3_text_embedding *text,
                        const h3_layout *layout,
                        const h3_sigma_schedule *sigmas,
                        unsigned active_blocks,
                        unsigned core_reuse_interval,
                        int token_reduction,
                        int ssd_streaming,
                        float spatial_rope_scale,
                        int use_slower_bf16_mlp,
                        int use_slower_bf16_qkv,
                        int use_slower_bf16_attention_output,
                        int use_slower_row_major_attention_output,
                        int use_slower_unfused_int8_inputs,
                        int use_slower_unfused_qkv_rope,
                        int use_slower_scalar_qkv_rms,
                        int use_slower_uncached_int8_scales,
                        int use_slower_dynamic_fc1_k,
                        int use_slower_grouped_quantizer,
                        int use_int8_row_fc2,
                        const float *condition_video_rows,
                        size_t condition_video_elements,
                        const float *condition_audio_rows,
                        size_t condition_audio_elements,
                        h3_dit_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !layout || !sigmas ||
        (ssd_streaming != 0 && ssd_streaming != 1) ||
        !isfinite(spatial_rope_scale) || spatial_rope_scale <= 0.0f ||
        active_blocks < H3_DIT_BLOCKS / 2 ||
        active_blocks > H3_DIT_BLOCKS || core_reuse_interval < 1 ||
        core_reuse_interval > 6) {
        fail(error, error_size, "invalid DiT load arguments");
        return NULL;
    }
    h3_dit *dit = calloc(1, sizeof(*dit));
    if (!dit) {
        fail(error, error_size, "out of memory creating DiT model");
        return NULL;
    }
    dit->fused_mlp = getenv("H3_DISABLE_FUSED_MLP") == NULL;
    /* The released final heads are F32, but their inputs are already BF16.
     * Converting these small weights once selects the Iris-derived tiled
     * linear and eliminates two full-width casts plus the scalar F32 kernel.
     * Keep the old path available for close-reference diagnosis. */
    dit->bf16_final = getenv("H3_DIT_F32_FINAL") == NULL;
    dit->core_reuse_interval = core_reuse_interval;
    {
        const char *fbc_env = getenv("H3_FBC");
        dit->fbc = fbc_env && fbc_env[0] && strcmp(fbc_env, "0") != 0;
    }
    if (dit->fbc && (token_reduction || ssd_streaming ||
                     core_reuse_interval > 1)) {
        fail(error, error_size,
             "first-block cache cannot combine with token reduction, "
             "SSD streaming, or core reuse");
        goto failed;
    }
    dit->ssd_streaming = ssd_streaming;
    {
        const char *host_env = getenv("H3_INT8_HOST");
        dit->int8_host = host_env && host_env[0] && strcmp(host_env, "0") != 0;
    }
    if (dit->int8_host && dit->ssd_streaming) {
        fail(error, error_size,
             "H3_INT8_HOST cannot combine with SSD streaming");
        goto failed;
    }
    dit->spatial_rope_scale = spatial_rope_scale;
    configure_active_blocks(dit, active_blocks);
    if (!copy_layout(dit, layout, error, error_size) ||
        !validate_layout(dit, text, error, error_size) ||
        !configure_token_reduction(dit, token_reduction,
                                   error, error_size) ||
        !configure_vsa(dit, error, error_size)) goto failed;
    size_t wanted_video_condition =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio_condition =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video_condition ||
        condition_audio_elements != wanted_audio_condition ||
        (wanted_video_condition && !condition_video_rows) ||
        (wanted_audio_condition && !condition_audio_rows)) {
        fail(error, error_size,
             "condition row elements do not match the packed DiT layout");
        goto failed;
    }
    dit->sigmas = *sigmas;
    dit->weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!dit->weights) goto failed;
    dit->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!dit->gpu) goto failed;
    dit->nax_mlp = dit->fused_mlp && h3_gpu_has_nax_mlp(dit->gpu);
    dit->int8_mlp = !dit->ssd_streaming && dit->fused_mlp &&
                    !use_slower_bf16_mlp &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_qkv = !dit->ssd_streaming && !use_slower_bf16_qkv &&
                    dit->sequence >= 128 &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_attention_out = !dit->ssd_streaming &&
                              !use_slower_bf16_attention_output &&
                              dit->sequence >= 128 &&
                              h3_gpu_has_int8_mlp(dit->gpu);
    dit->use_slower_row_major_attention_output =
        use_slower_row_major_attention_output;
    dit->use_slower_unfused_int8_inputs =
        use_slower_unfused_int8_inputs;
    dit->use_slower_unfused_qkv_rope =
        use_slower_unfused_qkv_rope;
    dit->use_slower_scalar_qkv_rms = use_slower_scalar_qkv_rms;
    dit->use_slower_uncached_int8_scales =
        use_slower_uncached_int8_scales;
    dit->use_slower_dynamic_fc1_k = use_slower_dynamic_fc1_k;
    dit->keep_bf16_attention_out = dit->int8_attention_out &&
        (getenv("H3_INT8_KEEP_BF16_ATTENTION_OUT") ||
         getenv("H3_BENCH_INT8_ATTENTION_OUT_AB"));
    dit->keep_bf16_qkv = dit->int8_qkv &&
        (getenv("H3_INT8_KEEP_BF16_QKV") ||
         getenv("H3_BENCH_INT8_QKV_AB"));
    dit->use_slower_grouped_quantizer = use_slower_grouped_quantizer;
    dit->use_int8_row_fc2 = dit->int8_mlp && use_int8_row_fc2;
    dit->keep_bf16_mlp = dit->int8_mlp &&
        (getenv("H3_INT8_KEEP_BF16_MLP") ||
         getenv("H3_BENCH_INT8_MLP_AB") ||
         getenv("H3_INT8_MLP_STAGE"));
    /* FP8 supersedes INT8 on gfx942 (CDNA3). FP8 is the preferred quantized
     * path when H3_FP8_MLP=1 is set; INT8 remains the fallback for other ISAs. */
    dit->fp8_mlp = !dit->ssd_streaming && dit->fused_mlp &&
                    h3_gpu_has_fp8_mlp(dit->gpu);
    dit->fp8_qkv = 0; /* TODO: FP8 QKV needs fused norm+RoPE+GEMM path */
    dit->fp8_attention_out = !dit->ssd_streaming &&
                             dit->sequence >= 128 &&
                             h3_gpu_has_fp8_mlp(dit->gpu);
    /* When FP8 is active, disable INT8 for those same paths. */
    if (dit->fp8_mlp) dit->int8_mlp = 0;
    if (dit->fp8_qkv) dit->int8_qkv = 0;
    if (dit->fp8_attention_out) dit->int8_attention_out = 0;
    h3_gpu_profile_set_label(dit->gpu, "H3 DiT");
    int stage_timing = getenv("H3_PROFILE") != NULL;
    double stage = stream_now();
#define STAGE(name) do {                                                       \
    if (stage_timing) {                                                        \
        double mark = stream_now();                                        \
        h3_gpu_stats live_stats = {0};                                         \
        (void)h3_gpu_get_stats(dit->gpu, &live_stats);                         \
        fprintf(stderr, "h3 profile: H3 DiT load stage %-18s %7.3fs "         \
                "live=%7.3fGiB\n", (name), mark - stage,                       \
                (double)live_stats.live_bytes / 1073741824.0);                 \
        stage = mark;                                                          \
    }                                                                          \
} while (0)
    report(progress, progress_opaque, "refine text", 0, 1);
    if (!refine_text(dit, text, error, error_size)) goto failed;
    report(progress, progress_opaque, "refine text", 1, 1);
    STAGE("refine text");
    schedule_progress schedule_state = {progress, progress_opaque};
    dit->schedule = h3_dit_schedule_precompute(
        dit->weights, dit->gpu, sigmas, dit->video_condition_rows != 0,
        dit->audio_condition_rows != 0, schedule_report, &schedule_state,
        error, error_size);
    STAGE("AdaLN precompute");
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active,
                              H3_DIT_BLOCKS);
    }
    if (!dit->schedule || !prepare_rope(dit, error, error_size) ||
        !prepare_maps(dit, text, error, error_size) ||
        !prepare_projection_maps(dit, error, error_size) ||
        !prepare_token_reduction_maps(dit, error, error_size)) goto failed;
    STAGE("rope and maps");
    if (!load_core(dit, progress, progress_opaque, error, error_size)) goto failed;
    STAGE("transformer core");
    if (!allocate_activations(dit, error, error_size)) goto failed;
    STAGE("activations");
#undef STAGE
    if ((wanted_video_condition && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows,
             wanted_video_condition)) ||
        (wanted_audio_condition && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows,
             wanted_audio_condition))) {
        fail(error, error_size, "cannot write persistent DiT condition rows");
        goto failed;
    }
    h3_gpu_profile_mark(dit->gpu, "load");
    if (!h3_fasth3_finish(error, error_size)) goto failed;
    return dit;
failed:
    h3_dit_free(dit);
    return NULL;
}

h3_dit *h3_dit_load_t2va(const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    NULL, 0, NULL, 0, progress, progress_opaque,
                    error, error_size);
}

h3_dit *h3_dit_load_conditioned(
                         const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         const float *condition_video_rows,
                         size_t condition_video_elements,
                         const float *condition_audio_rows,
                         size_t condition_audio_elements,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    condition_video_rows, condition_video_elements,
                    condition_audio_rows, condition_audio_elements,
                    progress, progress_opaque, error, error_size);
}

static int enter_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_pool_bf16(
            dit->gpu, dit->attention_output, dit->hidden, 0,
            original, dit->token_original_offset, dit->attention_output,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_pool_pairs, dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN),
            error, error_size, "snapshot and pool video tokens")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int enter_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_pool_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            dit->hidden, 0, original, dit->token_original_offset,
            dit->attention_output, dit->token_baseline_offset,
            dit->token_baseline_indices, dit->token_pool_pairs,
            weight->norm1, modulation, dit->reduced_row_maps[step],
            dit->sequence, dit->reduced_sequence, dit->token_baseline_rows,
            HIDDEN, SLOTS, 0, 1, 1e-5f), error, error_size,
            "snapshot, pool, and apply attention AdaLN")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int leave_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_expand_delta_bf16(
            dit->gpu, dit->mod_attention, original,
            dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, dit->sequence,
            dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
            dit->video_target_start,
            dit->video_target_start,
            (uint32_t)(dit->latent_w / 2),
            dit->token_reduction_scale), error, error_size,
            "restore full video-token grid")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->mod_attention;
    dit->mod_attention = swap;
    dit->token_reduction_active = 0;
    return 1;
}

static int leave_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_expand_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            original, dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, weight->norm1, modulation,
            dit->row_maps[step], dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN, dit->video_target_start,
            dit->video_target_start,
            (uint32_t)(dit->latent_w / 2),
            dit->token_reduction_scale, SLOTS, 0, 1, 1e-5f),
            error, error_size, "restore tokens and apply attention AdaLN"))
        return 0;
    h3_gpu_tensor *reduced = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = reduced;
    dit->token_reduction_active = 0;
    return 1;
}

static int run_block(h3_dit *dit, unsigned index, int step,
                     h3_dit_block *weight,
                     int attention_adaln_ready,
                     int attention_input_quantized,
                     int fuse_next_attention, unsigned next_index,
                     int *next_attention_adaln_ready,
                     int *next_attention_input_quantized,
                     char *error, size_t error_size) {
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(dit->schedule,
                                                            index);
    h3_gpu_tensor *row_map = dit->token_reduction_active ?
        dit->reduced_row_maps[step] : dit->row_maps[step];
    h3_gpu_tensor *rope_cos = dit->token_reduction_active ?
        dit->reduced_rope_cos : dit->rope_cos;
    h3_gpu_tensor *rope_sin = dit->token_reduction_active ?
        dit->reduced_rope_sin : dit->rope_sin;
    uint32_t rows = dit->token_reduction_active ?
        dit->reduced_sequence : dit->sequence;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (!attention_adaln_ready)
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->mod_attention, dit->hidden,
            weight->norm1, modulation, row_map, rows, HIDDEN, SLOTS,
            0, 1, 1e-5f), "DiT attention AdaLN");
    if (dit->int8_qkv && !getenv("H3_DISABLE_INT8_QKV")) {
        OP(h3_gpu_grouped_qkv_linear_rope_int8(
            dit->gpu, dit->query, dit->key, dit->value,
            dit->int8_activation, dit->int8_activation_scales,
            dit->mod_attention, weight->qkv_int8, weight->qkv_scales,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin,
            rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f,
            attention_input_quantized,
            dit->use_slower_unfused_qkv_rope,
            dit->use_slower_scalar_qkv_rms,
            dit->use_slower_uncached_int8_scales,
            dit->int8_qkv_ws),
           "DiT int8 QKV projection/norm/RoPE");
    } else {
        OP(h3_gpu_grouped_qkv_linear_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            dit->mod_attention, weight->qkv, weight->q_norm, weight->k_norm,
            rope_cos, rope_sin, rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF,
            1e-5f), "DiT QKV projection/norm/RoPE");
    }
    int int8_attention_output = dit->int8_attention_out &&
        !getenv("H3_DISABLE_INT8_ATTENTION_OUT");
    int head_major_attention_output = int8_attention_output &&
        !dit->use_slower_row_major_attention_output &&
        !dit->use_slower_uncached_int8_scales &&
        !getenv("H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT");
    int int8_sdpa = head_major_attention_output &&
        dit->int8_attention_head_scales && dit->int8_attention_row_scales &&
        !getenv("H3_DISABLE_INT8_SDPA") &&
        getenv("H3_ENABLE_INT8_SDPA");
    int use_vsa = weight->gate_compress != NULL || weight->gate_int8 != NULL;
    if (use_vsa) {
        if (dit->token_reduction_active || !dit->vsa_gate) {
            fail(error, error_size, dit->token_reduction_active
                     ? "VSA cannot run with token reduction"
                     : "VSA gate activation is missing");
            return 0;
        }
        head_major_attention_output = 0;
        int8_sdpa = 0;
        if (weight->gate_int8 && dit->int8_qkv &&
            !getenv("H3_DISABLE_INT8_QKV")) {
            /* QKV just quantized mod_attention into the shared int8 buffer. */
            OP(h3_gpu_linear_int8_prequant(
                   dit->gpu, dit->vsa_gate, dit->int8_activation,
                   dit->int8_activation_scales, weight->gate_int8,
                   weight->gate_scales, rows, HIDDEN, INNER),
               "DiT VSA gate");
        } else if (weight->gate_int8) {
            OP(h3_gpu_linear_int8_bf16(
                   dit->gpu, dit->vsa_gate, dit->int8_activation,
                   dit->int8_activation_scales, dit->mod_attention,
                   weight->gate_int8, weight->gate_scales, rows, HIDDEN,
                   INNER, dit->use_slower_uncached_int8_scales),
               "DiT VSA gate");
        } else {
            OP(h3_gpu_linear_bf16(dit->gpu, dit->vsa_gate, dit->mod_attention,
                                  weight->gate_compress, NULL, rows, HIDDEN,
                                  INNER),
               "DiT VSA gate");
        }
#ifdef H3_HIP
        OP(h3_gpu_vsa_bf16(
               dit->gpu, dit->attention_heads, dit->query, dit->key,
               dit->value, dit->vsa_gate, rows, HEADS, HEAD_DIM,
               1.0f / sqrtf((float)HEAD_DIM), 0, (uint32_t)dit->latent_t,
               (uint32_t)dit->latent_h / 2u, (uint32_t)dit->latent_w / 2u,
               dit->vsa_prefix, dit->vsa_prefix_n, dit->vsa_sparsity),
           "DiT VSA");
#else
        fail(error, error_size, "VSA requires the HIP backend");
        return 0;
#endif
    }
    if (!use_vsa && getenv("H3_SOL_ATTN") &&
        strcmp(getenv("H3_SOL_ATTN"), "0") != 0) {
        unsigned begin = 4, end = 40;
        const char *range = getenv("H3_SOL_ATTN_BLOCKS");
        if (range && *range) {
            char *middle = NULL;
            unsigned long parsed_begin = strtoul(range, &middle, 10);
            if (middle && *middle == ':') {
                unsigned long parsed_end = strtoul(middle + 1, NULL, 10);
                if (parsed_end > parsed_begin && parsed_end <= 50)
                    begin = (unsigned)parsed_begin, end = (unsigned)parsed_end;
            }
        }
        int tail = 0;
        const char *tail_env = getenv("H3_SOL_ATTN_DENSE_TAIL");
        if (tail_env && *tail_env) {
            unsigned long parsed_tail = strtoul(tail_env, NULL, 10);
            if (parsed_tail <= 64ul) tail = (int)parsed_tail;
        }
        int step_sparse = step < dit->sigmas.steps - tail;
        int prefix = (int)((dit->video_target_start + 63u) / 64u);
        h3_gpu_sol_attn_configure(
            dit->gpu, index >= begin && index < end && step_sparse, prefix,
            (int)dit->video_target_start);
    }
    if (use_vsa) {
        /* Sparse attention already wrote row-major heads. */
    } else if (int8_sdpa) {
        OP(h3_gpu_sdpa_bf16_head_major_output_int8(
            dit->gpu, dit->int8_activation, dit->int8_attention_head_scales,
            dit->int8_attention_row_scales,
            dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT int8 SDPA + scale reduction");
    } else if (head_major_attention_output) {
        OP(h3_gpu_sdpa_bf16_head_major_output(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT head-major full attention");
    } else {
        OP(h3_gpu_sdpa_bf16(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT full attention");
    }
    if (int8_attention_output) {
        if (int8_sdpa) {
            OP(h3_gpu_linear_int8_prequant(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_attention_row_scales,
                weight->out_int8, weight->out_scales, rows, HEADS * HEAD_DIM,
                HIDDEN), "DiT int8 SDPA prequant attention output");
        } else if (head_major_attention_output) {
            OP(h3_gpu_linear_int8_head_major_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, HEADS, HEAD_DIM,
                HIDDEN), "DiT head-major int8 attention output");
        } else {
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, INNER, HIDDEN,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 attention output");
        }
    } else if (dit->fp8_attention_out && !getenv("H3_DISABLE_FP8_ATTENTION_OUT")) {
        OP(h3_gpu_linear_fp8_bf16(
            dit->gpu, dit->attention_output, dit->int8_activation,
            dit->int8_activation_scales, dit->attention_heads,
            weight->out_fp8, weight->out_scales, rows, INNER, HIDDEN),
           "DiT fp8 attention output");
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->attention_output,
            dit->attention_heads, weight->out, NULL, rows, INNER, HIDDEN),
           "DiT attention output");
    }
    int fused_int8_mlp_input = (dit->int8_mlp || dit->fp8_mlp) &&
        !dit->use_slower_unfused_int8_inputs &&
        !getenv("H3_DISABLE_FUSED_INT8_MLP_INPUT") &&
        !getenv("H3_INT8_MLP_STAGE");
    if (fused_int8_mlp_input) {
        uint32_t padded_rows = (rows + 127u) & ~127u;
        if (dit->fp8_mlp) {
            OP(h3_gpu_gate_adaln_quantize_fp8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden,
                dit->attention_output, weight->norm2, modulation, modulation,
                row_map, rows, padded_rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f,
                dit->int8_adaln_ws),
               "DiT fused attention gate, MLP AdaLN and fp8 quantization");
        } else {
            OP(h3_gpu_gate_adaln_quantize_int8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden,
                dit->attention_output, weight->norm2, modulation, modulation,
                row_map, rows, padded_rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f,
                dit->int8_adaln_ws),
               "DiT fused attention gate, MLP AdaLN and int8 quantization");
        }
    } else if (!getenv("H3_DISABLE_FUSED_GATE_ADALN")) {
        OP(h3_gpu_gate_adaln_bf16(
            dit->gpu, dit->hidden, dit->mod_mlp, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map,
            rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate and MLP AdaLN");
    } else {
        OP(h3_gpu_gate_bf16(dit->gpu, dit->hidden, dit->hidden,
            dit->attention_output, modulation, row_map, rows, HIDDEN,
            SLOTS, 2), "DiT attention gate");
        OP(h3_gpu_adaln_bf16(
            dit->gpu, dit->mod_mlp, dit->hidden, weight->norm2,
            modulation, row_map, rows, HIDDEN, SLOTS, 3, 4, 1e-5f),
           "DiT MLP AdaLN");
    }
    h3_gpu_tensor *mlp_output = dit->activation_aliases ?
        dit->attention_output : dit->mlp_output;
    if (dit->int8_mlp &&
        (!getenv("H3_DISABLE_INT8_MLP") ||
         !weight->fc1 || !weight->fc2)) {
        OP(h3_gpu_mlp_int8_bf16(
            dit->gpu, mlp_output, dit->activated, dit->int8_activation,
            dit->int8_activation_scales, dit->mod_mlp,
            weight->fc1_int8, weight->fc1_scales,
            weight->fc2_int8, weight->fc2_scales,
            weight->fc1, weight->fc2,
            rows, HIDDEN, FFN, HIDDEN,
            dit->use_slower_grouped_quantizer,
            dit->use_slower_dynamic_fc1_k, dit->use_int8_row_fc2,
            fused_int8_mlp_input, dit->int8_mlp_ws),
           "DiT int8 fused MLP");
    } else if (dit->fp8_mlp && !getenv("H3_DISABLE_FP8_MLP")) {
        OP(h3_gpu_mlp_fp8_bf16(
            dit->gpu, mlp_output, dit->activated, dit->int8_activation,
            dit->int8_activation_scales, dit->mod_mlp,
            weight->fc1_fp8, weight->fc1_scales,
            weight->fc2_fp8, weight->fc2_scales,
            rows, HIDDEN, FFN, HIDDEN,
            fused_int8_mlp_input, NULL),
           "DiT fp8 fused MLP");
    } else if (dit->nax_mlp && !getenv("H3_DISABLE_NAX_MLP")) {
        OP(h3_gpu_mlp_nax_bf16(dit->gpu, mlp_output, dit->activated,
            dit->mod_mlp, weight->fc1, weight->fc2, rows, HIDDEN, FFN,
            HIDDEN), "DiT NAX fused MLP");
    } else if (dit->fused_mlp) {
        OP(h3_gpu_mlp_bf16(dit->gpu, mlp_output, dit->mod_mlp,
            weight->fc1, weight->fc2, rows, HIDDEN, FFN, HIDDEN),
           "DiT fused MLP");
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->fc1, dit->mod_mlp, weight->fc1,
            NULL, rows, HIDDEN, FFN * 2), "DiT MLP input");
        OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, rows, FFN),
           "DiT SwiGLU");
        OP(h3_gpu_linear_bf16(dit->gpu, mlp_output, dit->activated,
            weight->fc2, NULL, rows, FFN, HIDDEN), "DiT MLP output");
    }
    if (fuse_next_attention) {
        h3_dit_block *next_weight = &dit->blocks[next_index];
        const h3_gpu_tensor *next_modulation = h3_dit_schedule_block(
            dit->schedule, next_index);
        int fuse_int8_qkv_input = (dit->int8_qkv || dit->fp8_qkv) &&
            !dit->use_slower_unfused_int8_inputs &&
            !getenv("H3_DISABLE_INT8_QKV") &&
            !getenv("H3_DISABLE_FUSED_INT8_QKV_INPUT");
        if (fuse_int8_qkv_input) {
            uint32_t padded_rows = (rows + 127u) & ~127u;
            OP(h3_gpu_gate_adaln_quantize_int8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden, mlp_output,
                next_weight->norm1, modulation, next_modulation, row_map,
                rows, padded_rows, HIDDEN, SLOTS, 5, 0, 1, 1e-5f,
                dit->int8_adaln_ws),
               "DiT fused MLP gate, next attention AdaLN and int8 quantization");
            *next_attention_input_quantized = 1;
        } else {
            OP(h3_gpu_gate_adaln_bf16(
                dit->gpu, dit->hidden, dit->mod_attention, dit->hidden,
                mlp_output, next_weight->norm1, modulation,
                next_modulation, row_map, rows, HIDDEN, SLOTS, 5, 0, 1,
                1e-5f), "DiT fused MLP gate and next attention AdaLN");
            *next_attention_input_quantized = 0;
        }
        *next_attention_adaln_ready = 1;
    } else {
        OP(h3_gpu_gate_bf16(
            dit->gpu, dit->hidden, dit->hidden, mlp_output,
            modulation, row_map, rows, HIDDEN, SLOTS, 5), "DiT MLP gate");
    }
#undef OP
    return 1;
}

static int fbc_env_int(const char *name, int fallback, int lo, int hi) {
    const char *text = getenv(name);
    char *end = NULL;
    long value;
    if (!text || !*text) return fallback;
    value = strtol(text, &end, 10);
    if (end == text || *end || value < lo || value > hi) return fallback;
    return (int)value;
}

static float fbc_rel_threshold(void) {
    const char *text = getenv("H3_FBC_REL");
    char *end = NULL;
    float value;
    if (!text || !*text) return 0.15f;
    value = strtof(text, &end);
    if (end == text || *end || !isfinite(value) || value < 0.f) return 0.15f;
    return value;
}

/* Compare this step's first-block residual with the previous step. A skip
 * adds the cached tail; a full step clears the accumulator so small deltas
 * still force a recompute once they add up. */
static int fbc_decide(h3_dit *dit, int step, uint32_t hidden_elements,
                      int *skip, char *error, size_t error_size) {
    int steps = h3_dit_schedule_steps(dit->schedule);
    int head = fbc_env_int("H3_FBC_HEAD", 2, 0, steps);
    int tail = fbc_env_int("H3_FBC_TAIL", 2, 0, steps);
    float threshold = fbc_rel_threshold();
    int forced = step < head || step >= steps - tail;
    float rel = 0.f;
    float shown;
    *skip = 0;
    if (!gpu_op(dit, h3_gpu_sub_bf16(dit->gpu, dit->fbc_residual, dit->hidden,
                                     dit->fbc_anchor, hidden_elements),
                error, error_size, "fbc block residual"))
        return 0;
    if (dit->fbc_prev_ready) {
        float acc[2];
        if (!gpu_op(dit, h3_gpu_bf16_sqdist(
                        dit->gpu, dit->fbc_residual, dit->fbc_prev, dit->fbc_sq,
                        hidden_elements),
                    error, error_size, "fbc residual distance") ||
            !gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "fbc residual sync"))
            return 0;
        if (!h3_gpu_tensor_read_f32(dit->fbc_sq, acc, 2)) {
            fail(error, error_size, "cannot read first-block cache distance");
            return 0;
        }
        if (!gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                    "fbc resume"))
            return 0;
        rel = acc[1] < 1e-12f ? 1e9f : sqrtf(acc[0] / acc[1]);
        dit->fbc_accum += rel;
    }
    shown = dit->fbc_accum;
    if (!gpu_op(dit, h3_gpu_copy_bf16(dit->gpu, dit->fbc_prev, 0,
                                      dit->fbc_residual, 0, hidden_elements),
                error, error_size, "fbc save block residual"))
        return 0;
    dit->fbc_prev_ready = 1;
    if (dit->fbc_tail_ready && !forced && shown < threshold) {
        dit->fbc_skip_count++;
        *skip = 1;
        fprintf(stderr, "h3: fbc step %d/%d rel %.4f accum %.4f skip\n",
                step + 1, steps, rel, shown);
    } else {
        dit->fbc_accum = 0.f;
        dit->fbc_full_count++;
        fprintf(stderr, "h3: fbc step %d/%d rel %.4f accum %.4f full%s\n",
                step + 1, steps, rel, shown, forced ? " forced" : "");
    }
    if (step + 1 == steps)
        fprintf(stderr,
                "h3: fbc full %u skip %u rel<%.3f head %d tail %d\n",
                dit->fbc_full_count, dit->fbc_skip_count, threshold,
                head, tail);
    return 1;
}

static int encode_forward(h3_dit *dit, int step, int begin, int submit,
                          int disable_command_split, char *error,
                          size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (begin) OP(h3_gpu_begin(dit->gpu), "begin DiT forward");
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (dit->fused_patch_pack) {
        if (dit->video_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->video_input, dit->video_patch_w,
                dit->video_patch_b, dit->video_projection_map, dit->sequence,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "project mapped video sources");
        if (dit->audio_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->audio_input, dit->audio_patch_w,
                dit->audio_patch_b, dit->audio_projection_map, dit->sequence,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "project mapped audio sources");
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                if (!dit->video_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->video_input,
                        video_offset * VIDEO_PATCH, dit->video_patch_w,
                        dit->video_patch_b, (uint32_t)segment_rows,
                        VIDEO_PATCH, HIDDEN), "project packed video source");
                video_offset += segment_rows;
            } else {
                if (!dit->audio_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->audio_input,
                        audio_offset * AUDIO_CHANNELS, dit->audio_patch_w,
                        dit->audio_patch_b, (uint32_t)segment_rows,
                        AUDIO_CHANNELS, HIDDEN),
                       "project packed audio source");
                audio_offset += segment_rows;
            }
        }
    } else {
        if (dit->fused_patch_projection) {
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->video_projected, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "fused video patch projection");
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->audio_projected, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "fused audio patch projection");
        } else {
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->video_projected_f32, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "video patch projection");
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->audio_projected_f32, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "audio patch projection");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->video_projected, dit->video_projected_f32,
                dit->video_total_rows * HIDDEN), "video BF16 cast");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->audio_projected, dit->audio_projected_f32,
                dit->audio_total_rows * HIDDEN), "audio BF16 cast");
        }
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->video_projected,
                    video_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack video source");
                video_offset += segment_rows;
            } else {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->audio_projected,
                    audio_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack audio source");
                audio_offset += segment_rows;
            }
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        fail(error, error_size, "DiT segment packing did not consume row sources");
        return 0;
    }
    int evaluate_core = dit->core_reuse_interval == 1 ||
        !dit->core_residual_ready ||
        dit->core_forward_count % dit->core_reuse_interval == 0 ||
        step == h3_dit_schedule_steps(dit->schedule) - 1;
    int use_token_reduction = evaluate_core && dit->token_reduction &&
        !getenv("H3_DISABLE_TOKEN_REDUCTION");
    unsigned token_reduction_end =
        dit->token_reduction_early_steps &&
        (unsigned)step < dit->token_reduction_early_steps ?
            dit->token_reduction_early_end : dit->token_reduction_end;
    unsigned token_reduction_begin = dit->token_reduction_begin;
    /* Override with per-step schedule if set. */
    if (dit->token_reduction_schedule_count) {
        for (unsigned i = 0; i < dit->token_reduction_schedule_count; i++) {
            if ((unsigned)step >= dit->token_reduction_schedule[i].step) {
                token_reduction_begin = dit->token_reduction_schedule[i].begin;
                token_reduction_end = dit->token_reduction_schedule[i].end;
            }
        }
        /* STEP:0:0 disables TR from that step onward. */
        if (token_reduction_begin == 0 && token_reduction_end == 0)
            use_token_reduction = 0;
    }
    uint32_t hidden_elements = dit->sequence * HIDDEN;
    if (evaluate_core && dit->core_reuse_interval > 1)
        OP(h3_gpu_copy_bf16(dit->gpu, dit->core_input, 0, dit->hidden, 0,
                            hidden_elements), "save DiT core input");
    if (evaluate_core) {
        unsigned command_blocks = disable_command_split
            ? 0 : command_block_interval(dit);
        if (dit->ssd_streaming) command_blocks = 0;
        unsigned completed_blocks = 0;
        int carried_attention_adaln = 0;
        int carried_attention_input_quantized = 0;
        int fbc_skipped = 0;
        unsigned fbc_probe = dit->fbc ? first_active_block(dit) : H3_DIT_BLOCKS;
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
            int fused_token_adaln = carried_attention_adaln;
            int fused_attention_input_quantized =
                carried_attention_input_quantized;
            carried_attention_adaln = 0;
            carried_attention_input_quantized = 0;
            if (use_token_reduction &&
                block == token_reduction_begin) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_POOL_ADALN");
                if (fused_token_adaln) {
                    if (!enter_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!enter_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (use_token_reduction && block == token_reduction_end) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_ADALN");
                if (fused_token_adaln) {
                    if (!leave_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!leave_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (!dit->block_active[block]) continue;
            unsigned next_block = block + 1;
            int next_is_token_boundary = use_token_reduction &&
                (next_block == token_reduction_begin ||
                 next_block == token_reduction_end);
            int fuse_next_attention =
                !getenv("H3_DISABLE_FUSED_CROSS_BLOCK_ADALN") &&
                next_block < H3_DIT_BLOCKS &&
                dit->block_active[next_block] && !next_is_token_boundary;
            /* The probe block must leave a true residual in hidden. Fusing
             * the next AdaLN would hide that boundary inside block 1. */
            if (dit->fbc && block == fbc_probe) {
                fuse_next_attention = 0;
                OP(h3_gpu_copy_bf16(dit->gpu, dit->fbc_anchor, 0, dit->hidden,
                                    0, hidden_elements),
                   "fbc save block input");
            }
            h3_dit_block streamed_weight;
            h3_dit_block *weight = &dit->blocks[block];
            if (dit->int8_host) {
                if (!stage_int8_host_block(dit, block, &streamed_weight,
                                           error, error_size))
                    return 0;
                weight = &streamed_weight;
            }
            h3_dit_stream_job stream_job;
            pthread_t stream_thread;
            int stream_started = 0;
            if (dit->ssd_streaming) {
                if (dit->stream_ready_layer != block ||
                    dit->stream_ready_slot > 1) {
                    fail(error, error_size,
                         "DiT SSD stream expected block %u, has block %u",
                         block, dit->stream_ready_layer);
                    return 0;
                }
                h3_dit_block *slot =
                    &dit->stream_slots[dit->stream_ready_slot];
                streamed_weight = dit->blocks[block];
                streamed_weight.qkv = slot->qkv;
                streamed_weight.out = slot->out;
                streamed_weight.fc1 = slot->fc1;
                streamed_weight.fc2 = slot->fc2;
                weight = &streamed_weight;

                unsigned future = next_active_block(dit, block);
                if (future == H3_DIT_BLOCKS)
                    future = first_active_block(dit);
                stream_job = (h3_dit_stream_job){
                    .dit = dit,
                    .layer = future,
                    .slot = dit->stream_ready_slot ^ 1u
                };
                int thread_error = pthread_create(
                    &stream_thread, NULL, read_stream_layer_thread,
                    &stream_job);
                if (thread_error) {
                    fail(error, error_size,
                         "cannot start DiT SSD prefetch for block %u: %s",
                         future, strerror(thread_error));
                    return 0;
                }
                stream_started = 1;
            }
            int block_ok = run_block(
                dit, block, step, weight, fused_token_adaln,
                fused_attention_input_quantized,
                fuse_next_attention, next_block,
                &carried_attention_adaln,
                &carried_attention_input_quantized,
                error, error_size);
            if (!block_ok) {
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            if (dit->int8_host &&
                !finish_int8_host_block(dit, block, error, error_size))
                return 0;
            completed_blocks++;
            if (command_blocks &&
                completed_blocks < dit->active_block_count &&
                completed_blocks % command_blocks == 0)
                OP(h3_gpu_continue(dit->gpu), "continue DiT command chain");
            if (stream_started) {
                int gpu_ok = gpu_op(dit, h3_gpu_submit(dit->gpu),
                                    error, error_size,
                                    "submit streamed DiT block");
                double wait_started = stream_now();
                int join_error = pthread_join(stream_thread, NULL);
                dit->stream_wait_seconds += stream_now() - wait_started;
                if (!gpu_ok) return 0;
                if (join_error) {
                    fail(error, error_size,
                         "cannot join DiT SSD prefetch: %s",
                         strerror(join_error));
                    return 0;
                }
                dit->stream_bytes += stream_job.bytes;
                dit->stream_read_seconds += stream_job.seconds;
                if (!stream_job.ok) {
                    fail(error, error_size,
                         "cannot stream DiT block %u: %s",
                         stream_job.layer, stream_job.error);
                    return 0;
                }
                dit->stream_ready_layer = stream_job.layer;
                dit->stream_ready_slot = stream_job.slot;
                OP(h3_gpu_begin(dit->gpu),
                   "continue after streamed DiT block");
            }
            if (dit->fbc && block == fbc_probe) {
                if (!fbc_decide(dit, step, hidden_elements, &fbc_skipped,
                                error, error_size))
                    return 0;
                if (fbc_skipped) {
                    OP(h3_gpu_add_bf16(dit->gpu, dit->hidden, dit->hidden,
                                       dit->fbc_tail, hidden_elements),
                       "fbc add cached tail");
                    break;
                }
                OP(h3_gpu_copy_bf16(dit->gpu, dit->fbc_anchor, 0, dit->hidden,
                                    0, hidden_elements),
                   "fbc save post-probe hidden");
            }
        }
        if (dit->fbc && !fbc_skipped) {
            OP(h3_gpu_sub_bf16(dit->gpu, dit->fbc_tail, dit->hidden,
                               dit->fbc_anchor, hidden_elements),
               "fbc cache tail residual");
            dit->fbc_tail_ready = 1;
        }
        if (use_token_reduction &&
            token_reduction_end == H3_DIT_BLOCKS &&
            !leave_token_reduction(dit, error, error_size)) return 0;
        if (dit->core_reuse_interval > 1) {
            OP(h3_gpu_sub_bf16(dit->gpu, dit->core_residual, dit->hidden,
                               dit->core_input, hidden_elements),
               "cache DiT core residual");
            dit->core_residual_ready = 1;
        }
    } else {
        OP(h3_gpu_add_bf16(dit->gpu, dit->hidden, dit->hidden,
                           dit->core_residual, hidden_elements),
           "reuse DiT core residual");
    }
    dit->core_forward_count++;
    const h3_gpu_tensor *final = h3_dit_schedule_final(dit->schedule);
    int fused_final_head = dit->bf16_final &&
        !getenv("H3_DISABLE_FUSED_FINAL_HEAD") &&
        !getenv("H3_DISABLE_FUSED_FINAL_SLICE");
    if (fused_final_head) {
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->audio_output_bf16, dit->final_audio_inverse,
            dit->hidden, (size_t)dit->audio_target_start * HIDDEN,
            dit->final_norm, final, dit->final_audio_maps[step],
            dit->final_audio_w, dit->final_audio_b, dit->audio_rows, HIDDEN,
            AUDIO_CHANNELS, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final audio AdaLN/head");
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->video_output_bf16, dit->final_video_inverse,
            dit->hidden, (size_t)dit->video_target_start * HIDDEN,
            dit->final_norm, final, dit->final_video_maps[step],
            dit->final_video_w, dit->final_video_b, dit->video_rows, HIDDEN,
            VIDEO_PATCH, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final video AdaLN/head");
    } else if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_audio_input, 0, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN,
            (size_t)dit->audio_rows * HIDDEN), "slice final audio");
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_video_input, 0, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN,
            (size_t)dit->video_rows * HIDDEN), "slice final video");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_audio_norm,
            dit->final_audio_input, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final audio AdaLN");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_video_norm,
            dit->final_video_input, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final video AdaLN");
    } else {
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_audio_norm, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final audio slice/AdaLN");
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_video_norm, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final video slice/AdaLN");
    }
    if (dit->bf16_final && !fused_final_head) {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->audio_output_bf16,
            dit->final_audio_norm, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS),
           "BF16 final audio head");
        OP(h3_gpu_linear_bf16(dit->gpu, dit->video_output_bf16,
            dit->final_video_norm, dit->final_video_w, dit->final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH),
           "BF16 final video head");
    } else if (!dit->bf16_final) {
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_audio_f32,
            dit->final_audio_norm, dit->audio_rows * HIDDEN),
           "final audio F32 cast");
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_video_f32,
            dit->final_video_norm, dit->video_rows * HIDDEN),
           "final video F32 cast");
        OP(h3_gpu_linear_f32(dit->gpu, dit->audio_output,
            dit->final_audio_f32, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS), "final audio head");
        OP(h3_gpu_linear_f32(dit->gpu, dit->video_output,
            dit->final_video_f32, dit->final_video_w, dit->final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH), "final video head");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->audio_output_bf16,
            dit->audio_output, dit->audio_rows * AUDIO_CHANNELS),
           "final audio output cast");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->video_output_bf16,
            dit->video_output, dit->video_rows * VIDEO_PATCH),
           "final video output cast");
    }
    if (submit) OP(h3_gpu_submit(dit->gpu), "submit DiT forward");
#undef OP
    return 1;
}

size_t h3_dit_video_elements(const h3_dit *dit) {
    return dit ? (size_t)VIDEO_CHANNELS * (size_t)dit->latent_t *
        (size_t)dit->latent_h * (size_t)dit->latent_w : 0;
}

size_t h3_dit_audio_elements(const h3_dit *dit) {
    return dit ? (size_t)AUDIO_CHANNELS * AUDIO_STREAMS *
        (size_t)dit->audio_t : 0;
}

int h3_dit_reset_run(h3_dit *dit,
                     const float *condition_video_rows,
                     size_t condition_video_elements,
                     const float *condition_audio_rows,
                     size_t condition_audio_elements,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) {
        fail(error, error_size, "prepared DiT is absent");
        return 0;
    }
    size_t wanted_video =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video ||
        condition_audio_elements != wanted_audio ||
        (wanted_video && !condition_video_rows) ||
        (wanted_audio && !condition_audio_rows)) {
        fail(error, error_size, "prepared DiT condition rows do not match");
        return 0;
    }
    if ((wanted_video && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows, wanted_video)) ||
        (wanted_audio && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows, wanted_audio))) {
        fail(error, error_size, "cannot refresh prepared DiT conditions");
        return 0;
    }
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    dit->fbc_prev_ready = 0;
    dit->fbc_tail_ready = 0;
    dit->fbc_accum = 0.f;
    dit->fbc_full_count = 0;
    dit->fbc_skip_count = 0;
    return 1;
}

int h3_dit_forward(h3_dit *dit, int step,
                   const float *video_latent, const float *audio_latent,
                   float *video_velocity, float *audio_velocity,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || step < 0 || step >= h3_dit_schedule_steps(dit->schedule) ||
        !video_latent || !audio_latent || !video_velocity || !audio_velocity) {
        fail(error, error_size, "invalid DiT forward arguments");
        return 0;
    }
    size_t video_row_elements = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_row_elements = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    float *video_rows = malloc(video_row_elements * sizeof(*video_rows));
    float *audio_rows = malloc(audio_row_elements * sizeof(*audio_rows));
    uint16_t *video_out = malloc(video_row_elements * sizeof(*video_out));
    uint16_t *audio_out = malloc(audio_row_elements * sizeof(*audio_out));
    float *video_f32 = malloc(video_row_elements * sizeof(*video_f32));
    float *audio_f32 = malloc(audio_row_elements * sizeof(*audio_f32));
    if (!video_rows || !audio_rows || !video_out || !audio_out ||
        !video_f32 || !audio_f32) {
        fail(error, error_size, "out of memory packing DiT latents");
        free(video_rows); free(audio_rows); free(video_out); free(audio_out);
        free(video_f32); free(audio_f32);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows,
        video_row_elements) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->video_input,
            (size_t)dit->video_condition_rows * VIDEO_PATCH,
            video_rows, video_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->audio_input,
            (size_t)dit->audio_condition_rows * AUDIO_CHANNELS,
            audio_rows, audio_row_elements);
    if (!ok) fail(error, error_size, "cannot pack/write DiT input latents");
    if (ok) ok = encode_forward(dit, step, 1, 1, 0, error, error_size);
    if (ok) ok = h3_gpu_tensor_read_bf16(dit->video_output_bf16, video_out,
                                         video_row_elements) &&
                 h3_gpu_tensor_read_bf16(dit->audio_output_bf16, audio_out,
                                         audio_row_elements);
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot read DiT output");
    if (ok) {
        for (size_t index = 0; index < video_row_elements; index++) {
            uint32_t bits = (uint32_t)video_out[index] << 16;
            memcpy(&video_f32[index], &bits, sizeof(bits));
        }
        for (size_t index = 0; index < audio_row_elements; index++) {
            uint32_t bits = (uint32_t)audio_out[index] << 16;
            memcpy(&audio_f32[index], &bits, sizeof(bits));
        }
    }
    if (ok) ok = h3_dit_unpatchify_video(video_f32, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_velocity,
        h3_dit_video_elements(dit)) &&
        h3_dit_unpack_audio(audio_f32, AUDIO_CHANNELS, dit->audio_t,
                            audio_velocity, h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot unpack DiT output");
    free(video_rows); free(audio_rows); free(video_out); free(audio_out);
    free(video_f32); free(audio_f32);
    return ok;
}

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats) {
    return dit && h3_gpu_get_stats(dit->gpu, stats);
}

static float extrapolation_ratio(float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) return 0.0f;
    float denominator = last_sigma - previous_sigma;
    float ratio = denominator != 0.0f
        ? (current_sigma - last_sigma) / denominator : 0.0f;
    /* Reuse intervals are deliberately small. This guard prevents malformed
     * custom schedules from turning one cached evaluation into an explosion. */
    if (ratio < -2.0f) ratio = -2.0f;
    if (ratio > 2.0f) ratio = 2.0f;
    return ratio;
}

static void extrapolate_velocity(float *output, const float *last,
                                 const float *previous, size_t count,
                                 float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) {
        memcpy(output, last, count * sizeof(*output));
        return;
    }
    float ratio = extrapolation_ratio(current_sigma, last_sigma,
                                      previous_sigma, have_previous);
    for (size_t index = 0; index < count; index++)
        output[index] = last[index] +
                        ratio * (last[index] - previous[index]);
}

int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count) {
    if (steps < 1 || reuse_interval < 1 || reuse_interval > 32 || !selected ||
        selected_count < (size_t)steps) return -1;
    memset(selected, 0, (size_t)steps);

    int count = 0;
    for (int step = 0; step < steps; step++) {
        if (reuse_interval == 1 || step == 0 || step == steps - 1 ||
            step % reuse_interval == 0) {
            selected[step] = 1;
            count++;
        }
    }
    return count;
}

static int parse_reuse_steps(int steps, uint8_t *selected) {
    const char *text = getenv("H3_REUSE_STEPS");
    if (!text || !*text) return 0;
    memset(selected, 0, (size_t)steps);
    int count = 0;
    int previous = -1;
    while (*text) {
        char *end = NULL;
        long value = strtol(text, &end, 10);
        if (end == text || value < 0 || value >= steps ||
            value <= previous) return -1;
        selected[value] = 1;
        previous = (int)value;
        count++;
        if (!*end) break;
        if (*end != ',') return -1;
        text = end + 1;
        if (!*text) return -1;
    }
    return selected[0] && selected[steps - 1] ? count : -1;
}

static int gpu_sampler_requested(const h3_dit *dit) {
    const char *cpu = getenv("H3_CPU_SAMPLER");
    if (cpu && *cpu && strcmp(cpu, "0")) return 0;
    const char *value = getenv("H3_GPU_SAMPLER");
    if (value) return *value && strcmp(value, "0");
    return h3_gpu_is_m5(dit->gpu);
}

static unsigned gpu_sampler_window(void) {
    const char *value = getenv("H3_GPU_SAMPLER_WINDOW");
    if (!value || !*value) return 1;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    return end != value && !*end && parsed >= 0 && parsed <= H3_MAX_STEPS
        ? (unsigned)parsed : 1;
}

static int ensure_previous_velocities(h3_dit *dit, char *error,
                                      size_t error_size) {
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    dit->previous_video_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->video_rows * VIDEO_PATCH);
    dit->previous_audio_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->audio_rows * AUDIO_CHANNELS);
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    fail(error, error_size, "cannot allocate GPU Euler velocity cache: %s",
         h3_gpu_error(dit->gpu));
    return 0;
}

static int pika_requested(void) {
    const char *value = getenv("H3_PIKA");
    return value && value[0] && strcmp(value, "0") != 0;
}

static uint64_t pika_seed(void) {
    const char *value = getenv("H3_PIKA_SEED");
    char *end = NULL;
    unsigned long long parsed;
    if (!value || !value[0]) return 42;
    parsed = strtoull(value, &end, 10);
    if (end == value || *end) return 42;
    return (uint64_t)parsed;
}

static int denoise_euler_gpu(h3_dit *dit, float *video_latent,
                             float *audio_latent, int reuse_interval,
                             h3_dit_progress progress, void *progress_opaque,
                             h3_dit_preview preview, void *preview_opaque,
                             char *error, size_t error_size) {
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s GPU reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    int pika = pika_requested();
    unsigned window = gpu_sampler_window();
    /* Pika's six renoise steps stay on one command buffer unless the user
     * overrides H3_GPU_SAMPLER_WINDOW. Keep the window==1 command-split
     * disable so each DiT forward stays one encode. */
    if (pika && getenv("H3_GPU_SAMPLER_WINDOW") == NULL) window = 0;
    int disable_command_split = (window == 1 || pika) &&
                                getenv("H3_DIT_COMMAND_BLOCKS") == NULL;
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: GPU sampler encode window is %s; internal split "
                "%s\n", window ? "bounded" : "unbounded",
                disable_command_split ? "disabled" : "enabled");

    size_t video_count = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_count = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    size_t video_offset = (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t audio_offset = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (video_count > UINT32_MAX || audio_count > UINT32_MAX ||
        video_offset > UINT32_MAX - video_count ||
        audio_offset > UINT32_MAX - audio_count ||
        (reuse_interval > 1 &&
         !ensure_previous_velocities(dit, error, error_size))) return 0;

    float *video_rows = malloc(video_count * sizeof(*video_rows));
    float *audio_rows = malloc(audio_count * sizeof(*audio_rows));
    if (!video_rows || !audio_rows) {
        fail(error, error_size, "out of memory packing GPU Euler latents");
        free(video_rows);
        free(audio_rows);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows, video_count) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_count) &&
        h3_gpu_tensor_write_f32_range(dit->video_input, video_offset,
                                      video_rows, video_count) &&
        h3_gpu_tensor_write_f32_range(dit->audio_input, audio_offset,
                                      audio_rows, audio_count);
    if (!ok) fail(error, error_size, "cannot pack/write GPU Euler latents");

    h3_rng pika_rng;
    float *pika_video_noise = NULL;
    float *pika_audio_noise = NULL;
    h3_gpu_tensor *pika_video_noise_gpu = NULL;
    h3_gpu_tensor *pika_audio_noise_gpu = NULL;
    int pika_noise_draws = 0;
    if (ok && pika) {
        for (int step = 0; step < dit->sigmas.steps; step++) {
            if (dit->sigmas.video[step + 1] != 0.0f ||
                dit->sigmas.audio[step + 1] != 0.0f)
                pika_noise_draws++;
        }
        size_t video_noise_count = video_count * (size_t)pika_noise_draws;
        size_t audio_noise_count = audio_count * (size_t)pika_noise_draws;
        h3_rng_seed(&pika_rng, pika_seed());
        pika_video_noise = malloc(video_noise_count * sizeof(*pika_video_noise));
        pika_audio_noise = malloc(audio_noise_count * sizeof(*pika_audio_noise));
        pika_video_noise_gpu =
            h3_gpu_tensor_new_f32_device(dit->gpu, video_noise_count);
        pika_audio_noise_gpu =
            h3_gpu_tensor_new_f32_device(dit->gpu, audio_noise_count);
        if (!pika_video_noise || !pika_audio_noise ||
            !pika_video_noise_gpu || !pika_audio_noise_gpu) {
            fail(error, error_size, "out of memory allocating Pika renoise");
            ok = 0;
        } else {
            int draw = 0;
            for (int step = 0; step < dit->sigmas.steps; step++) {
                int video_draw = dit->sigmas.video[step + 1] != 0.0f;
                int audio_draw = dit->sigmas.audio[step + 1] != 0.0f;
                if (!video_draw && !audio_draw) continue;
                if (video_draw)
                    h3_rng_fill_normal(&pika_rng,
                                       pika_video_noise +
                                           (size_t)draw * video_count,
                                       video_count);
                if (audio_draw)
                    h3_rng_fill_normal(&pika_rng,
                                       pika_audio_noise +
                                           (size_t)draw * audio_count,
                                       audio_count);
                draw++;
            }
            ok = h3_gpu_tensor_write_f32(pika_video_noise_gpu, pika_video_noise,
                                         video_noise_count) &&
                 h3_gpu_tensor_write_f32(pika_audio_noise_gpu, pika_audio_noise,
                                         audio_noise_count);
            if (!ok)
                fail(error, error_size, "cannot upload Pika renoise noise");
            else
                fprintf(stderr,
                        "h3: Pika H3 Flex re-noises the clean prediction; "
                        "pre-uploaded video then audio noise for %d steps\n",
                        pika_noise_draws);
        }
    }

    int last_evaluated = -1;
    int previous_evaluated = -1;
    unsigned pending_evaluations = 0;
    int command_active = 0;
    int pika_draw = 0;
    int stopped = 0;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise enqueue", step,
               dit->sigmas.steps);
        if (stop_requested(dit, step, error, error_size)) {
            stopped = 1;
            break;
        }
        if (!command_active) {
            ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                        "begin GPU Euler command chain");
            command_active = ok;
        }
        if (!ok) break;
        int evaluate = selected[step];
        if (evaluate) {
            if (last_evaluated >= 0 && reuse_interval > 1) {
                ok = gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_video_velocity, 0,
                    dit->video_output_bf16, 0, video_count),
                    error, error_size, "cache previous video velocity") &&
                    gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_audio_velocity, 0,
                    dit->audio_output_bf16, 0, audio_count),
                    error, error_size, "cache previous audio velocity");
                if (ok) previous_evaluated = last_evaluated;
            }
            if (ok) ok = encode_forward(dit, step, 0, 0,
                                        disable_command_split,
                                        error, error_size);
            if (ok) {
                last_evaluated = step;
                pending_evaluations++;
            }
        }
        if (!ok) break;

        float video_ratio = evaluate ? 0.0f : extrapolation_ratio(
            dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.video[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        float audio_ratio = evaluate ? 0.0f : extrapolation_ratio(
            dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.audio[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        const h3_gpu_tensor *previous_video = previous_evaluated >= 0
            ? dit->previous_video_velocity : dit->video_output_bf16;
        const h3_gpu_tensor *previous_audio = previous_evaluated >= 0
            ? dit->previous_audio_velocity : dit->audio_output_bf16;
        if (pika) {
            int video_draw = dit->sigmas.video[step + 1] != 0.0f;
            int audio_draw = dit->sigmas.audio[step + 1] != 0.0f;
            size_t noise_index = (size_t)pika_draw;
            if ((!video_draw && !audio_draw) || pika_draw >= pika_noise_draws) {
                video_draw = 0;
                audio_draw = 0;
                noise_index = 0;
            } else {
                pika_draw++;
            }
            ok = gpu_op(dit, h3_gpu_renoise_bf16(
                        dit->gpu, dit->video_input, video_offset,
                        dit->video_output_bf16,
                        video_draw ? pika_video_noise_gpu : NULL,
                        noise_index * video_count, (uint32_t)video_count,
                        dit->sigmas.video[step], dit->sigmas.video[step + 1]),
                    error, error_size, "GPU video renoise step") &&
                 gpu_op(dit, h3_gpu_renoise_bf16(
                        dit->gpu, dit->audio_input, audio_offset,
                        dit->audio_output_bf16,
                        audio_draw ? pika_audio_noise_gpu : NULL,
                        noise_index * audio_count, (uint32_t)audio_count,
                        dit->sigmas.audio[step], dit->sigmas.audio[step + 1]),
                    error, error_size, "GPU audio renoise step");
        } else {
            ok = gpu_op(dit, h3_gpu_euler_bf16(
                    dit->gpu, dit->video_input, video_offset,
                    dit->video_output_bf16, previous_video, (uint32_t)video_count,
                    dit->sigmas.video[step] - dit->sigmas.video[step + 1],
                    video_ratio), error, error_size, "GPU video Euler step") &&
                 gpu_op(dit, h3_gpu_euler_bf16(
                    dit->gpu, dit->audio_input, audio_offset,
                    dit->audio_output_bf16, previous_audio, (uint32_t)audio_count,
                    dit->sigmas.audio[step] - dit->sigmas.audio[step + 1],
                    audio_ratio), error, error_size, "GPU audio Euler step");
        }
        if (ok && (evaluate || preview)) {
            int finish = preview || step + 1 == dit->sigmas.steps ||
                         (window && pending_evaluations >= window);
            /* window==0 keeps the whole Euler chain in one command buffer.
             * continue() would synchronize and reopen; skip it. */
            if (finish) {
                ok = gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                            "submit GPU Euler window");
                if (ok) {
                    command_active = 0;
                    pending_evaluations = 0;
                }
            } else if (window) {
                ok = gpu_op(dit, h3_gpu_continue(dit->gpu), error, error_size,
                            "continue GPU Euler command chain");
            }
        }
        if (ok && preview) {
            ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent,
                     h3_dit_video_elements(dit));
            if (!ok) {
                fail(error, error_size,
                     "cannot read GPU Euler preview latent at step %d", step);
            } else if (preview(step + 1, dit->sigmas.steps, video_latent,
                               h3_dit_video_elements(dit), preview_opaque)) {
                fail(error, error_size,
                     "denoising preview stopped at step %d", step + 1);
                ok = 0;
            }
        }
        if (ok) report(progress, progress_opaque, "denoise enqueue", step + 1,
                       dit->sigmas.steps);
    }
    if (ok && command_active)
        ok = gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit GPU Euler denoise");
    if (stopped) ok = 0;
    if (ok) ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_gpu_tensor_read_f32_range(
                     dit->audio_input, audio_offset, audio_rows, audio_count);
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot read GPU Euler latents");
    if (ok) ok = h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent, h3_dit_video_elements(dit)) &&
                 h3_dit_unpack_audio(audio_rows, AUDIO_CHANNELS, dit->audio_t,
                                     audio_latent,
                                     h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot unpack GPU Euler latents");
    free(video_rows);
    free(audio_rows);
    free(pika_video_noise);
    free(pika_audio_noise);
    free_tensor(&pika_video_noise_gpu);
    free_tensor(&pika_audio_noise_gpu);
    if (ok) report(progress, progress_opaque, "denoise", dit->sigmas.steps,
                   dit->sigmas.steps);
    h3_gpu_profile_mark(dit->gpu, "GPU Euler denoise");
    return ok;
}

int h3_dit_denoise(h3_dit *dit, float *video_latent, float *audio_latent,
                   h3_dit_progress progress, void *progress_opaque,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid DiT denoising arguments");
        return 0;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *video_denoised = malloc(video_count * sizeof(*video_denoised));
    float *audio_denoised = malloc(audio_count * sizeof(*audio_denoised));
    float *old_video = malloc(video_count * sizeof(*old_video));
    float *old_audio = malloc(audio_count * sizeof(*old_audio));
    float *video_next = malloc(video_count * sizeof(*video_next));
    float *audio_next = malloc(audio_count * sizeof(*audio_next));
    if (!video_velocity || !audio_velocity || !video_denoised ||
        !audio_denoised || !old_video || !old_audio || !video_next ||
        !audio_next) {
        fail(error, error_size, "out of memory allocating RES solver state");
        free(video_velocity); free(audio_velocity); free(video_denoised);
        free(audio_denoised); free(old_video); free(old_audio);
        free(video_next); free(audio_next);
        return 0;
    }
    int ok = 1;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        if (stop_requested(dit, step, error, error_size)) {
            ok = 0;
            break;
        }
        ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                            video_velocity, audio_velocity,
                            error, error_size);
        float sigma = dit->sigmas.video[step];
        float timestep = 1.0f - sigma;
        float sigma_from_timestep = 1.0f - timestep;
        float audio_slope = (float)h3_time_shift_slope(
            sigma, H3_VIDEO_SIGMA_SHIFT, H3_AUDIO_SIGMA_SHIFT);
        if (ok) {
            for (size_t index = 0; index < video_count; index++)
                video_denoised[index] = video_latent[index] +
                    sigma_from_timestep * video_velocity[index];
            for (size_t index = 0; index < audio_count; index++)
                audio_denoised[index] = audio_latent[index] +
                    sigma_from_timestep * audio_velocity[index] * audio_slope;
            ok = h3_res_step(video_next, video_latent, video_denoised,
                             step ? old_video : NULL, video_count,
                             dit->sigmas.video, step, dit->sigmas.steps) &&
                 h3_res_step(audio_next, audio_latent, audio_denoised,
                             step ? old_audio : NULL, audio_count,
                             dit->sigmas.video, step, dit->sigmas.steps);
            if (!ok) fail(error, error_size, "RES solver rejected step %d", step);
        }
        if (ok) {
            memcpy(video_latent, video_next,
                   video_count * sizeof(*video_latent));
            memcpy(audio_latent, audio_next,
                   audio_count * sizeof(*audio_latent));
            memcpy(old_video, video_denoised,
                   video_count * sizeof(*old_video));
            memcpy(old_audio, audio_denoised,
                   audio_count * sizeof(*old_audio));
            report(progress, progress_opaque, "denoise", step + 1,
                   dit->sigmas.steps);
        }
    }
    free(video_velocity); free(audio_velocity); free(video_denoised);
    free(audio_denoised); free(old_video); free(old_audio);
    free(video_next); free(audio_next);
    h3_gpu_profile_mark(dit->gpu, "RES denoise");
    return ok;
}

enum { STEP_CACHE_OFF, STEP_CACHE_TEA, STEP_CACHE_TAYLOR };

typedef struct {
    int mode;
    int explicit_mode; /* H3_STEP_CACHE was set, not the GPU default */
    float video_threshold;
    float audio_threshold; /* negative: audio does not gate a skip */
    float alpha;
    float warmup;
    float cooldown;
    int max_skips;
} step_cache_config;

static int env_float(const char *name, float fallback, float low, float high,
                     float *value, char *error, size_t error_size) {
    const char *text = getenv(name);
    *value = fallback;
    if (!text || !*text) return 1;
    char *end = NULL;
    float parsed = strtof(text, &end);
    if (end == text || *end || !isfinite(parsed) || parsed < low ||
        parsed > high) {
        fail(error, error_size, "%s must be a number in [%g, %g]", name,
             (double)low, (double)high);
        return 0;
    }
    *value = parsed;
    return 1;
}

static int parse_step_cache(step_cache_config *config, int steps,
                            int default_on, char *error, size_t error_size) {
    memset(config, 0, sizeof(*config));
    const char *mode = getenv("H3_STEP_CACHE");
    config->explicit_mode = mode && *mode;
    if (!config->explicit_mode) mode = default_on ? "tea" : "off";
    if (!strcmp(mode, "0") || !strcmp(mode, "off")) return 1;
    if (!strcmp(mode, "tea")) config->mode = STEP_CACHE_TEA;
    else if (!strcmp(mode, "taylor")) config->mode = STEP_CACHE_TAYLOR;
    else {
        fail(error, error_size, "H3_STEP_CACHE must be off, tea, or taylor");
        return 0;
    }
    /* Under 30 steps each step moves audio about twice as far as at 50: the
     * 50-step audio bound never opens, and two held strides in a row let the
     * audio drift, so short plans get a looser bound and single skips. */
    int short_plan = steps < 30;
    if (!env_float("H3_STEP_CACHE_THRESH", 0.10f, 0.0f, 10.0f,
                   &config->video_threshold, error, error_size) ||
        !env_float("H3_STEP_CACHE_AUDIO_THRESH", short_plan ? 0.20f : 0.15f,
                   -1.0f, 10.0f, &config->audio_threshold,
                   error, error_size) ||
        !env_float("H3_STEP_CACHE_ALPHA", -0.15f, -1.0f, 1.0f,
                   &config->alpha, error, error_size) ||
        !env_float("H3_STEP_CACHE_WARMUP", 0.24f, 0.0f, 0.9f,
                   &config->warmup, error, error_size) ||
        !env_float("H3_STEP_CACHE_COOLDOWN", 0.20f, 0.0f, 0.9f,
                   &config->cooldown, error, error_size))
        return 0;
    float max_skips = 2.0f;
    if (!env_float("H3_STEP_CACHE_MAX_SKIPS", short_plan ? 1.0f : 2.0f,
                   1.0f, 8.0f, &max_skips, error, error_size))
        return 0;
    config->max_skips = (int)max_skips;
    return 1;
}

/* Dense head and tail steps fix layout and fine detail, and a run of skips is
 * capped so every forecast stays anchored to a recent evaluation. */
static int step_cache_may_skip(const step_cache_config *config, int step,
                               int steps, int consecutive_skips,
                               int have_metric, int have_previous,
                               float video_change, float audio_change) {
    if (config->mode == STEP_CACHE_OFF || steps < 12 || !have_metric ||
        consecutive_skips >= config->max_skips) return 0;
    int warmup = (int)lroundf(config->warmup * (float)steps);
    int cooldown = (int)lroundf(config->cooldown * (float)steps);
    if (step < warmup || step >= steps - cooldown) return 0;
    if (config->mode == STEP_CACHE_TAYLOR && !have_previous) return 0;
    if (video_change > config->video_threshold) return 0;
    return config->audio_threshold < 0.0f ||
           audio_change <= config->audio_threshold;
}

static void denoised_estimate(float *output, const float *latent,
                              const float *velocity, size_t count,
                              float sigma) {
    for (size_t index = 0; index < count; index++)
        output[index] = latent[index] + sigma * velocity[index];
}

static float relative_l1(const float *current, const float *previous,
                         size_t count) {
    double difference = 0.0, norm = 0.0;
    for (size_t index = 0; index < count; index++) {
        difference += fabs((double)current[index] - (double)previous[index]);
        norm += fabs((double)previous[index]);
    }
    return norm > 0.0 ? (float)(difference / norm) : 0.0f;
}

static void forecast_velocity(float *velocity, const float *latent,
                              const float *last, const float *previous,
                              size_t count, float sigma, int taylor,
                              float alpha) {
    float last_weight = taylor ? 1.0f + alpha : 1.0f;
    float previous_weight = taylor ? -alpha : 0.0f;
    for (size_t index = 0; index < count; index++) {
        float denoised = last_weight * last[index];
        if (taylor) denoised += previous_weight * previous[index];
        velocity[index] = (denoised - latent[index]) / sigma;
    }
}

int h3_dit_denoise_euler_preview(
                         h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent || reuse_interval < 1 ||
        reuse_interval > 32 ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid Euler denoising arguments");
        return 0;
    }
    step_cache_config step_cache;
    int cache_default = h3_gpu_step_cache_default(dit->gpu);
    if (!parse_step_cache(&step_cache, dit->sigmas.steps, cache_default,
                          error, error_size))
        return 0;
    /* A plan the cache cannot skip in runs exactly as without it, on the
     * sampler it would have used (Pika keeps the GPU sampler). Only an
     * explicit H3_STEP_CACHE moves a GPU-sampler run to the CPU sampler. */
    if (step_cache.mode != STEP_CACHE_OFF &&
        (reuse_interval > 1 || dit->sigmas.steps < 12 ||
         (!step_cache.explicit_mode && gpu_sampler_requested(dit)))) {
        if (step_cache.explicit_mode)
            fprintf(stderr, "h3: H3_STEP_CACHE is off for this run (%s)\n",
                    reuse_interval > 1 ? "--reuse above 1 already skips steps"
                                       : "fewer than 12 steps");
        step_cache.mode = STEP_CACHE_OFF;
    }
    if (step_cache.mode != STEP_CACHE_OFF && !step_cache.explicit_mode)
        fprintf(stderr, "h3: step cache is on by default on this GPU (lossy, "
                "about 37 dB against every-step dense; H3_STEP_CACHE=off "
                "runs every step)\n");
    if (step_cache.mode != STEP_CACHE_OFF && !cache_default)
        fprintf(stderr, "h3: H3_STEP_CACHE is only validated on gfx1151 so "
                "far\n");
    if (step_cache.mode != STEP_CACHE_OFF && gpu_sampler_requested(dit))
        fprintf(stderr, "h3: H3_STEP_CACHE runs on the CPU Euler sampler\n");
    if (step_cache.mode == STEP_CACHE_OFF && gpu_sampler_requested(dit))
        return denoise_euler_gpu(dit, video_latent, audio_latent,
                                 reuse_interval, progress, progress_opaque,
                                 preview, preview_opaque,
                                 error, error_size);
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *last_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*last_video)) : NULL;
    float *previous_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*previous_video)) : NULL;
    float *last_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*last_audio)) : NULL;
    float *previous_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*previous_audio)) : NULL;
    if (!video_velocity || !audio_velocity ||
        (reuse_interval > 1 &&
         (!last_video || !previous_video || !last_audio || !previous_audio))) {
        fail(error, error_size, "out of memory allocating Euler velocities");
        free(video_velocity);
        free(audio_velocity);
        free(last_video);
        free(previous_video);
        free(last_audio);
        free(previous_audio);
        return 0;
    }
    int pika = pika_requested();
    h3_rng pika_rng;
    size_t pika_noise_count = video_count > audio_count ? video_count : audio_count;
    float *pika_noise = NULL;
    if (pika) {
        pika_noise = malloc(pika_noise_count * sizeof(*pika_noise));
        if (!pika_noise) {
            fail(error, error_size, "out of memory allocating Pika renoise");
            free(video_velocity);
            free(audio_velocity);
            free(last_video);
            free(previous_video);
            free(last_audio);
            free(previous_audio);
            return 0;
        }
        h3_rng_seed(&pika_rng, pika_seed());
        fprintf(stderr,
                "h3: Pika H3 Flex re-noises the clean prediction; "
                "fresh video noise then audio noise on the first 5 steps\n");
    }
    int caching = step_cache.mode != STEP_CACHE_OFF;
    float *denoised[2][2] = {{NULL, NULL}, {NULL, NULL}};
    if (caching) {
        for (int slot = 0; slot < 2; slot++) {
            denoised[slot][0] = malloc(video_count * sizeof(float));
            denoised[slot][1] = malloc(audio_count * sizeof(float));
        }
        if (!denoised[0][0] || !denoised[0][1] || !denoised[1][0] ||
            !denoised[1][1]) {
            fail(error, error_size, "out of memory allocating step cache");
            for (int slot = 0; slot < 2; slot++) {
                free(denoised[slot][0]);
                free(denoised[slot][1]);
            }
            free(video_velocity);
            free(audio_velocity);
            free(last_video);
            free(previous_video);
            free(last_audio);
            free(previous_audio);
            free(pika_noise);
            return 0;
        }
    }
    int cache_last = 0;
    int cache_have_last = 0, cache_have_previous = 0, cache_have_metric = 0;
    int cache_consecutive = 0, cache_skipped = 0;
    float cache_video_change = 0.0f, cache_audio_change = 0.0f;
    int profile_cache = caching && getenv("H3_PROFILE") != NULL;
    int ok = 1;
    int last_evaluated = -1;
    int previous_evaluated = -1;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        if (stop_requested(dit, step, error, error_size)) {
            ok = 0;
            break;
        }
        int evaluate = selected[step];
        if (caching && step_cache_may_skip(
                &step_cache, step, dit->sigmas.steps, cache_consecutive,
                cache_have_metric, cache_have_previous,
                cache_video_change, cache_audio_change)) {
            int taylor = step_cache.mode == STEP_CACHE_TAYLOR;
            forecast_velocity(video_velocity, video_latent,
                              denoised[cache_last][0],
                              denoised[cache_last ^ 1][0], video_count,
                              dit->sigmas.video[step], taylor,
                              step_cache.alpha);
            forecast_velocity(audio_velocity, audio_latent,
                              denoised[cache_last][1],
                              denoised[cache_last ^ 1][1], audio_count,
                              dit->sigmas.audio[step], taylor,
                              step_cache.alpha);
            cache_consecutive++;
            cache_skipped++;
            if (profile_cache)
                fprintf(stderr, "h3: step-cache step %d/%d skip\n", step,
                        dit->sigmas.steps);
        } else if (caching) {
            ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                                video_velocity, audio_velocity,
                                error, error_size);
            if (ok) {
                int slot = cache_have_last ? cache_last ^ 1 : cache_last;
                denoised_estimate(denoised[slot][0], video_latent,
                                  video_velocity, video_count,
                                  dit->sigmas.video[step]);
                denoised_estimate(denoised[slot][1], audio_latent,
                                  audio_velocity, audio_count,
                                  dit->sigmas.audio[step]);
                if (cache_have_last) {
                    cache_video_change = relative_l1(
                        denoised[slot][0], denoised[cache_last][0],
                        video_count);
                    cache_audio_change = relative_l1(
                        denoised[slot][1], denoised[cache_last][1],
                        audio_count);
                    cache_have_metric = 1;
                    cache_have_previous = 1;
                }
                cache_last = slot;
                cache_have_last = 1;
                cache_consecutive = 0;
                if (profile_cache)
                    fprintf(stderr, "h3: step-cache step %d/%d full "
                            "video %.4f audio %.4f\n", step,
                            dit->sigmas.steps, cache_video_change,
                            cache_audio_change);
            }
        } else if (evaluate) {
            ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                                video_velocity, audio_velocity,
                                error, error_size);
            if (ok && reuse_interval > 1) {
                if (last_evaluated >= 0) {
                    memcpy(previous_video, last_video,
                           video_count * sizeof(*previous_video));
                    memcpy(previous_audio, last_audio,
                           audio_count * sizeof(*previous_audio));
                    previous_evaluated = last_evaluated;
                }
                memcpy(last_video, video_velocity,
                       video_count * sizeof(*last_video));
                memcpy(last_audio, audio_velocity,
                       audio_count * sizeof(*last_audio));
                last_evaluated = step;
            }
        } else {
            extrapolate_velocity(
                video_velocity, last_video, previous_video, video_count,
                dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.video[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
            extrapolate_velocity(
                audio_velocity, last_audio, previous_audio, audio_count,
                dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.audio[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
        }
        if (ok) {
            if (pika) {
                float video_sigma_next = dit->sigmas.video[step + 1];
                float audio_sigma_next = dit->sigmas.audio[step + 1];
                const float *video_noise = NULL;
                const float *audio_noise = NULL;
                if (video_sigma_next != 0.0f) {
                    h3_rng_fill_normal(&pika_rng, pika_noise, video_count);
                    video_noise = pika_noise;
                }
                ok = h3_renoise_velocity_step(
                    video_latent, video_velocity, video_noise, video_count,
                    dit->sigmas.video[step], video_sigma_next);
                if (ok && audio_sigma_next != 0.0f) {
                    h3_rng_fill_normal(&pika_rng, pika_noise, audio_count);
                    audio_noise = pika_noise;
                }
                if (ok)
                    ok = h3_renoise_velocity_step(
                        audio_latent, audio_velocity, audio_noise, audio_count,
                        dit->sigmas.audio[step], audio_sigma_next);
                if (!ok) fail(error, error_size,
                              "Pika renoise rejected step %d", step);
            } else {
                ok = h3_euler_velocity_step(
                         video_latent, video_velocity, video_count,
                         dit->sigmas.video[step], dit->sigmas.video[step + 1]) &&
                     h3_euler_velocity_step(
                         audio_latent, audio_velocity, audio_count,
                         dit->sigmas.audio[step], dit->sigmas.audio[step + 1]);
                if (!ok) fail(error, error_size,
                              "Euler solver rejected step %d", step);
            }
        }
        if (ok && preview &&
            preview(step + 1, dit->sigmas.steps, video_latent, video_count,
                    preview_opaque)) {
            fail(error, error_size, "denoising preview stopped at step %d",
                 step + 1);
            ok = 0;
        }
        if (ok) report(progress, progress_opaque, "denoise", step + 1,
                       dit->sigmas.steps);
    }
    free(video_velocity);
    free(audio_velocity);
    free(last_video);
    free(previous_video);
    free(last_audio);
    free(previous_audio);
    free(pika_noise);
    for (int slot = 0; slot < 2; slot++) {
        free(denoised[slot][0]);
        free(denoised[slot][1]);
    }
    if (caching && ok)
        fprintf(stderr, "h3: step-cache %s: %d full, %d skipped "
                "(threshold %.3f, audio %.3f, max %d in a row)\n",
                step_cache.mode == STEP_CACHE_TAYLOR ? "taylor" : "tea",
                dit->sigmas.steps - cache_skipped, cache_skipped,
                (double)step_cache.video_threshold,
                (double)step_cache.audio_threshold, step_cache.max_skips);
    h3_gpu_profile_mark(dit->gpu, "Euler denoise");
    return ok;
}

int h3_dit_denoise_euler(h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return h3_dit_denoise_euler_preview(
        dit, video_latent, audio_latent, reuse_interval,
        progress, progress_opaque, NULL, NULL, error, error_size);
}

void h3_dit_free(h3_dit *dit) {
    if (!dit) return;
    int steps = h3_dit_schedule_steps(dit->schedule);
    if (dit->row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->row_maps[step]);
    if (dit->reduced_row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->reduced_row_maps[step]);
    if (dit->final_audio_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_audio_maps[step]);
    if (dit->final_video_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_video_maps[step]);
    free(dit->row_maps);
    free(dit->reduced_row_maps);
    free(dit->final_audio_maps);
    free(dit->final_video_maps);
    free_tensor(&dit->refined_text);
    free_tensor(&dit->rope_cos);
    free_tensor(&dit->rope_sin);
    free_tensor(&dit->reduced_rope_cos);
    free_tensor(&dit->reduced_rope_sin);
    free_tensor(&dit->video_patch_w); free_tensor(&dit->video_patch_b);
    free_tensor(&dit->audio_patch_w); free_tensor(&dit->audio_patch_b);
    /* A prefetch may still be reading the pinned arena. */
    if (dit->int8_host_pinned) (void)h3_gpu_copy_sync(dit->gpu);
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (!dit->int8_host_arena) {
            free(dit->int8_host_blocks[block].qkv);
            free(dit->int8_host_blocks[block].out);
            free(dit->int8_host_blocks[block].fc1);
            free(dit->int8_host_blocks[block].fc2);
            free(dit->int8_host_blocks[block].gate);
        }
        free_block(&dit->blocks[block]);
    }
    h3_gpu_host_pinned_free(dit->int8_host_arena);
    for (int s = 0; s < 2; s++) {
        h3_gpu_event_free(dit->int8_copied[s]);
        h3_gpu_event_free(dit->int8_released[s]);
    }
    free_block(&dit->int8_device_slot);
    free_block(&dit->int8_device_slot2);
    free_block(&dit->stream_slots[0]);
    free_block(&dit->stream_slots[1]);
    free_tensor(&dit->final_norm);
    free_tensor(&dit->final_video_w); free_tensor(&dit->final_video_b);
    free_tensor(&dit->final_audio_w); free_tensor(&dit->final_audio_b);
#define FREE(field) free_tensor(&dit->field)
    if (dit->activation_aliases) {
        dit->attention_heads = NULL;
        dit->mod_mlp = NULL;
    }
    FREE(video_input); FREE(audio_input);
    FREE(video_projected_f32); FREE(audio_projected_f32);
    FREE(video_projected); FREE(audio_projected);
    FREE(video_projection_map); FREE(audio_projection_map); FREE(hidden);
    FREE(core_input); FREE(core_residual);
    FREE(fbc_anchor); FREE(fbc_residual); FREE(fbc_prev); FREE(fbc_tail);
    FREE(fbc_sq);
    FREE(mod_attention); FREE(qkv); FREE(query); FREE(key); FREE(value);
    FREE(attention_heads); FREE(vsa_gate); FREE(attention_output);
    FREE(token_pool_pairs); FREE(token_baseline_indices);
    FREE(token_expand_parents); FREE(token_original); FREE(mod_mlp); FREE(fc1);
    FREE(activated); FREE(mlp_output); FREE(int8_activation);
    FREE(int8_activation_scales); FREE(int8_mlp_ws);
    FREE(int8_qkv_ws); FREE(int8_adaln_ws);
    FREE(int8_attention_head_scales); FREE(int8_attention_row_scales); FREE(final_audio_input);
    FREE(final_video_input); FREE(final_audio_inverse);
    FREE(final_video_inverse); FREE(final_audio_norm); FREE(final_video_norm);
    FREE(final_audio_f32); FREE(final_video_f32); FREE(audio_output);
    FREE(video_output);
    FREE(audio_output_bf16); FREE(video_output_bf16);
    FREE(previous_audio_velocity); FREE(previous_video_velocity);
#undef FREE
    h3_dit_schedule_free(dit->schedule);
    if (dit->ssd_streaming && getenv("H3_PROFILE")) {
        double gib = (double)dit->stream_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr,
                "h3: BF16 SSD stream %.3f GiB read in %.3fs (%.3f GiB/s), "
                "unhidden wait %.3fs\n",
                gib, dit->stream_read_seconds,
                dit->stream_read_seconds > 0.0
                    ? gib / dit->stream_read_seconds : 0.0,
                dit->stream_wait_seconds);
    }
    h3_gpu_free(dit->gpu);
    h3_weight_store_free(dit->weights);
    h3_layout_free(&dit->layout);
    free(dit);
}

static int video_shape(int channels, int time, int height, int width,
                       size_t *latent_count, size_t *row_count) {
    if (channels < 1 || time < 1 || height < 2 || width < 2 ||
        height % 2 || width % 2) return 0;
    size_t c = (size_t)channels, t = (size_t)time;
    size_t h = (size_t)height, w = (size_t)width;
    if (c > SIZE_MAX / t || c * t > SIZE_MAX / h ||
        c * t * h > SIZE_MAX / w) return 0;
    *latent_count = c * t * h * w;
    *row_count = t * (h / 2) * (w / 2) * c * 4;
    return 1;
}

int h3_dit_patchify_video(const float *latent, int channels, int time,
                          int height, int width, float *rows,
                          size_t row_elements) {
    size_t latent_count, expected;
    if (!latent || !rows ||
        !video_shape(channels, time, height, width, &latent_count, &expected) ||
        row_elements != expected || latent_count != expected) return 0;
    size_t output = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t input = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            rows[output++] = latent[input];
                        }
    return output == row_elements;
}

int h3_dit_unpatchify_video(const float *rows, int channels, int time,
                            int height, int width, float *latent,
                            size_t latent_elements) {
    size_t expected, row_count;
    if (!rows || !latent ||
        !video_shape(channels, time, height, width, &expected, &row_count) ||
        latent_elements != expected || row_count != expected) return 0;
    size_t input = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t output = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            latent[output] = rows[input++];
                        }
    return input == row_count;
}

int h3_dit_pack_audio(const float *latent, int channels, int time,
                      float *rows, size_t row_elements) {
    if (!latent || !rows || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        row_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t output = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t input = ((size_t)channel * 2 + (size_t)stream) *
                               (size_t)time + (size_t)t;
                rows[output++] = latent[input];
            }
    return output == row_elements;
}

int h3_dit_unpack_audio(const float *rows, int channels, int time,
                        float *latent, size_t latent_elements) {
    if (!rows || !latent || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        latent_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t input = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t output = ((size_t)channel * 2 + (size_t)stream) *
                                (size_t)time + (size_t)t;
                latent[output] = rows[input++];
            }
    return input == latent_elements;
}
