#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr uint32_t TARGET_LAYERS[5] = { 20, 24, 28, 32, 36 };
static constexpr int32_t  N_TAPS           = 5;
static constexpr int32_t  N_EMBD           = 2048;
static constexpr int32_t  MASK_TOKEN_ID    = 248077;
static constexpr int32_t  SELECTOR_TOP_K   = 16;

static std::string get_arg(int argc, char ** argv, const std::string & flag, const std::string & def = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == flag) {
            return argv[i + 1];
        }
    }
    return def;
}

static int32_t get_arg_i32(int argc, char ** argv, const std::string & flag, int32_t def) {
    auto s = get_arg(argc, argv, flag);
    return s.empty() ? def : std::stoi(s);
}

static void extract_topk(const float * logits, int32_t n_vocab, int32_t k,
                         int32_t * out_ids, uint16_t * out_fp16, float * out_max_logit) {
    // Fast single-pass top-k maintaining an unsorted threshold once full
    std::pair<float, int32_t> best[32];
    int32_t n_best = 0;
    float min_val = -std::numeric_limits<float>::infinity();
    int32_t min_idx = 0;

    for (int32_t v = 0; v < n_vocab; ++v) {
        const float val = logits[v];
        if (n_best < k) {
            best[n_best++] = { val, v };
            if (n_best == k) {
                min_idx = 0;
                min_val = best[0].first;
                for (int32_t j = 1; j < k; ++j) {
                    if (best[j].first < min_val) {
                        min_val = best[j].first;
                        min_idx = j;
                    }
                }
            }
        } else if (val > min_val) {
            best[min_idx] = { val, v };
            min_idx = 0;
            min_val = best[0].first;
            for (int32_t j = 1; j < k; ++j) {
                if (best[j].first < min_val) {
                    min_val = best[j].first;
                    min_idx = j;
                }
            }
        }
    }

    std::sort(best, best + n_best, [](const auto & a, const auto & b) {
        return a.first > b.first;
    });
    if (out_max_logit) {
        *out_max_logit = n_best > 0 ? best[0].first : 0.0f;
    }
    for (int32_t j = 0; j < k; ++j) {
        out_ids[j]  = j < n_best ? best[j].second : 0;
        out_fp16[j] = j < n_best ? ggml_fp32_to_fp16(best[j].first) : 0;
    }
}

static std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_special) {
    int32_t cap = (int32_t) text.size() + 64;
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), cap, add_special, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), -n, add_special, true);
    }
    toks.resize(std::max(0, n));
    return toks;
}

static llama_model * load_model_gpu(const std::string & path, bool vocab_only = false) {
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = vocab_only ? 0 : 999;
    mparams.vocab_only = vocab_only;
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "ERROR: failed to load model %s\n", path.c_str());
        std::exit(1);
    }
    return model;
}

static llama_context * create_target_ctx(llama_model * model, int32_t n_ctx, int32_t n_ubatch) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ubatch;
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_Q5_0;
    cparams.type_v = GGML_TYPE_Q4_0;
    cparams.offload_kqv = true;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "ERROR: failed to init target context\n");
        std::exit(1);
    }
    for (int k = 0; k < N_TAPS; ++k) {
        llama_set_embeddings_layer_inp(ctx, TARGET_LAYERS[k], true);
    }
    llama_set_embeddings_layer_inp_dev(ctx, false);
    return ctx;
}

// ============================================================================
// Mode 1: tokenize (reads length-prefixed UTF-8 strings from binary file, writes tokens)
// ============================================================================
static int run_tokenize(int argc, char ** argv) {
    const std::string model_path = get_arg(argc, argv, "--model");
    const std::string in_path    = get_arg(argc, argv, "--in");
    const std::string out_path   = get_arg(argc, argv, "--out");
    if (model_path.empty() || in_path.empty() || out_path.empty()) {
        fprintf(stderr, "Usage: --mode tokenize --model <gguf> --in <strings.bin> --out <tokens.bin>\n");
        return 1;
    }

    llama_model * model = load_model_gpu(model_path, /*vocab_only=*/true);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream fin(in_path, std::ios::binary);
    std::ofstream fout(out_path, std::ios::binary);
    if (!fin || !fout) {
        fprintf(stderr, "ERROR: failed to open %s or %s\n", in_path.c_str(), out_path.c_str());
        return 1;
    }

    uint32_t n_items = 0;
    fin.read(reinterpret_cast<char *>(&n_items), 4);
    fout.write(reinterpret_cast<const char *>(&n_items), 4);

    std::string buf;
    uint64_t total_toks = 0;
    for (uint32_t i = 0; i < n_items; ++i) {
        uint32_t len = 0;
        fin.read(reinterpret_cast<char *>(&len), 4);
        buf.resize(len);
        if (len > 0) {
            fin.read(buf.data(), len);
        }
        auto toks = tokenize_text(vocab, buf, /*add_special=*/false);
        uint32_t nt = (uint32_t) toks.size();
        total_toks += nt;
        fout.write(reinterpret_cast<const char *>(&nt), 4);
        if (nt > 0) {
            fout.write(reinterpret_cast<const char *>(toks.data()), nt * sizeof(int32_t));
        }
    }

    fprintf(stderr, "Tokenized %u strings -> %llu tokens\n", n_items, (unsigned long long) total_toks);
    llama_model_free(model);
    return 0;
}

// ============================================================================
// Mode 2: parity (runs target + DFlash2 draft via llama.cpp and dumps exact h_tap + lattice)
// ============================================================================
struct ParityStepRecord {
    int32_t pos0;
    int32_t anchor_id;
    int32_t target_next_id;
    int32_t draft_ids[3];
    int32_t cand_ids[3][SELECTOR_TOP_K];
    float   scores[3][SELECTOR_TOP_K][SELECTOR_TOP_K];
};

static int run_parity(int argc, char ** argv) {
    const std::string model_path  = get_arg(argc, argv, "--model");
    const std::string draft_path  = get_arg(argc, argv, "--draft");
    const std::string prompt_file = get_arg(argc, argv, "--prompt-file");
    const std::string out_dir     = get_arg(argc, argv, "--out-dir");
    const int32_t n_steps         = get_arg_i32(argc, argv, "--n-steps", 32);
    const int32_t n_draft         = get_arg_i32(argc, argv, "--n-draft", 3);
    const int32_t n_ctx           = get_arg_i32(argc, argv, "--n-ctx", 8192);
    const int32_t n_ubatch        = 512;

    if (model_path.empty() || draft_path.empty() || prompt_file.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: --mode parity --model <tgt> --draft <dft> --prompt-file <txt> --out-dir <dir>\n");
        return 1;
    }

    std::ifstream pf(prompt_file);
    std::string prompt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    if (prompt.empty()) {
        fprintf(stderr, "ERROR: empty prompt file %s\n", prompt_file.c_str());
        return 1;
    }

    llama_model * model_tgt = load_model_gpu(model_path, false);
    llama_model * model_dft = load_model_gpu(draft_path, false);
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context * ctx_tgt = create_target_ctx(model_tgt, n_ctx, n_ubatch);

    auto dparams = llama_context_default_params();
    dparams.n_ctx = n_ctx;
    dparams.n_batch = n_ubatch;
    dparams.n_ubatch = n_ubatch;
    dparams.n_seq_max = 1;
    dparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    dparams.offload_kqv = true;
    dparams.no_perf = true;
    dparams.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, dparams);
    if (!ctx_dft) {
        fprintf(stderr, "ERROR: failed to init draft context\n");
        return 1;
    }
    llama_set_embeddings_nextn(ctx_dft, true, false);
    llama_set_causal_attn(ctx_dft, true);

    auto prompt_toks = tokenize_text(vocab, prompt, false);
    fprintf(stderr, "[parity] prompt tokens = %zu, n_steps = %d, n_vocab = %d\n",
            prompt_toks.size(), n_steps, n_vocab);

    std::vector<int32_t> all_tokens(prompt_toks.begin(), prompt_toks.end());
    std::vector<float>   all_h_tap; // [L, 5, 2048]

    auto inject_features = [&](int32_t pos_start, int32_t n_rows, const float * h_rows) {
        const int32_t n_embd_enc = N_TAPS * N_EMBD;
        llama_batch ib = llama_batch_init(n_rows, n_embd_enc, 1);
        ib.n_tokens = n_rows;
        std::memcpy(ib.embd, h_rows, (size_t) n_rows * n_embd_enc * sizeof(float));
        for (int32_t i = 0; i < n_rows; ++i) {
            ib.pos[i]      = pos_start + i;
            ib.n_seq_id[i] = 1;
            ib.seq_id[i][0] = 0;
            ib.logits[i]   = 0;
        }
        int rc = llama_decode(ctx_dft, ib);
        llama_batch_free(ib);
        if (rc != 0) {
            fprintf(stderr, "ERROR: draft inject failed rc=%d\n", rc);
            std::exit(1);
        }
    };

    // Prefill target in chunks <= n_ubatch, extract h_tap and inject into ctx_dft
    const int32_t N = (int32_t) prompt_toks.size();
    all_h_tap.reserve((size_t) (N + n_steps) * N_TAPS * N_EMBD);
    int32_t last_logit_idx = -1;

    for (int32_t off = 0; off < N; off += n_ubatch) {
        const int32_t chunk = std::min(n_ubatch, N - off);
        llama_batch b = llama_batch_init(chunk, 0, 1);
        b.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            b.token[i]     = prompt_toks[off + i];
            b.pos[i]       = off + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (off + i == N - 1) ? 1 : 0;
        }
        if (llama_decode(ctx_tgt, b) != 0) {
            fprintf(stderr, "ERROR: target prefill failed\n");
            return 1;
        }
        llama_batch_free(b);
        last_logit_idx = chunk - 1;

        const size_t base = all_h_tap.size();
        all_h_tap.resize(base + (size_t) chunk * N_TAPS * N_EMBD);
        for (int k = 0; k < N_TAPS; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, TARGET_LAYERS[k]);
            for (int32_t i = 0; i < chunk; ++i) {
                float * dst = all_h_tap.data() + base + ((size_t) i * N_TAPS + k) * N_EMBD;
                std::memcpy(dst, layer + (size_t) i * N_EMBD, (size_t) N_EMBD * sizeof(float));
            }
        }
        inject_features(off, chunk, all_h_tap.data() + base);
    }

    auto greedy_from_logits = [&](const float * l) -> int32_t {
        return (int32_t) std::distance(l, std::max_element(l, l + n_vocab));
    };

    int32_t anchor = greedy_from_logits(llama_get_logits_ith(ctx_tgt, last_logit_idx));
    int32_t pos0   = N;
    std::vector<ParityStepRecord> steps;
    steps.reserve(n_steps);

    for (int32_t s = 0; s < n_steps; ++s) {
        // 1. Draft noise block [anchor, MASK, MASK, MASK] at [pos0 .. pos0 + n_draft]
        const int32_t B = n_draft + 1;
        llama_batch db = llama_batch_init(B, 0, 1);
        db.n_tokens = B;
        for (int32_t i = 0; i < B; ++i) {
            db.token[i]     = (i == 0) ? anchor : MASK_TOKEN_ID;
            db.pos[i]       = pos0 + i;
            db.n_seq_id[i]  = 1;
            db.seq_id[i][0] = 0;
            db.logits[i]    = 0;
        }
        if (llama_decode(ctx_dft, db) != 0) {
            fprintf(stderr, "ERROR: draft decode failed at step %d\n", s);
            return 1;
        }
        llama_batch_free(db);

        const float * lattice = llama_get_embeddings_nextn(ctx_dft);
        ParityStepRecord rec{};
        rec.pos0 = pos0;
        rec.anchor_id = anchor;

        int32_t pred = 0;
        for (int32_t i = 1; i < B; ++i) {
            const float * row = lattice + (size_t) i * N_EMBD;
            for (int32_t c = 0; c < SELECTOR_TOP_K; ++c) {
                rec.cand_ids[i - 1][c] = (int32_t) row[c];
            }
            for (int32_t p = 0; p < SELECTOR_TOP_K; ++p) {
                std::memcpy(rec.scores[i - 1][p],
                            row + SELECTOR_TOP_K + (size_t) p * SELECTOR_TOP_K,
                            SELECTOR_TOP_K * sizeof(float));
            }
            const float * sc = row + SELECTOR_TOP_K + (size_t) pred * SELECTOR_TOP_K;
            pred = (int32_t) std::distance(sc, std::max_element(sc, sc + SELECTOR_TOP_K));
            rec.draft_ids[i - 1] = (int32_t) row[pred];
        }

        // 2. Remove noise-block KV from ctx_dft at >= pos0
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos0, -1);

        // 3. Advance target by 1 token (anchor at pos0), capture h_tap, inject into ctx_dft
        all_tokens.push_back(anchor);
        llama_batch tb = llama_batch_init(1, 0, 1);
        tb.n_tokens = 1;
        tb.token[0] = anchor;
        tb.pos[0] = pos0;
        tb.n_seq_id[0] = 1;
        tb.seq_id[0][0] = 0;
        tb.logits[0] = 1;
        if (llama_decode(ctx_tgt, tb) != 0) {
            fprintf(stderr, "ERROR: target step failed at %d\n", s);
            return 1;
        }
        llama_batch_free(tb);

        const size_t base = all_h_tap.size();
        all_h_tap.resize(base + (size_t) N_TAPS * N_EMBD);
        for (int k = 0; k < N_TAPS; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, TARGET_LAYERS[k]);
            std::memcpy(all_h_tap.data() + base + (size_t) k * N_EMBD, layer, (size_t) N_EMBD * sizeof(float));
        }
        inject_features(pos0, 1, all_h_tap.data() + base);

        int32_t next_tok = greedy_from_logits(llama_get_logits_ith(ctx_tgt, 0));
        rec.target_next_id = next_tok;
        steps.push_back(rec);

        anchor = next_tok;
        pos0 += 1;
    }

    // Write parity dump files
    {
        std::ofstream ft(out_dir + "/tokens.i32", std::ios::binary);
        ft.write(reinterpret_cast<const char *>(all_tokens.data()), all_tokens.size() * sizeof(int32_t));
    }
    {
        std::ofstream fh(out_dir + "/h_tap.f32", std::ios::binary);
        fh.write(reinterpret_cast<const char *>(all_h_tap.data()), all_h_tap.size() * sizeof(float));
    }
    {
        std::ofstream fs(out_dir + "/steps.bin", std::ios::binary);
        fs.write(reinterpret_cast<const char *>(steps.data()), steps.size() * sizeof(ParityStepRecord));
    }
    {
        std::ofstream fm(out_dir + "/meta.json");
        fm << "{\n"
           << "  \"n_prompt\": " << N << ",\n"
           << "  \"n_steps\": " << n_steps << ",\n"
           << "  \"n_tokens_total\": " << all_tokens.size() << ",\n"
           << "  \"n_draft\": " << n_draft << ",\n"
           << "  \"selector_top_k\": " << SELECTOR_TOP_K << ",\n"
           << "  \"step_record_bytes\": " << sizeof(ParityStepRecord) << "\n"
           << "}\n";
    }

    fprintf(stderr, "[parity] wrote %zu tokens, %zu steps to %s\n", all_tokens.size(), steps.size(), out_dir.c_str());
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    return 0;
}

// ============================================================================
// Mode 3: harvest (prefills sequences on UD-IQ3_S, saves trailing <= max_save_len windows)
//
// Input manifest binary format:
//   uint32_t n_samples
//   For each sample:
//     uint32_t sample_id, domain_id, split_id, n_tokens
//     int32_t  tokens[n_tokens]
//     uint8_t  loss_mask[n_tokens]  (1 where token[p] should be supervised via target logits at p-1)
//
// Output shard binary format (one shard per --shard-mb MB, plus index.jsonl):
//   For each saved window:
//     uint32_t magic (0xDF190001)
//     uint32_t sample_id, domain_id, split_id
//     uint32_t pos_start   (actual starting position in full sequence)
//     uint32_t win_len     (L <= max_save_len)
//     uint32_t n_sup       (number of positions p in [1..win_len-1] with loss_mask==1)
//     uint32_t top_k       (16)
//     int32_t  tokens[win_len]
//     uint8_t  loss_mask[win_len]
//     uint16_t h_tap[win_len * 5 * 2048]     (fp16)
//     uint32_t sup_pos[n_sup]                (local index within [0..win_len-1] being predicted)
//     int32_t  teacher_ids[n_sup * top_k]    (top-k target token IDs from logits at sup_pos - 1)
//     uint16_t teacher_logits[n_sup * top_k] (fp16 top-k target logits from logits at sup_pos - 1)
// ============================================================================
static int run_harvest(int argc, char ** argv) {
    const std::string model_path    = get_arg(argc, argv, "--model");
    const std::string manifest_path = get_arg(argc, argv, "--manifest");
    const std::string out_dir       = get_arg(argc, argv, "--out-dir");
    const int32_t n_ctx             = get_arg_i32(argc, argv, "--n-ctx", 32768);
    const int32_t max_save_len      = get_arg_i32(argc, argv, "--max-save-len", 2560);
    const int32_t top_k             = get_arg_i32(argc, argv, "--top-k", 16);
    const int32_t shard_mb          = get_arg_i32(argc, argv, "--shard-mb", 2048);
    const int32_t n_ubatch          = 512;

    if (model_path.empty() || manifest_path.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: --mode harvest --model <tgt> --manifest <bin> --out-dir <dir>\n");
        return 1;
    }

    std::ifstream fin(manifest_path, std::ios::binary);
    if (!fin) {
        fprintf(stderr, "ERROR: cannot open manifest %s\n", manifest_path.c_str());
        return 1;
    }
    uint32_t n_samples = 0;
    fin.read(reinterpret_cast<char *>(&n_samples), 4);
    fprintf(stderr, "[harvest] manifest=%s samples=%u n_ctx=%d max_save_len=%d top_k=%d\n",
            manifest_path.c_str(), n_samples, n_ctx, max_save_len, top_k);

    llama_model * model_tgt = load_model_gpu(model_path, false);
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_context * ctx_tgt = create_target_ctx(model_tgt, n_ctx, n_ubatch);

    std::ofstream findex(out_dir + "/index.jsonl");
    int shard_idx = 0;
    std::ofstream fshard;
    uint64_t shard_bytes = 0;
    const uint64_t max_shard_bytes = (uint64_t) shard_mb * 1024ULL * 1024ULL;

    auto open_next_shard = [&]() {
        if (fshard.is_open()) {
            fshard.close();
        }
        char name[64];
        std::snprintf(name, sizeof(name), "shard_%04d.bin", shard_idx++);
        fshard.open(out_dir + "/" + name, std::ios::binary);
        shard_bytes = 0;
        return std::string(name);
    };
    std::string cur_shard_name = open_next_shard();

    std::vector<int32_t>  toks;
    std::vector<uint8_t>  lmask;
    std::vector<uint16_t> h_tap_fp16;
    std::vector<uint32_t> sup_pos;
    std::vector<int32_t>  teacher_ids;
    std::vector<uint16_t> teacher_logits;
    std::vector<int32_t>  chunk_logit_rows;
    std::vector<uint32_t> chunk_sup_local_pos;

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_prefill_toks = 0;
    uint64_t total_saved_toks   = 0;
    uint64_t total_sup_toks     = 0;
    uint64_t total_agree_toks   = 0;

    for (uint32_t si = 0; si < n_samples; ++si) {
        uint32_t sample_id = 0, domain_id = 0, split_id = 0, n_tokens = 0;
        fin.read(reinterpret_cast<char *>(&sample_id), 4);
        fin.read(reinterpret_cast<char *>(&domain_id), 4);
        fin.read(reinterpret_cast<char *>(&split_id), 4);
        fin.read(reinterpret_cast<char *>(&n_tokens), 4);

        toks.resize(n_tokens);
        lmask.resize(n_tokens);
        fin.read(reinterpret_cast<char *>(toks.data()), n_tokens * sizeof(int32_t));
        fin.read(reinterpret_cast<char *>(lmask.data()), n_tokens);

        if ((int32_t) n_tokens > n_ctx - 8 || n_tokens < 8) {
            continue;
        }

        const int32_t save_start = std::max<int32_t>(0, (int32_t) n_tokens - max_save_len);
        const int32_t win_len    = (int32_t) n_tokens - save_start;

        // Pre-count supervised positions in window (p in [save_start+1 .. n_tokens-1] with lmask[p]==1)
        uint32_t n_sup_expected = 0;
        for (int32_t p = save_start + 1; p < (int32_t) n_tokens; ++p) {
            if (lmask[p]) {
                n_sup_expected++;
            }
        }
        if (n_sup_expected < 4) {
            continue;
        }

        llama_memory_clear(llama_get_memory(ctx_tgt), false);

        h_tap_fp16.resize((size_t) win_len * N_TAPS * N_EMBD);
        sup_pos.clear();
        sup_pos.reserve(n_sup_expected);
        teacher_ids.clear();
        teacher_ids.reserve((size_t) n_sup_expected * top_k);
        teacher_logits.clear();
        teacher_logits.reserve((size_t) n_sup_expected * top_k);

        bool ok = true;
        for (int32_t off = 0; off < (int32_t) n_tokens; off += n_ubatch) {
            const int32_t chunk = std::min<int32_t>(n_ubatch, (int32_t) n_tokens - off);
            llama_batch b = llama_batch_init(chunk, 0, 1);
            b.n_tokens = chunk;
            chunk_logit_rows.clear();
            chunk_sup_local_pos.clear();

            for (int32_t i = 0; i < chunk; ++i) {
                const int32_t gpos = off + i;
                b.token[i]     = toks[gpos];
                b.pos[i]       = gpos;
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = 0;
                // logits at gpos predict token at gpos + 1
                const bool need_logit = (gpos + 1 < (int32_t) n_tokens) &&
                                        (gpos + 1 >= save_start + 1) &&
                                        (lmask[gpos + 1] != 0);
                b.logits[i] = need_logit ? 1 : 0;
                if (need_logit) {
                    chunk_logit_rows.push_back(i);
                    chunk_sup_local_pos.push_back((uint32_t) (gpos + 1 - save_start));
                }
            }

            if (llama_decode(ctx_tgt, b) != 0) {
                fprintf(stderr, "WARN: llama_decode failed on sample %u at off=%d\n", sample_id, off);
                llama_batch_free(b);
                ok = false;
                break;
            }
            llama_batch_free(b);

            // Copy h_tap for tokens overlapping [save_start, n_tokens)
            const int32_t copy_beg = std::max<int32_t>(0, save_start - off);
            if (copy_beg < chunk) {
                for (int k = 0; k < N_TAPS; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, TARGET_LAYERS[k]);
                    #pragma omp parallel for schedule(static)
                    for (int32_t i = copy_beg; i < chunk; ++i) {
                        const int32_t local_idx = (off + i) - save_start;
                        const float * src = layer + (size_t) i * N_EMBD;
                        uint16_t * dst = h_tap_fp16.data() + ((size_t) local_idx * N_TAPS + k) * N_EMBD;
                        for (int32_t d = 0; d < N_EMBD; ++d) {
                            dst[d] = ggml_fp32_to_fp16(src[d]);
                        }
                    }
                }
            }

            // Extract top-k target logits in parallel across rows in this chunk
            const size_t n_rows_logit = chunk_logit_rows.size();
            if (n_rows_logit > 0) {
                const size_t prev_n = sup_pos.size();
                sup_pos.resize(prev_n + n_rows_logit);
                teacher_ids.resize((prev_n + n_rows_logit) * top_k);
                teacher_logits.resize((prev_n + n_rows_logit) * top_k);

                // Ensure llama_get_logits_ith is called on main thread (pointers only)
                std::vector<const float *> logit_ptrs(n_rows_logit);
                for (size_t r = 0; r < n_rows_logit; ++r) {
                    logit_ptrs[r] = llama_get_logits_ith(ctx_tgt, chunk_logit_rows[r]);
                    sup_pos[prev_n + r] = chunk_sup_local_pos[r];
                }

                #pragma omp parallel for schedule(static)
                for (size_t r = 0; r < n_rows_logit; ++r) {
                    extract_topk(logit_ptrs[r], n_vocab, top_k,
                                 teacher_ids.data() + (prev_n + r) * top_k,
                                 teacher_logits.data() + (prev_n + r) * top_k,
                                 nullptr);
                }
            }
        }

        if (!ok) {
            continue;
        }

        // Check top-1 agreement of target logits vs sequence tokens (diagnostic)
        for (size_t r = 0; r < sup_pos.size(); ++r) {
            if (teacher_ids[r * top_k] == toks[save_start + sup_pos[r]]) {
                total_agree_toks++;
            }
        }

        const uint32_t n_sup = (uint32_t) sup_pos.size();
        const uint64_t rec_bytes =
            8 * sizeof(uint32_t) +
            (uint64_t) win_len * sizeof(int32_t) +
            (uint64_t) win_len * sizeof(uint8_t) +
            (uint64_t) win_len * N_TAPS * N_EMBD * sizeof(uint16_t) +
            (uint64_t) n_sup * sizeof(uint32_t) +
            (uint64_t) n_sup * top_k * sizeof(int32_t) +
            (uint64_t) n_sup * top_k * sizeof(uint16_t);

        if (shard_bytes > 0 && shard_bytes + rec_bytes > max_shard_bytes) {
            cur_shard_name = open_next_shard();
        }
        const uint64_t offset_in_shard = shard_bytes;

        const uint32_t magic = 0xDF190001u;
        const uint32_t hdr[8] = {
            magic, sample_id, domain_id, split_id,
            (uint32_t) save_start, (uint32_t) win_len, n_sup, (uint32_t) top_k
        };
        fshard.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        fshard.write(reinterpret_cast<const char *>(toks.data() + save_start), (size_t) win_len * sizeof(int32_t));
        fshard.write(reinterpret_cast<const char *>(lmask.data() + save_start), (size_t) win_len);
        fshard.write(reinterpret_cast<const char *>(h_tap_fp16.data()), h_tap_fp16.size() * sizeof(uint16_t));
        fshard.write(reinterpret_cast<const char *>(sup_pos.data()), sup_pos.size() * sizeof(uint32_t));
        fshard.write(reinterpret_cast<const char *>(teacher_ids.data()), teacher_ids.size() * sizeof(int32_t));
        fshard.write(reinterpret_cast<const char *>(teacher_logits.data()), teacher_logits.size() * sizeof(uint16_t));
        shard_bytes += rec_bytes;

        findex << "{\"shard\":\"" << cur_shard_name
               << "\",\"offset\":" << offset_in_shard
               << ",\"bytes\":" << rec_bytes
               << ",\"sample_id\":" << sample_id
               << ",\"domain\":" << domain_id
               << ",\"split\":" << split_id
               << ",\"pos_start\":" << save_start
               << ",\"win_len\":" << win_len
               << ",\"n_sup\":" << n_sup
               << ",\"seq_len\":" << n_tokens
               << "}\n";

        total_prefill_toks += n_tokens;
        total_saved_toks   += win_len;
        total_sup_toks     += n_sup;

        if ((si + 1) % 25 == 0 || si + 1 == n_samples) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr,
                    "[harvest] %u/%u | prefill=%llu (%.0f tok/s) | saved=%llu | sup=%llu | tgt_top1_match=%.1f%%\n",
                    si + 1, n_samples,
                    (unsigned long long) total_prefill_toks,
                    total_prefill_toks / std::max(sec, 1e-6),
                    (unsigned long long) total_saved_toks,
                    (unsigned long long) total_sup_toks,
                    100.0 * total_agree_toks / std::max<uint64_t>(total_sup_toks, 1));
            findex.flush();
        }
    }

    fshard.close();
    findex.close();
    llama_free(ctx_tgt);
    llama_model_free(model_tgt);
    return 0;
}

int main(int argc, char ** argv) {
    llama_backend_init();
    const std::string mode = get_arg(argc, argv, "--mode");
    int rc = 0;
    if (mode == "tokenize") {
        rc = run_tokenize(argc, argv);
    } else if (mode == "parity") {
        rc = run_parity(argc, argv);
    } else if (mode == "harvest") {
        rc = run_harvest(argc, argv);
    } else {
        fprintf(stderr, "Usage: dflash2_harvest --mode <tokenize|parity|harvest> ...\n");
        rc = 1;
    }
    llama_backend_free();
    return rc;
}
