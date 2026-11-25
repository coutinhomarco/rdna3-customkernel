// Capture target-model next-token logits near the middle and end of one continuous context.
#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char ** argv) try {
    if (argc != 6) throw std::runtime_error("usage: capture MODEL CORPUS WINDOW OUTPUT_DIRECTORY MICROBATCH");
    const int window = std::stoi(argv[3]);
    constexpr int batch_size = 512;
    if (window < 2048 || window > 131072 || window % (2 * batch_size) != 0)
        throw std::runtime_error("window must be 2048..131072 and a multiple of 1024");
    const int microbatch=std::stoi(argv[5]);
    if (microbatch != 256 && microbatch != 512) throw std::runtime_error("expected a 256- or 512-token microbatch");
    const fs::path out = argv[4];
    if (!fs::create_directory(out)) throw std::runtime_error("output directory already exists");
    std::ifstream input(argv[2], std::ios::binary);
    if (!input) throw std::runtime_error("cannot open corpus");
    const std::string corpus{std::istreambuf_iterator<char>(input), {}};

    llama_backend_init();
    auto device = ggml_backend_dev_by_name("ROCm0");
    if (!device) throw std::runtime_error("ROCm0 is unavailable");
    ggml_backend_dev_t devices[] = {device, nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("cannot open model");
    const auto * vocab = llama_model_get_vocab(model);
    const int size = -llama_tokenize(vocab, corpus.data(), corpus.size(), nullptr, 0, true, false);
    if (size < window) throw std::runtime_error("corpus shorter than requested window");
    std::vector<llama_token> tokens(size);
    if (llama_tokenize(vocab, corpus.data(), corpus.size(), tokens.data(), size, true, false) != size)
        throw std::runtime_error("token count mismatch");
    auto params = llama_context_default_params();
    params.n_ctx = window;
    params.n_batch = batch_size;
    params.n_ubatch = microbatch;
    params.n_threads = params.n_threads_batch = 8;
    params.n_seq_max = 1;
    params.type_k = GGML_TYPE_Q5_0;
    params.type_v = GGML_TYPE_Q4_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) throw std::runtime_error("cannot allocate context");
    auto * batch = llama_batch_ext_init(ctx);
    const uint32_t vocab_size = llama_vocab_n_tokens(vocab);
    // Each sampled row predicts the following observed token in the same text.
    // The final context token has no following token within that checkpoint.
    const uint32_t scored = batch_size - 1;
    for (int start = 0; start < window; start += batch_size) {
        const int end = start + batch_size;
        const bool capture = end == window / 2 || end == window;
        llama_batch_ext_clear(batch);
        for (int i = 0; i < batch_size; ++i) {
            const llama_pos pos = start + i;
            const int idx = llama_batch_ext_add_token(batch, 0, tokens[pos]);
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, capture && i < int(scored));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("decode failed");
        if (capture) {
            std::ofstream file(out / (std::to_string(end) + ".bin"), std::ios::binary);
            const uint32_t header[] = {vocab_size, scored, uint32_t(end)};
            file.write(reinterpret_cast<const char *>(header), sizeof(header));
            file.write(reinterpret_cast<const char *>(tokens.data() + start + 1), scored * sizeof(llama_token));
            for (int i = 0; i < int(scored); ++i) {
                const float * logits = llama_get_logits_ith(ctx, i);
                if (!logits) throw std::runtime_error("missing requested logit row");
                file.write(reinterpret_cast<const char *>(logits), sizeof(float) * vocab_size);
            }
            file.close();
            if (!file) throw std::runtime_error("failed writing captured logits");
            std::fprintf(stderr, "scored %u tokens ending at %d\n", scored, end);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
