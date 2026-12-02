// Read batches of token IDs and return A/B/tie probabilities over a line protocol.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;
constexpr int token_budget = 8192;
constexpr int sequence_limit = 8;
constexpr int token_limit = 1536;

double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

struct Head {
    int width;
    std::vector<float> weights;
    std::array<float, 3> bias;

    Head(const char * file, int n_embd) : width(n_embd), weights(3 * n_embd) {
        std::ifstream in(file, std::ios::binary);
        uint32_t stored_width = 0;
        in.read(reinterpret_cast<char *>(&stored_width), sizeof(stored_width));
        in.read(reinterpret_cast<char *>(weights.data()), weights.size() * sizeof(float));
        in.read(reinterpret_cast<char *>(bias.data()), bias.size() * sizeof(float));
        if (!in || stored_width != static_cast<uint32_t>(width) || in.peek() != EOF) {
            throw std::runtime_error("classification head has invalid shape or data");
        }
    }

    std::array<double, 3> probabilities(const float * embedding) const {
        std::array<double, 3> p;
        for (int label = 0; label < 3; ++label) {
            double logit = bias[label];
            for (int d = 0; d < width; ++d) {
                logit += static_cast<double>(embedding[d]) * weights[label * width + d];
            }
            p[label] = logit;
        }
        const double peak = *std::max_element(p.begin(), p.end());
        double sum = 0.0;
        for (double & x : p) {
            x = std::exp(x - peak);
            sum += x;
        }
        if (!std::isfinite(sum) || sum <= 0.0) {
            throw std::runtime_error("non-finite native classification probabilities");
        }
        for (double & x : p) {
            x /= sum;
        }
        return p;
    }
};

struct Batch {
    llama_batch value = llama_batch_init(token_budget, 0, 1);
    ~Batch() { llama_batch_free(value); }
};

int score(const char * base, const char * adapter_path, const char * classification_head, const char * backend_dir,
          int physical_microbatch) {
    const auto started = clock_type::now();
    ggml_backend_load_all_from_path(backend_dir);
    if (ggml_backend_dev_by_name("CUDA0") == nullptr) {
        const auto plugin = std::filesystem::path(backend_dir) / "libggml-cuda.so";
        ggml_backend_load(plugin.string().c_str());
    }
    llama_backend_init();
    if (!llama_supports_gpu_offload() || ggml_backend_dev_by_name("CUDA0") == nullptr) {
        std::cerr << "Registered devices:";
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            std::cerr << ' ' << ggml_backend_dev_name(ggml_backend_dev_get(i));
        }
        std::cerr << '\n';
        throw std::runtime_error("the PrismML CUDA backend did not register CUDA0");
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = -1;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    Model model(llama_model_load_from_file(base, model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("the pinned Prism model could not be loaded");
    }
    using Adapter = std::unique_ptr<llama_adapter_lora, decltype(&llama_adapter_lora_free)>;
    Adapter adapter(llama_adapter_lora_init(model.get(), adapter_path), llama_adapter_lora_free);
    if (!adapter) {
        throw std::runtime_error("the converted rank-16 LoRA could not be loaded");
    }
    Head head(classification_head, llama_model_n_embd(model.get()));
    auto params = llama_context_default_params();
    params.n_ctx = token_budget;
    params.n_batch = token_budget;
    params.n_ubatch = physical_microbatch;
    params.n_seq_max = sequence_limit;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    params.kv_unified = true;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
    Context context(llama_init_from_model(model.get(), params), llama_free);
    llama_adapter_lora * lora = adapter.get();
    float scale = 1.0f;
    if (!context || llama_set_adapters_lora(context.get(), &lora, 1, &scale) != 0) {
        throw std::runtime_error("could not initialize the classifier context and LoRA");
    }
    Batch buffer;
    std::cout << std::setprecision(12) << "READY " << elapsed(started) << '\n' << std::flush;
    for (int count = 0; std::cin >> count && count != 0;) {
        if (count < 1 || count > sequence_limit) {
            throw std::runtime_error("invalid native batch sequence count");
        }
        auto & batch = buffer.value;
        batch.n_tokens = 0;
        std::array<int32_t, sequence_limit> last{};
        for (int seq = 0; seq < count; ++seq) {
            int length = 0;
            if (!(std::cin >> length) || length < 1 || length > token_limit || batch.n_tokens + length > token_budget) {
                throw std::runtime_error("invalid native batch token length");
            }
            for (int position = 0; position < length; ++position) {
                const int slot = batch.n_tokens++;
                if (!(std::cin >> batch.token[slot])) {
                    throw std::runtime_error("incomplete native batch token IDs");
                }
                batch.pos[slot] = position;
                batch.n_seq_id[slot] = 1;
                batch.seq_id[slot][0] = seq;
                batch.logits[slot] = position + 1 == length;
            }
            last[seq] = batch.n_tokens - 1;
        }
        const auto begin = clock_type::now();
        llama_memory_clear(llama_get_memory(context.get()), true);
        if (llama_decode(context.get(), batch) != 0) {
            throw std::runtime_error("llama_decode failed on the frozen token IDs");
        }
        std::array<std::array<double, 3>, sequence_limit> predictions;
        for (int seq = 0; seq < count; ++seq) {
            const auto * hidden = llama_get_embeddings_ith(context.get(), last[seq]);
            if (!hidden) {
                throw std::runtime_error("missing last-token embedding");
            }
            predictions[seq] = head.probabilities(hidden);
        }
        const double seconds = elapsed(begin);
        std::cout << "BATCH " << count << ' ' << seconds << '\n';
        for (int seq = 0; seq < count; ++seq) {
            const auto & p = predictions[seq];
            std::cout << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
        }
        std::cout << std::flush;
    }
    return 0;
}
}

int main(int argc, char ** argv) {
    try {
        if (argc != 5 && argc != 6) {
            throw std::runtime_error("usage: native_classifier base.gguf adapter.gguf head.bin backend_dir [512|1024]");
        }
        const std::string microbatch = argc == 6 ? argv[5] : "512";
        if (microbatch != "512" && microbatch != "1024") {
            throw std::runtime_error("physical microbatch must be 512 or 1024 tokens");
        }
        return score(argv[1], argv[2], argv[3], argv[4], std::stoi(microbatch));
    } catch (const std::exception & error) {
        std::cerr << "native classifier: " << error.what() << '\n';
        return 1;
    }
}
