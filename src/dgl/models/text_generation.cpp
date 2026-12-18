#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <random>
#include <set>
#include <stdexcept>

#include "conditioning/conditioner.h"
#include "core/util.h"
#include "dgl/models/text_encoder.h"
#include "model/te/llm.hpp"
#include "runtime/text_sampler.h"
#include "tokenizers/tokenizer.h"

namespace sd::dgl::models {

    namespace {

        // Prompt plus generated tokens; the KV cache costs ~144 KB per token on Qwen3-VL 8B.
        constexpr int64_t TEXT_GEN_MAX_CONTEXT = 16384;

        using text_clock = std::chrono::steady_clock;

        float seconds_since(text_clock::time_point t0) {
            return std::chrono::duration<float>(text_clock::now() - t0).count();
        }

        // The chat template and the image layout below are Qwen3-VL's; other LLMs are untested.
        LLM::LLMRunner* text_generation_llm(Conditioner* conditioner) {
            if (conditioner == nullptr || conditioner->text_generation_tokenizer() == nullptr) {
                return nullptr;
            }
            auto* llm = conditioner->text_generation_llm();
            if (llm == nullptr || llm->config.arch != LLM::LLMArch::QWEN3_VL || !llm->supports_kv_cache()) {
                return nullptr;
            }
            return llm;
        }

        // Size the vision tower sees: a multiple of the merged patch, scaled down to max_pixels if set.
        void vision_size(int width, int height, int factor, int max_pixels, int& out_w, int& out_h) {
            if (max_pixels > 0 && static_cast<double>(width) * height > max_pixels) {
                const double scale = std::sqrt(static_cast<double>(max_pixels) / (static_cast<double>(width) * height));
                out_w              = std::max(factor, static_cast<int>(std::floor(width * scale / factor)) * factor);
                out_h              = std::max(factor, static_cast<int>(std::floor(height * scale / factor)) * factor);
                return;
            }
            out_w = std::max(factor, static_cast<int>(std::lround(static_cast<double>(width) / factor)) * factor);
            out_h = std::max(factor, static_cast<int>(std::lround(static_cast<double>(height) / factor)) * factor);
        }

        // RGB in [-1, 1], alpha composited on white like the Qwen-Image 2.1 conditioner.
        sd::Tensor<float> vision_input(const sd::Image& image, int width, int height) {
            sd::Tensor<float> src = sd_image_to_tensor(image, width, height);
            const int64_t pixels  = static_cast<int64_t>(width) * height;
            const int64_t ch      = src.shape()[2];
            sd::Tensor<float> rgb({width, height, 3, 1});
            for (int64_t p = 0; p < pixels; ++p) {
                const float alpha = ch == 4 ? src[p + 3 * pixels] : 1.f;
                for (int c = 0; c < 3; ++c) {
                    const float v       = src[p + std::min<int64_t>(c, ch - 1) * pixels];
                    rgb[p + c * pixels] = 2.f * (v * alpha + 1.f - alpha) - 1.f;
                }
            }
            return rgb;
        }

    }

    bool TextEncoder::supports_text_generation() const {
        return text_generation_llm(cond_stage_model.get()) != nullptr;
    }

    TextGenerationResult TextEncoder::generate_text(const TextGenerationRequest& request,
                                                    const std::function<bool(const std::string&)>& on_piece,
                                                    const std::function<bool()>& cancelled) {
        if (request.max_tokens <= 0) {
            throw std::runtime_error("max_tokens must be positive");
        }
        for (size_t i = 0; i < request.images.size(); ++i) {
            const auto& image = request.images[i];
            if (image.data == nullptr || image.width == 0 || image.height == 0 || image.channel == 0 || image.channel > 4) {
                throw std::runtime_error("invalid image " + std::to_string(i));
            }
        }
        Model::ExecutionScope scope(*this);
        scope.require_ready();
        LLM::LLMRunner* llm = text_generation_llm(cond_stage_model.get());
        if (llm == nullptr) {
            throw std::runtime_error("text generation needs a Qwen3-VL text encoder");
        }
        Tokenizer& tokenizer = *cond_stage_model->text_generation_tokenizer();
        if (!request.images.empty() && !llm->enable_vision) {
            throw std::runtime_error("images need the Qwen3-VL vision weights (--llm_vision or a combined encoder)");
        }

        TextGenerationResult res;
        const auto t_start = text_clock::now();

        std::set<int32_t> stop_tokens;
        for (const char* special : {"<|im_end|>", "<|endoftext|>"}) {
            std::vector<int> id;
            if (!tokenizer.encode(special, id) || id.size() != 1) {
                throw std::runtime_error(std::string("the tokenizer has no ") + special + " token");
            }
            stop_tokens.insert(id[0]);
        }

        // Chat template with one <|image_pad|> per image, which the LLM replaces with all of the image's
        // embeddings; indices count the expanded sequence. Image token counts are known from the sizes
        // before running the vision tower.
        const int patch  = llm->config.vision.patch_size;
        const int factor = patch * llm->config.vision.spatial_merge_size;
        std::string prompt;
        if (!request.system_prompt.empty()) {
            prompt += "<|im_start|>system\n" + request.system_prompt + "<|im_end|>\n";
        }
        prompt += "<|im_start|>user\n";
        std::vector<std::pair<int, int>> sizes;
        std::vector<int> embed_index;
        int image_extra_tokens = 0;
        for (size_t i = 0; i < request.images.size(); ++i) {
            const auto& image = request.images[i];
            int w = 0, h = 0;
            vision_size(static_cast<int>(image.width), static_cast<int>(image.height), factor, request.image_max_pixels, w, h);
            if (request.images.size() > 1) {
                prompt += (i == 0 ? "" : " ") + std::string("<image") + std::to_string(i + 1) + ">";
            }
            prompt += "<|vision_start|>";
            std::vector<int> prefix;
            if (!tokenizer.encode(prompt, prefix)) {
                throw std::runtime_error("failed to tokenize the prompt");
            }
            embed_index.push_back(static_cast<int>(prefix.size()) + image_extra_tokens);
            sizes.emplace_back(w, h);
            image_extra_tokens += (w / factor) * (h / factor) - 1;
            prompt += "<|image_pad|><|vision_end|>";
        }
        prompt += request.prompt + "<|im_end|>\n<|im_start|>assistant\n";
        std::vector<int> ids;
        if (!tokenizer.encode(prompt, ids) || ids.empty()) {
            throw std::runtime_error("failed to tokenize the prompt");
        }
        const int64_t prompt_tokens = static_cast<int64_t>(ids.size()) + image_extra_tokens;
        const int64_t n_ctx         = prompt_tokens + request.max_tokens;
        if (n_ctx > TEXT_GEN_MAX_CONTEXT) {
            throw std::runtime_error("prompt (" + std::to_string(prompt_tokens) + " tokens) + max_tokens (" +
                                     std::to_string(request.max_tokens) + ") exceeds the " +
                                     std::to_string(TEXT_GEN_MAX_CONTEXT) + "-token text generation limit");
        }
        res.prompt_tokens = static_cast<int>(prompt_tokens);

        // Only text generation uses the LM head: it is created and registered on first use, so prompt
        // encoding (and --eager-load) never loads it.
        if (!llm->model.has_lm_head()) {
            std::map<std::string, ggml_tensor*> head;
            const auto mode = runtime_.backend_manager.params_backend_is_disk(runtime_.module) ? ModelManager::ResidencyMode::Disk
                                                                                            : ModelManager::ResidencyMode::ParamBackend;
            if (!llm->init_lm_head(model_weights->loader().get_tensor_storage_map(), "text_encoders.llm", head) ||
                !model_weights->register_param_tensors(runtime_.component, head, mode, runtime_.backend_for(), runtime_.params_backend_for())) {
                throw std::runtime_error("failed to create the LM head");
            }
        }
        res.prepare_s = seconds_since(t_start);

        LLM::ImageEmbeds image_embeds;
        LLM::DeepStackImageEmbeds deepstack;
        std::vector<LLM::ImageGrid> grids;
        const auto t_image = text_clock::now();
        for (size_t i = 0; i < request.images.size(); ++i) {
            const auto [w, h] = sizes[i];
            auto outputs      = llm->encode_image_outputs(n_threads, vision_input(request.images[i], w, h), false);
            const int count   = (w / factor) * (h / factor);
            if (outputs.size() < 2 || outputs[0].shape()[1] != count) {
                llm->runner_end();
                throw std::runtime_error("failed to encode image " + std::to_string(i));
            }
            image_embeds.emplace_back(embed_index[i], std::move(outputs[0]));
            deepstack.resize(outputs.size() - 1);
            for (size_t layer = 1; layer < outputs.size(); ++layer) {
                deepstack[layer - 1].emplace_back(embed_index[i], std::move(outputs[layer]));
            }
            grids.push_back({embed_index[i], count, h / patch, w / patch});
        }
        res.image_s = request.images.empty() ? 0.f : seconds_since(t_image);

        res.seed = request.seed >= 0 ? request.seed : static_cast<int64_t>(std::random_device{}() & 0x7fffffff);
        sd::text::SamplingParams sampling;
        sampling.temperature      = request.temperature;
        sampling.top_p            = request.top_p;
        sampling.top_k            = request.top_k;
        sampling.presence_penalty = request.presence_penalty;
        sd::text::Sampler sampler(sampling, static_cast<uint64_t>(res.seed));

        TokenStreamDecoder stream(tokenizer, true);
        bool stopped_by_caller = false;
        auto emit              = [&](const std::string& piece) {
            if (piece.empty()) {
                return true;
            }
            res.text += piece;
            return !on_piece || on_piece(piece);
        };
        // Decode time runs from the first to the last token, so it leaves out releasing the KV cache.
        auto t_decode    = text_clock::now();
        auto t_last      = t_decode;
        bool first_token = true;
        auto on_token    = [&](int32_t token, const sd::Tensor<float>&) {
            t_last = text_clock::now();
            if (first_token) {
                res.prefill_s = std::chrono::duration<float>(t_last - t_decode).count();
                t_decode      = t_last;
                first_token   = false;
            }
            if (stop_tokens.count(token)) {
                return true;
            }
            if ((cancelled && cancelled()) || !emit(stream.push(token))) {
                stopped_by_caller = true;
                return false;
            }
            return true;
        };
        // After the vision tower, which keeps running on the compute backend alone.
        struct CpuLayersScope {
            LLM::LLMRunner* llm;
            ~CpuLayersScope() { llm->release_cpu_layers(); }
        } cpu_layers{llm};
        llm->runner_end();
        llm->fit_text_generation(runtime_.params_backend_for(), n_ctx);
        std::vector<int32_t> tokens;
        const bool ok = llm->generate(n_threads, sd::Tensor<int32_t>::from_vector(ids), image_embeds, deepstack, grids,
                                      request.max_tokens, stop_tokens, tokens, &sampler, on_token);
        res.decode_s  = std::chrono::duration<float>(t_last - t_decode).count();
        if (!ok) {
            throw std::runtime_error("text generation failed after " + std::to_string(tokens.size()) + " tokens");
        }
        if (!stopped_by_caller && !emit(stream.flush())) {
            stopped_by_caller = true;
        }
        const bool stopped   = !tokens.empty() && stop_tokens.count(tokens.back());
        res.generated_tokens = static_cast<int>(tokens.size()) - (stopped ? 1 : 0);
        res.finish_reason    = stopped_by_caller ? TextFinishReason::Cancelled : stopped ? TextFinishReason::Stop
                                                                                         : TextFinishReason::Length;
        LOG_INFO("text generation: %d prompt tokens, %d generated in %.2fs (prefill %.2fs, %.1f tok/s), seed %" PRId64,
                 res.prompt_tokens, res.generated_tokens, seconds_since(t_start), res.prefill_s,
                 res.decode_s > 0 ? (tokens.size() - 1) / res.decode_s : 0.0, res.seed);
        return res;
    }

}  // namespace sd::dgl::models
