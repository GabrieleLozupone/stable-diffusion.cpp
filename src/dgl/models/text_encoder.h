#ifndef __SD_DGL_MODELS_TEXT_ENCODER_H__
#define __SD_DGL_MODELS_TEXT_ENCODER_H__

#include <functional>
#include <string>
#include <vector>

#include "core/media.h"
#include "core/tensor.hpp"
#include "dgl/models/fwd.h"
#include "dgl/models/model_runtime.h"
#include "tokenizers/tokenizer_config.h"

class ConditioningCache;
struct ConditionerParams;
struct SDCondition;

namespace sd::dgl::models {
    struct TextEncoderLoadParams {
        ModelLoadParams model;
        TokenizerConfig tokenizer;
        std::string vision_path;
        std::string projection_path;
        std::string connectors_path;
        std::string t5_path;
        std::string clip_l_path;
        std::string clip_g_path;
    };

    // One chat turn for the LLM a text encoder encodes prompts with (e.g. a prompt enhancer on
    // Qwen-Image 2.1's Qwen3-VL), generated without loading a second model.
    struct TextGenerationRequest {
        std::string system_prompt;     // empty: no system turn
        std::string prompt;
        std::vector<sd::Image> images;  // shown before the prompt, labelled <image1>, ... when several
        int image_max_pixels   = 0;    // 0: images as given, rounded to the vision patch grid
        int max_tokens         = 512;
        float temperature      = 0.f;  // <= 0: greedy
        float top_p            = 1.f;  // >= 1: off
        int top_k              = 0;    // <= 0: off
        float presence_penalty = 0.f;  // subtracted from tokens already generated
        int64_t seed           = -1;   // < 0: random
    };

    enum class TextFinishReason {
        Stop,       // end-of-turn token
        Length,     // max_tokens reached
        Cancelled,  // the piece callback returned false, or the cancel check fired
    };

    struct TextGenerationResult {
        std::string text;
        int64_t seed         = 0;
        int prompt_tokens    = 0;
        int generated_tokens = 0;
        TextFinishReason finish_reason = TextFinishReason::Stop;
        float prepare_s = 0.f;  // LM head and memory planning
        float image_s   = 0.f;  // vision encoder
        float prefill_s = 0.f;  // prompt processing up to the first token
        float decode_s  = 0.f;  // the remaining tokens
    };

    class TextEncoder final : public Model {
        ModelRuntime runtime_;
        TokenizerConfig tokenizer_;

        bool refresh_weights() override { return runtime_.refresh_weights(); }
        bool attach_loras() override { return runtime_.attach_loras(); }
        bool build_variant(const Model& source, ModelLoader loader) override {
            const auto& base = static_cast<const TextEncoder&>(source);
            tokenizer_       = base.tokenizer_;
            return runtime_.build_variant(base.runtime_, std::move(loader));
        }

        std::unique_ptr<ConditioningCache> conditioning_cache_;

        bool build_runners();
        void invalidate_cached_state() override;

    public:
        SDVersion version() const { return runtime_.version; }
        std::shared_ptr<Conditioner> cond_stage_model;

        TextEncoder(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends);
        ~TextEncoder() override;
        bool init(TextEncoderLoadParams params);
        void set_conditioning_cache_size(size_t capacity);
        bool supports_prompt_images() const;
        size_t max_reference_images() const;
        bool supports_multimodal_prompt() const;
        bool supports_textual_inversion() const;
        SDCondition get_learned_condition(const ConditionerParams& params);
        PhotoMakerPrompt encode_photomaker_prompt(ConditionerParams params, const Tensor<float>& tokens);

        bool supports_text_generation() const;
        // on_piece receives the text in complete UTF-8 pieces; it and cancelled may stop the generation by
        // returning false and true. Throws std::runtime_error on failure.
        TextGenerationResult generate_text(const TextGenerationRequest& request,
                                           const std::function<bool(const std::string&)>& on_piece,
                                           const std::function<bool()>& cancelled);
    };
}

#endif  // __SD_DGL_MODELS_TEXT_ENCODER_H__
