#include <cstdlib>
#include <cstring>

#include "api/api.h"
#include "api/generation.h"
#include "api/generation_program.h"
#include "api/tensor.h"
#include "core/file_access.h"
#include "dgl/executor.h"
#include "dgl/models/text_encoder.h"
#include "dgl/run_plan.h"

namespace {
    // Only Qwen-Image 2.1's Qwen3-VL text encoder is tested with text generation.
    bool text_generation_family(SDVersion version) {
        return version == VERSION_QWEN_IMAGE_2_1;
    }

    sd_text_finish_reason_t finish_reason(sd::dgl::models::TextFinishReason reason) {
        switch (reason) {
            case sd::dgl::models::TextFinishReason::Stop:
                return SD_TEXT_FINISH_STOP;
            case sd::dgl::models::TextFinishReason::Length:
                return SD_TEXT_FINISH_LENGTH;
            default:
                return SD_TEXT_FINISH_CANCELLED;
        }
    }
}

void sd_text_gen_params_init(sd_text_gen_params_t* params) {
    if (params == nullptr) {
        return;
    }
    *params                  = {};
    params->prompt           = "";
    params->max_tokens       = 512;
    params->temperature      = 0.f;
    params->top_p            = 1.f;
    params->top_k            = 0;
    params->presence_penalty = 0.f;
    params->seed             = -1;
}

bool sd_ctx_supports_text_generation(sd_ctx_t* context) {
    bool supported = false;
    sd::api::call([&] {
        if (!context || !context->engine)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "context is required");
        auto& engine = *context->engine;
        std::lock_guard<std::recursive_mutex> lock(engine.mutex);
        const auto& settings = engine.model.config.context;
        const bool has_llm   = (settings.llm_path && *settings.llm_path) || (settings.model_path && *settings.model_path);
        supported            = has_llm && text_generation_family(engine.model.definition(engine).version);
        sd::api::clear_error();
        return SD_STATUS_OK;
    },
                  SD_STATUS_LOAD_FAILED);
    return supported;
}

sd_status_t sd_generate_text(sd_ctx_t* context,
                             const sd_text_gen_params_t* params,
                             sd_text_cb_t on_piece,
                             void* data,
                             sd_text_gen_result_t* result,
                             char** text_out) {
    if (text_out)
        *text_out = nullptr;
    if (result)
        *result = {};
    return sd::api::call([&] {
        if (!context || !context->engine || !params || !text_out)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "context, params and text_out are required");
        if (!params->prompt)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, "prompt", "is required");
        if (params->image_count > 0 && !params->images)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, "images", "are missing");
        auto& engine = *context->engine;
        sd::api::GenerationRun run(engine);
        sd::FileAccessScope access(engine.execution.file_access);
        if (!text_generation_family(engine.model.definition(engine).version))
            return sd::api::error(SD_STATUS_UNSUPPORTED, nullptr, "the model's text encoder does not support text generation");

        sd::dgl::models::TextGenerationRequest request;
        request.system_prompt    = params->system_prompt ? params->system_prompt : "";
        request.prompt           = params->prompt;
        request.image_max_pixels = params->image_max_pixels;
        request.max_tokens       = params->max_tokens;
        request.temperature      = params->temperature;
        request.top_p            = params->top_p;
        request.top_k            = params->top_k;
        request.presence_penalty = params->presence_penalty;
        request.seed             = params->seed;
        for (size_t i = 0; i < params->image_count; ++i) {
            if (!params->images[i])
                return sd::api::error(SD_STATUS_INVALID_ARGUMENT, "images", "contain a null tensor");
            request.images.push_back(sd::api::image_view(*params->images[i]));
        }

        // The text encoder is loaded like an image program loads it, so an encoder already in memory is reused.
        const auto source    = sd::api::text_encoder_program_source(engine);
        auto program         = sd::dgl::compile(source, sd::dgl::operations(), false);
        const auto& resource = program.resources.at(0);
        auto arguments       = resource.arguments;
        sd::dgl::RunEvents events(sd::dgl::RunCallbacks{});
        sd::dgl::RunEventsScope scope(events);
        sd::dgl::RunState state{engine.execution, events};
        sd::dgl::RunPlan plan(program, state);
        auto encoder = plan.load_resource(resource.expression, *resource.operation, arguments).as<sd::dgl::models::TextEncoder>();
        engine.check_cancelled();

        auto piece = [&](const std::string& text) {
            return on_piece == nullptr || on_piece(text.c_str(), data);
        };
        auto cancelled = [&] {
            return engine.cancellation.load(std::memory_order_relaxed) == SD_CANCEL_ALL;
        };
        auto generated = encoder->generate_text(request, piece, cancelled);

        char* text = static_cast<char*>(malloc(generated.text.size() + 1));
        if (!text)
            return sd::api::error(SD_STATUS_OUT_OF_MEMORY, nullptr, "out of memory");
        memcpy(text, generated.text.c_str(), generated.text.size() + 1);
        *text_out = text;
        if (result) {
            result->seed             = generated.seed;
            result->prompt_tokens    = generated.prompt_tokens;
            result->generated_tokens = generated.generated_tokens;
            result->finish_reason    = finish_reason(generated.finish_reason);
            result->prepare_s        = generated.prepare_s;
            result->image_s          = generated.image_s;
            result->prefill_s        = generated.prefill_s;
            result->decode_s         = generated.decode_s;
        }
        return SD_STATUS_OK;
    },
                         SD_STATUS_GENERATION_FAILED);
}
