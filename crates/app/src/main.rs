//! `app` -- binary entry point for Lion Assistant.
//!
//! Wires configuration, logging, persistent SQLite memory, Liquid Foundation
//! Model (LFM2.5 / LFM3 / d1) & Candle Gemma 3 inference backends, and the
//! enhanced Slint desktop UI shell.

use assistant_core::{AssistantCore, EchoResponseGenerator, ResponseGenerator};
use common::{AppError, AppResult};
use config::Config;
use embeddings::HashingEmbedder;
use event_bus::{Event, EventBus};
use memory::MemoryStore;
use model_registry::{infer_family, is_lfm_model, ModelRegistry};
use std::path::Path;

fn load_backend(config: &Config) -> Box<dyn ResponseGenerator> {
    let models_dir = Path::new(&config.model.model_path);
    let mut registry = ModelRegistry::new();
    registry.discover_directory(models_dir);

    let generation = llm_runtime::GenerationConfig {
        temperature: config.model.temperature as f64,
        top_p: config.model.top_p as f64,
        max_new_tokens: config.model.max_tokens as usize,
        ..Default::default()
    };

    let family = if config.model.family.is_empty() {
        infer_family(&config.model.active_model)
    } else {
        config.model.family.as_str()
    };

    // Route Liquid Foundation Models (LFM2.5-2.6B, LFM3-1.7B, LFM3-VL/Audio/Omni,
    // d1-2B, d1-Omni-2B) and AnythingLLM-style OpenAI-compatible local servers.
    let prefer_lfm_http = is_lfm_model(&config.model.active_model)
        || matches!(
            config.model.backend.as_str(),
            "lfm-http" | "ollama" | "llama-cpp" | "openai-compat"
        );

    if prefer_lfm_http {
        let lfm_cfg = llm_runtime::LfmRuntimeConfig::new(
            &config.model.active_model,
            &config.model.api_base_url,
            generation,
        );
        match llm_runtime::LfmBackend::new(lfm_cfg) {
            Ok(backend) if backend.is_reachable() => {
                tracing::info!(
                    model = %config.model.active_model,
                    endpoint = %config.model.api_base_url,
                    "connected to local LFM/OpenAI-compatible runtime"
                );
                return Box::new(backend);
            }
            Ok(_) => {
                tracing::warn!(
                    model = %config.model.active_model,
                    endpoint = %config.model.api_base_url,
                    "local LFM runtime not reachable -- falling back to stub backend"
                );
                return Box::new(EchoResponseGenerator);
            }
            Err(e) => {
                tracing::warn!(error = %e, "invalid LFM runtime config -- falling back to stub backend");
                return Box::new(EchoResponseGenerator);
            }
        }
    }

    // Native Candle Gemma 3 GGUF path.
    let found = registry.discover(
        models_dir,
        &config.model.active_model,
        family,
        config.model.context_length,
    );

    if !found {
        tracing::warn!(
            dir = %models_dir.display(),
            model = %config.model.active_model,
            "no local model found ({model}.gguf + {model}.tokenizer.json) -- using stub backend.",
            model = config.model.active_model,
        );
        return Box::new(EchoResponseGenerator);
    }

    let Some(info) = registry.get(&config.model.active_model) else {
        return Box::new(EchoResponseGenerator);
    };

    match llm_runtime::CandleGemmaBackend::load(info, generation) {
        Ok(backend) => {
            tracing::info!(model = %info.name, "loaded local Candle Gemma model");
            Box::new(backend)
        }
        Err(e) => {
            tracing::warn!(error = %e, "found model files but failed to load -- using stub backend");
            Box::new(EchoResponseGenerator)
        }
    }
}

fn open_memory() -> AppResult<MemoryStore> {
    let db_path = Path::new("data/database/assistant.db");
    if let Some(dir) = db_path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    MemoryStore::open(db_path, Box::new(HashingEmbedder::default()))
}

fn main() -> AppResult<()> {
    let config = Config::load("config/default.toml")?;
    logger::init(&config.logging_level);

    tracing::info!(
        model = %config.model.active_model,
        family = %config.model.family,
        theme = %config.ui.theme,
        "starting Lion Assistant"
    );

    let runtime = tokio::runtime::Runtime::new()?;
    let _guard = runtime.enter();

    let bus = EventBus::default();

    let backend = load_backend(&config);
    let mut assistant = AssistantCore::new(backend);
    let session_id = assistant.create_session(&config.model.active_model);

    let memory_store = open_memory()?;
    tracing::info!(
        sessions = memory_store.list_sessions()?.len(),
        "opened persistent memory at data/database/assistant.db"
    );

    {
        let mut events = bus.subscribe();
        let reply_bus = bus.clone();
        tokio::spawn(async move {
            while let Ok(event) = events.recv().await {
                let Event::UserMessageReceived {
                    session_id,
                    content,
                } = event
                else {
                    continue;
                };
                match assistant.process_message(session_id, content) {
                    Ok(reply) => {
                        if let Some(session) = assistant.session(session_id) {
                            if let Err(e) = memory_store.save_session(session) {
                                tracing::warn!(error = %e, "failed to persist session");
                            }
                        }
                        reply_bus.publish(Event::ResponseGenerated {
                            session_id,
                            content: reply,
                        });
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "assistant-core failed to process message")
                    }
                }
            }
        });
    }

    let dark_mode = !config.ui.theme.eq_ignore_ascii_case("light");
    ui::run_with_options(bus, session_id, dark_mode, &config.model.active_model).map_err(|e| {
        AppError::Module {
            module: "ui",
            message: e.to_string(),
        }
    })?;

    tracing::info!("UI closed, shutting down");
    Ok(())
}
