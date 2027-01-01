//! `model-registry` -- tracks locally available models and provides a built-in
//! catalog of Liquid Foundation Models (LFM2.5 / LFM3 / d1) and AnythingLLM-style
//! lightweight edge models (Gemma 3, Qwen 2.5, Llama 3.2, Phi-4 Mini).
//!
//! Deliberately has zero ML dependencies: it deals only with metadata, catalog
//! presets, and file paths so it can be built and tested anywhere.

use std::path::{Path, PathBuf};

/// Inference backend routing hint for a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelBackendKind {
    /// Native Candle GGUF CPU/GPU runner (Gemma 3).
    CandleGemma,
    /// Liquid Foundation Model / ChatML local OpenAI-compatible runtime
    /// (llama-server, Ollama, Leap/Liquid local server, AnythingLLM local).
    LfmLocalRuntime,
    /// Generic OpenAI-compatible local runtime (Qwen, Llama, Phi, etc.).
    OpenAiCompatible,
}

impl ModelBackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelBackendKind::CandleGemma => "candle-gemma",
            ModelBackendKind::LfmLocalRuntime => "lfm-local",
            ModelBackendKind::OpenAiCompatible => "openai-compat",
        }
    }
}

/// Curated catalog entry inspired by AnythingLLM's on-device model hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogModel {
    pub id: &'static str,
    pub display_name: &'static str,
    pub family: &'static str,
    pub architecture: &'static str,
    pub size_label: &'static str,
    pub ram_q4_label: &'static str,
    pub context_length: u32,
    pub modalities: &'static [&'static str],
    pub use_case: &'static str,
    pub default_quantization: &'static str,
    pub backend: ModelBackendKind,
}

/// Built-in catalog of Liquid Foundation Models (LFM2.5 & LFM3 lineup) and
/// AnythingLLM-inspired lightweight edge models.
pub fn builtin_catalog() -> Vec<CatalogModel> {
    vec![
        CatalogModel {
            id: "lfm2.5-2.6b",
            display_name: "LFM2.5-2.6B",
            family: "lfm",
            architecture: "Hybrid gated short-conv + attention",
            size_label: "2.6B",
            ram_q4_label: "~1.7 GB RAM (Q4)",
            context_length: 32_768,
            modalities: &["Text", "Tools"],
            use_case: "Fast edge reasoning, local chat, tool calling",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "lfm3-1.7b",
            display_name: "LFM3-1.7B",
            family: "lfm3",
            architecture: "Tri-hybrid gated conv + sliding/global attn",
            size_label: "1.7B",
            ram_q4_label: "~1.0 GB RAM (Q4)",
            context_length: 262_144,
            modalities: &["Text", "Tools"],
            use_case: "Local agents, tool calling, structured outputs",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "lfm3-vl-2b",
            display_name: "LFM3-VL-2B",
            family: "lfm3",
            architecture: "Tri-hybrid LFM3 vision-language",
            size_label: "1.9B",
            ram_q4_label: "~1.2 GB RAM (Q4)",
            context_length: 262_144,
            modalities: &["Text", "Image", "Video"],
            use_case: "Document/chart reading, GUI navigation, robotics",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "lfm3-audio-2b",
            display_name: "LFM3-Audio-2B",
            family: "lfm3",
            architecture: "Tri-hybrid LFM3 speech-text",
            size_label: "2.0B",
            ram_q4_label: "~1.3 GB RAM (Q4)",
            context_length: 262_144,
            modalities: &["Audio", "Text"],
            use_case: "Low-latency voice chat, ASR, TTS (18 languages)",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "lfm3-omni-2b",
            display_name: "LFM3-Omni-2B",
            family: "lfm3",
            architecture: "Tri-hybrid LFM3 multimodal omni",
            size_label: "2.2B",
            ram_q4_label: "~1.5 GB RAM (Q4)",
            context_length: 262_144,
            modalities: &["Audio", "Vision", "Text"],
            use_case: "All-in-one multimodal local assistant",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "d1-2b",
            display_name: "d1-2B",
            family: "d1",
            architecture: "Single-pass Liquid router/extractor",
            size_label: "2.0B",
            ram_q4_label: "~1.2 GB RAM (Q4)",
            context_length: 262_144,
            modalities: &["Text"],
            use_case: "Single-pass routing, classification, extraction",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "d1-omni-2b",
            display_name: "d1-Omni-2B",
            family: "d1",
            architecture: "Single-pass Liquid multimodal router",
            size_label: "2.0B",
            ram_q4_label: "~1.3 GB RAM (Q4)",
            context_length: 262_144,
            modalities: &["Text", "Image", "Audio"],
            use_case: "Multimodal routing, classification, extraction",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::LfmLocalRuntime,
        },
        CatalogModel {
            id: "gemma-3-1b",
            display_name: "Gemma 3 1B",
            family: "gemma",
            architecture: "Dense Transformer (native Candle GGUF)",
            size_label: "1.0B",
            ram_q4_label: "~0.8 GB RAM (Q4)",
            context_length: 8_192,
            modalities: &["Text"],
            use_case: "Built-in zero-server CPU local chat",
            default_quantization: "Q4_0",
            backend: ModelBackendKind::CandleGemma,
        },
        CatalogModel {
            id: "qwen-2.5-1.5b",
            display_name: "Qwen 2.5 1.5B",
            family: "qwen",
            architecture: "Transformer (AnythingLLM edge preset)",
            size_label: "1.5B",
            ram_q4_label: "~1.1 GB RAM (Q4)",
            context_length: 32_768,
            modalities: &["Text", "Tools"],
            use_case: "Compact coding, Q&A, structured JSON",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::OpenAiCompatible,
        },
        CatalogModel {
            id: "llama-3.2-3b",
            display_name: "Llama 3.2 3B",
            family: "llama",
            architecture: "Transformer (AnythingLLM mobile preset)",
            size_label: "3.0B",
            ram_q4_label: "~2.0 GB RAM (Q4)",
            context_length: 131_072,
            modalities: &["Text"],
            use_case: "General desktop/mobile summarization & chat",
            default_quantization: "Q4_K_M",
            backend: ModelBackendKind::OpenAiCompatible,
        },
    ]
}

/// Looks up a model in the built-in catalog by ID (case-insensitive).
pub fn find_catalog_model(id: &str) -> Option<CatalogModel> {
    builtin_catalog()
        .into_iter()
        .find(|m| m.id.eq_ignore_ascii_case(id) || m.display_name.eq_ignore_ascii_case(id))
}

/// Infers the model family from a model name or filename.
pub fn infer_family(model_name: &str) -> &'static str {
    let lower = model_name.to_ascii_lowercase();
    if lower.starts_with("lfm3") || lower.contains("lfm-3") {
        "lfm3"
    } else if lower.starts_with("lfm") {
        "lfm"
    } else if lower.starts_with("d1-") || lower == "d1" {
        "d1"
    } else if lower.starts_with("gemma") {
        "gemma"
    } else if lower.starts_with("qwen") {
        "qwen"
    } else if lower.starts_with("llama") {
        "llama"
    } else if lower.starts_with("phi") {
        "phi"
    } else {
        "generic"
    }
}

/// Returns true if `family` or `model_name` belongs to Liquid AI's LFM/d1 family.
pub fn is_lfm_model(model_name: &str) -> bool {
    matches!(infer_family(model_name), "lfm" | "lfm3" | "d1")
}

/// Metadata for one locally available model (Mms SS6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub family: String,
    pub path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub context_length: u32,
    pub quantization: Option<String>,
}

/// A registry of installed models, discovered by filesystem convention: a
/// model named `foo` under directory `dir` is considered installed when
/// `dir/foo.gguf` (and for native Candle models, `dir/foo.tokenizer.json`)
/// exist.
#[derive(Debug, Default)]
pub struct ModelRegistry {
    models: Vec<ModelInfo>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a model, replacing any existing entry with the same name.
    pub fn register(&mut self, info: ModelInfo) {
        self.models.retain(|m| m.name != info.name);
        self.models.push(info);
    }

    pub fn get(&self, name: &str) -> Option<&ModelInfo> {
        self.models.iter().find(|m| m.name == name)
    }

    pub fn list(&self) -> &[ModelInfo] {
        &self.models
    }

    /// Looks for `{dir}/{name}.gguf` and `{dir}/{name}.tokenizer.json`;
    /// registers and returns `true` if both exist, otherwise leaves the
    /// registry untouched and returns `false` (PRD 6.6: fail visibly
    /// rather than guessing).
    pub fn discover(&mut self, dir: &Path, name: &str, family: &str, context_length: u32) -> bool {
        let path = dir.join(format!("{name}.gguf"));
        let tokenizer_path = dir.join(format!("{name}.tokenizer.json"));
        if path.exists() && tokenizer_path.exists() {
            let quantization = find_catalog_model(name).map(|c| c.default_quantization.to_string());
            self.register(ModelInfo {
                name: name.to_string(),
                family: family.to_string(),
                path,
                tokenizer_path,
                context_length,
                quantization,
            });
            true
        } else {
            false
        }
    }

    /// Discovers a Liquid Foundation Model (`LFM2.5-2.6B`, `LFM3-1.7B`, etc.)
    /// under `dir`. Unlike native Candle Gemma, LFM GGUF files embed tokenizer
    /// metadata so a standalone `{dir}/{name}.gguf` is sufficient.
    pub fn discover_lfm(&mut self, dir: &Path, name: &str) -> bool {
        let path = dir.join(format!("{name}.gguf"));
        if !path.exists() {
            return false;
        }
        let tokenizer_path = dir.join(format!("{name}.tokenizer.json"));
        let catalog = find_catalog_model(name);
        let family = catalog
            .as_ref()
            .map(|c| c.family)
            .unwrap_or_else(|| infer_family(name));
        let context_length = catalog.as_ref().map(|c| c.context_length).unwrap_or(32_768);
        let quantization = catalog.map(|c| c.default_quantization.to_string());

        self.register(ModelInfo {
            name: name.to_string(),
            family: family.to_string(),
            path,
            tokenizer_path,
            context_length,
            quantization,
        });
        true
    }

    /// Scans `dir` for all `.gguf` files (AnythingLLM-style local folder scan)
    /// and registers each discovered model using catalog defaults when known.
    pub fn discover_directory(&mut self, dir: &Path) -> usize {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut count = 0;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let catalog = find_catalog_model(stem);
            let family = catalog
                .as_ref()
                .map(|c| c.family)
                .unwrap_or_else(|| infer_family(stem));
            let context_length = catalog.as_ref().map(|c| c.context_length).unwrap_or(8_192);
            let quantization = catalog.map(|c| c.default_quantization.to_string());
            let tokenizer_path = dir.join(format!("{stem}.tokenizer.json"));
            self.register(ModelInfo {
                name: stem.to_string(),
                family: family.to_string(),
                path,
                tokenizer_path,
                context_length,
                quantization,
            });
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("model-registry-test-{label}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn discover_returns_false_when_files_missing() {
        let dir = temp_dir("missing");
        let mut registry = ModelRegistry::new();
        assert!(!registry.discover(&dir, "gemma-3-1b", "gemma", 8192));
        assert!(registry.get("gemma-3-1b").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_registers_when_both_files_exist() {
        let dir = temp_dir("present");
        std::fs::write(dir.join("gemma-3-1b.gguf"), b"fake").unwrap();
        std::fs::write(dir.join("gemma-3-1b.tokenizer.json"), b"{}").unwrap();

        let mut registry = ModelRegistry::new();
        assert!(registry.discover(&dir, "gemma-3-1b", "gemma", 8192));
        let info = registry.get("gemma-3-1b").unwrap();
        assert_eq!(info.family, "gemma");
        assert_eq!(info.context_length, 8192);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn register_replaces_existing_entry_with_same_name() {
        let mut registry = ModelRegistry::new();
        registry.register(ModelInfo {
            name: "m".into(),
            family: "gemma".into(),
            path: "a".into(),
            tokenizer_path: "b".into(),
            context_length: 1,
            quantization: None,
        });
        registry.register(ModelInfo {
            name: "m".into(),
            family: "gemma".into(),
            path: "c".into(),
            tokenizer_path: "d".into(),
            context_length: 2,
            quantization: None,
        });
        assert_eq!(registry.list().len(), 1);
        assert_eq!(registry.get("m").unwrap().context_length, 2);
    }

    #[test]
    fn builtin_catalog_includes_lfm2_5_and_full_lfm3_lineup() {
        let catalog = builtin_catalog();
        for id in [
            "lfm2.5-2.6b",
            "lfm3-1.7b",
            "lfm3-vl-2b",
            "lfm3-audio-2b",
            "lfm3-omni-2b",
            "d1-2b",
            "d1-omni-2b",
        ] {
            assert!(
                catalog.iter().any(|m| m.id == id),
                "missing LFM model {id} from built-in catalog"
            );
        }
        let lfm3 = find_catalog_model("LFM3-1.7B").unwrap();
        assert_eq!(lfm3.context_length, 262_144);
        assert_eq!(lfm3.backend, ModelBackendKind::LfmLocalRuntime);
    }

    #[test]
    fn discover_lfm_works_with_standalone_gguf() {
        let dir = temp_dir("lfm-standalone");
        std::fs::write(dir.join("lfm2.5-2.6b.gguf"), b"GGUF").unwrap();

        let mut registry = ModelRegistry::new();
        assert!(registry.discover_lfm(&dir, "lfm2.5-2.6b"));
        let info = registry.get("lfm2.5-2.6b").unwrap();
        assert_eq!(info.family, "lfm");
        assert_eq!(info.context_length, 32_768);
        assert_eq!(info.quantization.as_deref(), Some("Q4_K_M"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_directory_registers_multiple_gguf_models() {
        let dir = temp_dir("dir-scan");
        std::fs::write(dir.join("lfm3-1.7b.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("qwen-2.5-1.5b.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("notes.txt"), b"ignore").unwrap();

        let mut registry = ModelRegistry::new();
        assert_eq!(registry.discover_directory(&dir), 2);
        assert_eq!(registry.get("lfm3-1.7b").unwrap().context_length, 262_144);
        assert_eq!(registry.get("qwen-2.5-1.5b").unwrap().family, "qwen");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn infer_family_identifies_lfm_d1_and_edge_families() {
        assert_eq!(infer_family("LFM2.5-2.6B"), "lfm");
        assert_eq!(infer_family("LFM3-Omni-2B"), "lfm3");
        assert_eq!(infer_family("d1-Omni-2B"), "d1");
        assert_eq!(infer_family("gemma-3-1b"), "gemma");
        assert!(is_lfm_model("lfm2.5-2.6b"));
        assert!(is_lfm_model("d1-2b"));
        assert!(!is_lfm_model("gemma-3-1b"));
    }
}
