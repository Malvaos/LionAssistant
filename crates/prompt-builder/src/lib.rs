//! `prompt-builder` -- turns a system preamble + selected conversation
//! history into the exact string sent to the model (Mms SS8 Prompt
//! Pipeline).
//!
//! Implemented per model family behind a trait (Mms SS4 "Supported Model
//! Families") so swapping the local model later doesn't touch the
//! Assistant Core (Archd SS3 "Replaceable AI backend").

use conversation::{Message, Role};

pub trait PromptFormatter: Send + Sync {
    fn format(&self, system: &str, history: &[&Message]) -> String;
}

/// Gemma's turn-based chat template:
/// `<start_of_turn>user\n{msg}<end_of_turn>\n<start_of_turn>model\n{msg}<end_of_turn>\n`
/// repeated per turn, with a trailing `<start_of_turn>model\n` to prompt
/// the next reply. Gemma has no dedicated system role, so the system
/// preamble is folded into the first user turn.
#[derive(Debug, Default, Clone, Copy)]
pub struct GemmaPromptFormatter;

impl PromptFormatter for GemmaPromptFormatter {
    fn format(&self, system: &str, history: &[&Message]) -> String {
        let mut out = String::new();
        let mut system_written = system.is_empty();

        for message in history {
            match message.role {
                Role::User => {
                    out.push_str("<start_of_turn>user\n");
                    if !system_written {
                        out.push_str(system);
                        out.push('\n');
                        system_written = true;
                    }
                    out.push_str(&message.content);
                    out.push_str("<end_of_turn>\n");
                }
                Role::Assistant => {
                    out.push_str("<start_of_turn>model\n");
                    out.push_str(&message.content);
                    out.push_str("<end_of_turn>\n");
                }
                Role::System | Role::Tool => {}
            }
        }
        out.push_str("<start_of_turn>model\n");
        out
    }
}

/// Liquid Foundation Models (LFM2.5, LFM3, d1) and Qwen/ChatML chat template:
/// `<|startoftext|><|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n`
/// Supports first-class `system` and `tool` turns required by LFM3 local agents.
#[derive(Debug, Default, Clone, Copy)]
pub struct LfmPromptFormatter;

impl PromptFormatter for LfmPromptFormatter {
    fn format(&self, system: &str, history: &[&Message]) -> String {
        let mut out = String::from("<|startoftext|>");
        if !system.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(system);
            out.push_str("<|im_end|>\n");
        }

        for message in history {
            let role = match message.role {
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::System => "system",
                Role::Tool => "tool",
            };
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(&message.content);
            out.push_str("<|im_end|>\n");
        }

        out.push_str("<|im_start|>assistant\n");
        out
    }
}

/// Selects the appropriate prompt formatter for a model family string.
pub fn formatter_for_family(family: &str) -> Box<dyn PromptFormatter> {
    match family.to_ascii_lowercase().as_str() {
        "lfm" | "lfm2" | "lfm2.5" | "lfm3" | "d1" | "qwen" => Box::new(LfmPromptFormatter),
        _ => Box::new(GemmaPromptFormatter),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_a_single_turn_with_system_preamble() {
        let msg = Message::new(Role::User, "hello");
        let history = vec![&msg];
        let prompt = GemmaPromptFormatter.format("be helpful", &history);
        assert!(prompt.starts_with("<start_of_turn>user\nbe helpful\nhello<end_of_turn>\n"));
        assert!(prompt.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn only_injects_system_preamble_once() {
        let m1 = Message::new(Role::User, "first");
        let m2 = Message::new(Role::Assistant, "reply");
        let m3 = Message::new(Role::User, "second");
        let history = vec![&m1, &m2, &m3];
        let prompt = GemmaPromptFormatter.format("sys", &history);
        assert_eq!(prompt.matches("sys").count(), 1);
    }

    #[test]
    fn empty_system_preamble_is_skipped_entirely() {
        let msg = Message::new(Role::User, "hi");
        let history = vec![&msg];
        let prompt = GemmaPromptFormatter.format("", &history);
        assert_eq!(
            prompt,
            "<start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn lfm_formatter_emits_chatml_with_system_and_tool_roles() {
        let u = Message::new(Role::User, "check disk");
        let t = Message::new(Role::Tool, "{\"available_gb\": 1.8}");
        let history = vec![&u, &t];
        let prompt = LfmPromptFormatter.format("You are LFM3.", &history);
        assert!(prompt.starts_with("<|startoftext|><|im_start|>system\nYou are LFM3.<|im_end|>\n"));
        assert!(prompt.contains("<|im_start|>user\ncheck disk<|im_end|>\n"));
        assert!(prompt.contains("<|im_start|>tool\n{\"available_gb\": 1.8}<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn lfm_formatter_skips_empty_system_block() {
        let u = Message::new(Role::User, "ping");
        let prompt = LfmPromptFormatter.format("", &[&u]);
        assert!(!prompt.contains("<|im_start|>system"));
        assert_eq!(
            prompt,
            "<|startoftext|><|im_start|>user\nping<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn formatter_for_family_routes_lfm_and_gemma() {
        let u = Message::new(Role::User, "hi");
        let lfm = formatter_for_family("lfm3").format("sys", &[&u]);
        let gemma = formatter_for_family("gemma").format("sys", &[&u]);
        assert!(lfm.contains("<|im_start|>assistant\n"));
        assert!(gemma.contains("<start_of_turn>model\n"));
    }
}
