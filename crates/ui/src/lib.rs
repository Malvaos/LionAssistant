//! `ui` -- the Slint desktop UI shell: main window, theme system, sidebar
//! navigation, AnythingLLM-inspired LFM/Edge Models Hub, chat view, and composer.

slint::include_modules!();

use common::Id;
use event_bus::{Event, EventBus};
use slint::Model;
use std::rc::Rc;

/// Builds the UI model catalog from `model_registry::builtin_catalog()`.
pub fn catalog_model_items() -> Vec<ModelCardItem> {
    model_registry::builtin_catalog()
        .into_iter()
        .map(|m| {
            let context_label = if m.context_length >= 1_024 {
                format!("{}K ctx", m.context_length / 1_024)
            } else {
                format!("{} ctx", m.context_length)
            };
            let is_multimodal = m
                .modalities
                .iter()
                .any(|mod_name| matches!(*mod_name, "Image" | "Video" | "Audio" | "Vision"));
            let is_lfm = matches!(m.family, "lfm" | "lfm3" | "d1");
            ModelCardItem {
                id: m.id.into(),
                display_name: m.display_name.into(),
                family: m.family.into(),
                size_label: m.size_label.into(),
                ram_label: m.ram_q4_label.into(),
                context_label: context_label.into(),
                modalities: m.modalities.join(", ").into(),
                use_case: m.use_case.into(),
                is_multimodal,
                is_lfm,
            }
        })
        .collect()
}

/// Populates `window`'s Models Hub catalog and active model header badge.
pub fn apply_catalog(window: &AppWindow, active_model_id: &str) {
    let items = catalog_model_items();
    let active_label = items
        .iter()
        .find(|m| m.id.as_str().eq_ignore_ascii_case(active_model_id))
        .map(|m| m.display_name.clone())
        .unwrap_or_else(|| active_model_id.into());
    window.set_catalog_models(Rc::new(slint::VecModel::from(items)).into());
    window.set_active_model_id(active_model_id.into());
    window.set_active_model_label(active_label);
}

/// Launches the window with default dark theme and `lfm2.5-2.6b` active model.
pub fn run(bus: EventBus, session_id: Id) -> Result<(), slint::PlatformError> {
    run_with_options(bus, session_id, true, "lfm2.5-2.6b")
}

/// Launches the window with explicit theme (`dark_mode`) and initial active model.
pub fn run_with_options(
    bus: EventBus,
    session_id: Id,
    dark_mode: bool,
    active_model_id: &str,
) -> Result<(), slint::PlatformError> {
    let window = AppWindow::new()?;
    window.global::<Palette>().set_dark(dark_mode);
    apply_catalog(&window, active_model_id);

    let messages = Rc::new(slint::VecModel::<ChatMessage>::from(vec![ChatMessage {
        role: "system".into(),
        content: format!(
            "Ready with {active_model_id} (switch between LFM2.5-2.6B, LFM3, d1, and edge models in Models)."
        )
        .into(),
        time: format_time(),
    }]));
    window.set_messages(messages.into());

    {
        let window_weak = window.as_weak();
        let bus = bus.clone();
        window.on_send_message(move |text| {
            let text = text.to_string();
            if text.trim().is_empty() {
                return;
            }
            let Some(window) = window_weak.upgrade() else {
                return;
            };
            push_message(&window, "user", &text);
            bus.publish(Event::UserMessageReceived {
                session_id,
                content: text,
            });
        });
    }

    {
        let window_weak = window.as_weak();
        window.on_model_selected(move |model_id| {
            if let Some(window) = window_weak.upgrade() {
                push_message(
                    &window,
                    "system",
                    &format!("Switched active model to {model_id}."),
                );
            }
        });
    }

    {
        let mut receiver = bus.subscribe();
        let window_weak = window.as_weak();
        tokio::spawn(async move {
            while let Ok(event) = receiver.recv().await {
                let Event::ResponseGenerated {
                    session_id: reply_session,
                    content,
                } = event
                else {
                    continue;
                };
                if reply_session != session_id {
                    continue;
                }
                let window_weak = window_weak.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(window) = window_weak.upgrade() else {
                        return;
                    };
                    push_message(&window, "assistant", &content);
                });
            }
        });
    }

    window.run()
}

fn push_message(window: &AppWindow, role: &str, content: &str) {
    let model = window.get_messages();
    if let Some(vec_model) = model.as_any().downcast_ref::<slint::VecModel<ChatMessage>>() {
        vec_model.push(ChatMessage {
            role: role.into(),
            content: content.into(),
            time: format_time(),
        });
    }
}

fn format_time() -> slint::SharedString {
    chrono::Local::now().format("%H:%M").to_string().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn catalog_includes_lfm2_5_lfm3_d1_and_edge_models() {
        let items = catalog_model_items();
        assert!(items.len() >= 9);
        assert!(items.iter().any(|m| m.id.as_str() == "lfm2.5-2.6b" && m.is_lfm));
        assert!(items.iter().any(|m| m.id.as_str() == "lfm3-omni-2b" && m.is_lfm && m.is_multimodal));
        assert!(items.iter().any(|m| !m.is_lfm));
    }

    #[test]
    fn catalog_model_ids_are_unique_and_non_empty() {
        let items = catalog_model_items();
        let mut seen = HashSet::new();
        for item in &items {
            assert!(!item.id.is_empty());
            assert!(!item.display_name.is_empty());
            assert!(!item.ram_label.is_empty());
            assert!(!item.use_case.is_empty());
            assert!(seen.insert(item.id.to_string()), "duplicate model id {}", item.id);
        }
    }

    #[test]
    fn catalog_formats_context_labels_cleanly() {
        let items = catalog_model_items();
        for item in &items {
            assert!(item.context_label.ends_with("ctx"));
        }
        let lfm3 = items.iter().find(|m| m.id.as_str() == "lfm3-1.7b").unwrap();
        assert_eq!(lfm3.context_label.as_str(), "256K ctx");
    }

    #[test]
    fn catalog_multimodal_flag_matches_modalities_text() {
        for item in catalog_model_items() {
            let has_mm = ["Image", "Video", "Audio", "Vision"]
                .iter()
                .any(|k| item.modalities.contains(k));
            assert_eq!(item.is_multimodal, has_mm, "mismatch for {}", item.id);
        }
    }

    #[test]
    fn format_time_returns_hh_mm_string() {
        let t = format_time();
        let bytes = t.as_bytes();
        assert_eq!(bytes.len(), 5);
        assert_eq!(bytes[2], b':');
        assert!(bytes[0].is_ascii_digit() && bytes[1].is_ascii_digit());
        assert!(bytes[3].is_ascii_digit() && bytes[4].is_ascii_digit());
    }
}
