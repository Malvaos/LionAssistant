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
    let model = model
        .as_any()
        .downcast_ref::<slint::VecModel<ChatMessage>>()
        .expect("messages model is always the VecModel set in ui::run");
    model.push(ChatMessage {
        role: role.into(),
        content: content.into(),
        time: format_time(),
    });
}

fn format_time() -> slint::SharedString {
    chrono::Local::now().format("%H:%M").to_string().into()
}
