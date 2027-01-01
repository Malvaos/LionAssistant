//! Approved terminal command execution (TCLIS SS4 "Terminal": "No
//! unrestricted shell execution. High-risk commands require
//! confirmation."). Only commands in [`ALLOWED_COMMANDS`] can ever run,
//! and arguments are passed directly as an argv array to the child
//! process -- never through a shell -- so there is no pipe, redirect, or
//! `;`/`&&` injection surface at all: passing `"; rm -rf /"` as an
//! *argument* to `echo` just prints that literal string.
//!
//! Commands that take a path (`cat`, `rm`, ...) are deliberately left
//! out: file access goes through [`crate::files`], which does its own
//! existence and confirmation checks. This module is only for small,
//! informational, side-effect-free commands.

use common::{AppError, AppResult};
use std::time::{Duration, Instant};

/// The complete, fixed set of commands this module will ever run. `sleep`
/// is here purely so the timeout mechanism below has something to
/// genuinely test against -- it's otherwise inert.
pub const ALLOWED_COMMANDS: &[&str] = &[
    "date", "uptime", "whoami", "uname", "hostname", "echo", "sleep",
];

#[derive(Debug, Clone)]
pub struct CommandOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub success: bool,
}

pub fn execute(command: &str, args: &[String], timeout: Duration) -> AppResult<CommandOutput> {
    if !ALLOWED_COMMANDS.contains(&command) {
        return Err(AppError::Module {
            module: "linux-services::terminal",
            message: format!(
                "{command:?} is not in the approved command allowlist {ALLOWED_COMMANDS:?}"
            ),
        });
    }

    let mut child = std::process::Command::new(command)
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| AppError::Module {
            module: "linux-services::terminal",
            message: format!("spawning {command}: {e}"),
        })?;

    // Drain stdout and stderr concurrently on bounded reader threads so
    // commands emitting >64 KiB (Linux pipe buffer capacity) cannot deadlock
    // waiting on the parent while the parent polls `try_wait()`.
    use std::io::Read;
    const MAX_CAPTURE_BYTES: u64 = 1024 * 1024;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(out) = stdout_pipe {
            let _ = out.take(MAX_CAPTURE_BYTES).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(err) = stderr_pipe {
            let _ = err.take(MAX_CAPTURE_BYTES).read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| AppError::Module {
            module: "linux-services::terminal",
            message: format!("waiting for {command}: {e}"),
        })? {
            break status;
        }
        if start.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout_handle.join();
            let _ = stderr_handle.join();
            return Err(AppError::Module {
                module: "linux-services::terminal",
                message: format!("{command} did not complete within {timeout:?}"),
            });
        }
        std::thread::sleep(Duration::from_millis(5));
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    Ok(CommandOutput {
        stdout,
        stderr,
        exit_code: status.code(),
        success: status.success(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_an_allowed_command() {
        let output = execute("date", &[], Duration::from_secs(5)).unwrap();
        assert!(output.success);
        assert!(!output.stdout.trim().is_empty());
    }

    #[test]
    fn arguments_pass_through_literally() {
        let output = execute("echo", &["hello".to_string()], Duration::from_secs(5)).unwrap();
        assert_eq!(output.stdout.trim(), "hello");
    }

    #[test]
    fn disallowed_commands_are_rejected_before_ever_spawning() {
        // The key safety property of this module: even something as
        // dangerous as this never runs, because it's not on the list.
        let result = execute(
            "rm",
            &["-rf".to_string(), "/".to_string()],
            Duration::from_secs(5),
        );
        assert!(result.is_err());
    }

    #[test]
    fn shell_metacharacters_in_an_argument_are_inert() {
        // No shell ever interprets this -- it's just literal argv text.
        let output = execute(
            "echo",
            &["hi; rm -rf /".to_string()],
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(output.stdout.trim(), "hi; rm -rf /");
    }

    #[test]
    fn a_command_that_runs_too_long_is_genuinely_timed_out() {
        let start = Instant::now();
        let result = execute("sleep", &["2".to_string()], Duration::from_millis(100));
        assert!(result.is_err());
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "should return promptly, not wait out the full sleep"
        );
    }

    #[test]
    fn large_stdout_beyond_pipe_buffer_does_not_deadlock() {
        // Two 48 KiB arguments produce ~96 KiB on stdout (> 64 KiB Linux pipe
        // buffer, while each arg stays under Linux MAX_ARG_STRLEN = 128 KiB).
        let chunk = "A".repeat(48 * 1024);
        let args = vec![chunk.clone(), chunk];
        let output = execute("echo", &args, Duration::from_secs(5)).unwrap();
        assert!(output.success);
        assert_eq!(output.stdout.trim().len(), 96 * 1024 + 1);
    }
}
