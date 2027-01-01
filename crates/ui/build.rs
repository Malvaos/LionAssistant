use std::collections::HashMap;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let malva_entry = manifest_dir.join("../../third_party/Malva-ui-toolkit/slint/malva.slint");

    println!("cargo:rerun-if-changed=ui/");
    println!("cargo:rerun-if-changed={}", malva_entry.display());

    let mut libraries = HashMap::new();
    libraries.insert("malva".to_string(), malva_entry);

    let config = slint_build::CompilerConfiguration::new().with_library_paths(libraries);
    slint_build::compile_with_config("ui/app-window.slint", config)
        .expect("Failed to compile Slint UI with @malva toolkit");
}
