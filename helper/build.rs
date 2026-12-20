//! On macOS, llama.cpp's Metal code uses `@available(...)` checks, which call
//! `__isPlatformVersionAtLeast` from clang's runtime library. Rust links with
//! `-nodefaultlibs`, so link that library explicitly.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("apple-darwin") || std::env::var_os("CARGO_FEATURE_LLAMA").is_none() {
        return;
    }
    let Ok(out) = Command::new("clang").arg("--print-resource-dir").output() else {
        println!("cargo:warning=clang not found; skipping clang_rt link");
        return;
    };
    let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let lib_dir = format!("{dir}/lib/darwin");
    if std::path::Path::new(&format!("{lib_dir}/libclang_rt.osx.a")).exists() {
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    } else {
        println!("cargo:warning=libclang_rt.osx.a not found in {lib_dir}");
    }
}
