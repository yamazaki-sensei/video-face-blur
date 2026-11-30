//! macOS では ONNX Runtime (CoreML 版) の静的ライブラリが `__isPlatformVersionAtLeast`
//! (`@available` の実装) を参照する。rustc は `-nodefaultlibs` でリンクするため、
//! それを持つ clang のランタイム (libclang_rt.osx.a) を明示的にリンクする。

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = Command::new("clang").arg("--print-runtime-dir").output();
    match out {
        Ok(out) if out.status.success() => {
            let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
        _ => println!(
            "cargo:warning=clang のランタイムの場所が分かりません。リンクに失敗する場合は Xcode Command Line Tools を入れてください"
        ),
    }
}
