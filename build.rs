//! ビルドしたときの git のコミットを FACE_BLUR_GIT_* に入れる (GUI に表示する)。
//!
//! macOS では ONNX Runtime (CoreML 版) の静的ライブラリが `__isPlatformVersionAtLeast`
//! (`@available` の実装) を参照する。rustc は `-nodefaultlibs` でリンクするため、
//! それを持つ clang のランタイム (libclang_rt.osx.a) を明示的にリンクする。

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    git_info();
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

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// コミット・ブランチ・未コミットの変更の有無。git がない (ソースの tarball など) ときは空
fn git_info() {
    let commit = git(&["rev-parse", "--short=10", "HEAD"]).unwrap_or_default();
    let branch = git(&["rev-parse", "--abbrev-ref", "HEAD"]).unwrap_or_default();
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    println!("cargo:rustc-env=FACE_BLUR_GIT_COMMIT={commit}");
    println!("cargo:rustc-env=FACE_BLUR_GIT_BRANCH={branch}");
    println!("cargo:rustc-env=FACE_BLUR_GIT_DIRTY={dirty}");
    // コミットやブランチの切り替え、ソースの変更で作り直す (変更の有無が変わるため)
    for path in ["HEAD", "index"] {
        if let Some(p) = git(&["rev-parse", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"])
        && let Some(p) = git(&["rev-parse", "--git-path", &r])
    {
        println!("cargo:rerun-if-changed={p}");
    }
    println!("cargo:rerun-if-changed=src");
}
