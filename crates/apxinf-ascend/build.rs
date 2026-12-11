//! Build script for apxinf-ascend.
//!
//! Links against the CANN ACL runtime libraries. The CANN install root is
//! discovered via the `ASCEND_HOME_PATH` environment variable (set by
//! `set_env.sh` / CANN's `env.sh`). If unset, falls back to the standard
//! `/usr/local/Ascend/cann-9.1.0/x86_64-linux` path on the 950PR.
//!
//! Three libraries are linked:
//! - `ascendcl`  — ACL Runtime (aclInit, aclrt*, aclmdl*)
//! - `nnopbase`  — aclnn base types (aclTensor, aclScalar, aclOpExecutor)
//! - `opapi`     — aclnn operator implementations (aclnnRmsNorm, aclnnMatmul, …)

use std::path::PathBuf;
use std::process::{Command, Stdio};

fn main() {
    let cann_root = std::env::var("ASCEND_HOME_PATH")
        .unwrap_or_else(|_| "/usr/local/Ascend/cann-9.1.0/x86_64-linux".to_string());

    let lib_dir = format!("{cann_root}/lib64");

    println!("cargo:rustc-link-search=native={lib_dir}");
    println!("cargo:rustc-link-lib=ascendcl");
    println!("cargo:rustc-link-lib=nnopbase");
    println!("cargo:rustc-link-lib=opapi");

    if std::env::var_os("CARGO_FEATURE_ACTION_QKV_ROPE_910B").is_some() {
        build_910b_kernels();
    }

    // Re-run if the CANN install changes.
    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");
}

fn build_910b_kernels() {
    let build_dir = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("ascend-kernels");
    let compiler = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    let search_paths = Command::new(compiler)
        .args(["-E", "-x", "c++", "-v", "-"])
        .stdin(Stdio::null())
        .output()
        .expect("query host C++ include paths");
    assert!(search_paths.status.success(), "query host C++ include paths");
    let search_paths = String::from_utf8_lossy(&search_paths.stderr);
    let includes = search_paths
        .lines()
        .skip_while(|line| *line != "#include <...> search starts here:")
        .skip(1)
        .take_while(|line| *line != "End of search list.")
        .map(str::trim)
        .filter(|path| path.contains("/c++/"));
    // The device compiler does not detect the host libstdc++ headers.
    let includes = std::env::join_paths(includes).expect("join C++ include paths");
    let configured = Command::new("cmake")
        .args(["-S", "kernels", "-B"])
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .env("CPLUS_INCLUDE_PATH", &includes)
        .status()
        .expect("configure Ascend C kernel build");
    assert!(configured.success(), "configure Ascend C kernel build");
    let built = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .env("CPLUS_INCLUDE_PATH", includes)
        .status()
        .expect("build Ascend C kernel");
    assert!(built.success(), "build Ascend C kernel");

    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-changed=kernels/CMakeLists.txt");
    println!("cargo:rerun-if-changed=kernels/action_qkv.cpp");
    println!("cargo:rerun-if-changed=kernels/action_qkv_rope.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_qkv_rope.cpp");
    println!("cargo:rerun-if-changed=kernels/qkv_rope_impl.h");
    println!("cargo:rerun-if-changed=kernels/ada_gate_residual_rms_norm.cpp");
    println!("cargo:rerun-if-changed=kernels/geglu.cpp");
    println!("cargo:rerun-if-changed=kernels/geglu_impl.h");
    println!("cargo:rerun-if-changed=kernels/action_geglu_nz.cpp");
    println!("cargo:rerun-if-changed=kernels/action_down_nz.cpp");
    println!("cargo:rerun-if-changed=kernels/action_gate_up_packed.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_down.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_down_impl.h");
    println!("cargo:rerun-if-changed=kernels/prefix_down_packed.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_geglu_packed.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_gate_up.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_gate_up_packed.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_add_rms_norm_zn.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_gate_up_geglu.cpp");
    println!("cargo:rerun-if-changed=kernels/prefix_gate_up_layout.h");
    println!("cargo:rerun-if-changed=kernels/prefix_pair_gate_up.cpp");
    println!("cargo:rerun-if-changed=kernels/action_scaled_softmax.cpp");
    println!("cargo:rerun-if-changed=kernels/action_scaled_softmax_impl.h");
    println!("cargo:rerun-if-changed=kernels/action_aligned_softmax.cpp");
    println!("cargo:rerun-if-changed=kernels/action_reserve_aligned_kv.cpp");
    println!("cargo:rerun-if-changed=kernels/vision_bias_gelu.cpp");
    println!("cargo:rerun-if-changed=kernels/vision_fc1_gelu.cpp");
    println!("cargo:rerun-if-changed=kernels/vision_fc2_nz.cpp");
    println!("cargo:rerun-if-changed=kernels/vision_qkv_bias.cpp");
    println!("cargo:rustc-link-search=native={}", build_dir.join("lib").display());
    println!("cargo:rustc-link-lib=static=apxinf_ascend_kernels");
    for library in ["runtime", "profapi", "unified_dlog", "mmpa", "c_sec"] {
        println!("cargo:rustc-link-lib=dylib={library}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
