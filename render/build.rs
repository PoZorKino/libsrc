use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let slangc = std::env::var("SLANGC").unwrap_or_else(|_| "slangc".into());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=SLANGC");
    for entry in std::fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap().to_string();
        if path.extension().and_then(|e| e.to_str()) != Some("slang") || name == "common" {
            continue;
        }
        let dst = out.join(format!("{}.spv", name));
        let res = Command::new(&slangc)
            .arg(&path)
            .args(["-target", "spirv", "-profile", "spirv_1_5"])
            .args(["-matrix-layout-column-major", "-fvk-use-entrypoint-name"])
            .args(["-warnings-disable", "41012"])
            .arg("-I")
            .arg("shaders")
            .arg("-o")
            .arg(&dst)
            .output()
            .unwrap_or_else(|e| panic!("cannot run {} ({}), install slang or set SLANGC", slangc, e));
        if !res.status.success() || !dst.exists() {
            panic!("{}:\n{}{}", name, String::from_utf8_lossy(&res.stdout), String::from_utf8_lossy(&res.stderr));
        }
    }
}
