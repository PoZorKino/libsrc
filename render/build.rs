use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let common = std::fs::read_to_string("shaders/common.wgsl").unwrap();
    println!("cargo:rerun-if-changed=shaders");
    for entry in std::fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap().to_string();
        if path.extension().and_then(|e| e.to_str()) != Some("wgsl") || name == "common" {
            continue;
        }
        let src = format!("{}\n{}", common, std::fs::read_to_string(&path).unwrap());
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("{}: {}", name, e.emit_to_string(&src)),
        };
        let info = match naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        {
            Ok(i) => i,
            Err(e) => panic!("{}: {}", name, e.emit_to_string(&src)),
        };
        let mut opts = naga::back::spv::Options::default();
        opts.flags = naga::back::spv::WriterFlags::empty();
        opts.lang_version = (1, 3);
        let words = naga::back::spv::write_vec(&module, &info, &opts, None)
            .unwrap_or_else(|e| panic!("{}: {:?}", name, e));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{}.spv", name)), bytes).unwrap();
    }
}
