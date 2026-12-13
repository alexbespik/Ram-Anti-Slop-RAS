fn main() {
    println!("cargo:rerun-if-changed=src/appkit.m");
    cc::Build::new()
        .file("src/appkit.m")
        .flag("-fobjc-arc")
        .compile("ras_appkit");
    println!("cargo:rustc-link-lib=framework=AppKit");
}
