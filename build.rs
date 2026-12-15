fn main() {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        println!("cargo::rerun-if-changed=src");
        #[cfg(feature = "cuda")]
        {
            println!("cargo::rerun-if-env-changed=NVCCFLAGS");
            // Keep separate modules so the linear path avoids loading BVH code.
            for name in ["cuda", "cuda_bvh"] {
                let mut build = cc::Build::new();
                build.cuda(true).std("c++17").file(format!("src/{name}.cu"));
                if std::env::var_os("NVCCFLAGS").is_some() {
                    build.try_flags_from_environment("NVCCFLAGS").unwrap();
                }
                build.compile(name);
            }
        }
        #[cfg(feature = "metal")]
        {
            cc::Build::new()
                .cpp(true)
                .std("c++17")
                .flag("-fobjc-arc")
                .file("src/metal.mm")
                .compile("metal");
            println!("cargo::rustc-link-lib=objc");
            println!("cargo::rustc-link-lib=framework=Metal");
            println!("cargo::rustc-link-lib=framework=Foundation");
        }
    }
}
