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
            cudart_search();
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

/// The nvcc cc-rs compiles with: NVCC_<target>, NVCC_<target with underscores>,
/// HOST_NVCC (TARGET_NVCC when cross compiling), NVCC, then nvcc from PATH.
/// tools/cuda_preflight.py resolves it the same way.
#[cfg(feature = "cuda")]
fn nvcc() -> std::ffi::OsString {
    use std::env;
    let target = env::var("TARGET").unwrap_or_default();
    let kind = if env::var("HOST").ok().as_deref() == Some(&target) {
        "HOST"
    } else {
        "TARGET"
    };
    let keys = [
        format!("NVCC_{target}"),
        format!("NVCC_{}", target.replace(['-', '.'], "_")),
        format!("{kind}_NVCC"),
        "NVCC".to_string(),
    ];
    for key in &keys {
        println!("cargo::rerun-if-env-changed={key}");
    }
    keys.iter()
        .find_map(env::var_os)
        .unwrap_or_else(|| "nvcc".into())
}

/// cc-rs links cudart_static but only searches <nvcc>/../targets/<arch>-linux/lib.
/// Toolkits with other layouts, such as NVIDIA's pip wheels, keep it where nvcc
/// itself links from, so add each directory nvcc would pass that contains it.
/// tools/cuda_preflight.py checks the same directories.
#[cfg(feature = "cuda")]
fn cudart_search() {
    use std::{path::Path, process::Command};
    let nvcc = nvcc();
    let Ok(out) = Command::new(&nvcc)
        .args(["--dryrun", "-x", "cu", "/dev/null", "-o", "/dev/null"])
        .output()
    else {
        return;
    };
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    let Some(libraries) = text.lines().find_map(|l| l.strip_prefix("#$ LIBRARIES=")) else {
        return;
    };
    // Even pieces lie outside double quotes and split on spaces; odd pieces are quoted.
    let words = libraries.split('"').enumerate().flat_map(|(i, piece)| {
        if i % 2 == 1 {
            vec![piece]
        } else {
            piece.split_whitespace().collect()
        }
    });
    for dir in words.filter_map(|w| w.strip_prefix("-L")) {
        if Path::new(dir).join("libcudart_static.a").is_file() {
            println!("cargo::rustc-link-search=native={dir}");
        }
    }
}
