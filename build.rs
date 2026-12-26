/// Turns a failed CUDA compile into one Cargo error that says what to fix.
#[cfg(feature = "cuda")]
mod cuda_errors {
    /// Stop the build with `message` as Cargo's headline error rather than a panic
    /// buried under cc's log.
    pub fn cuda_error(message: &str) -> ! {
        println!(
            "cargo::error=CUDA build failed: {message}. `make cuda-preflight` checks the whole \
             toolchain; `make build/br` builds the CPU renderer without CUDA"
        );
        std::process::exit(1);
    }

    /// Work out why cc could not compile `src/gpu/cuda/{name}.cu`. Runs only after a failure,
    /// so successful builds pay nothing: one `nvcc --version` and one preprocess of
    /// `cuda_runtime.h` with the exact command cc used, ccbin and NVCCFLAGS included.
    pub fn cuda_diagnosis(build: &cc::Build, name: &str, cc_error: &str) -> String {
        use std::{env, io::ErrorKind, process::Command};
        let tool = match build.try_get_compiler() {
            Ok(tool) => tool,
            Err(e) => return format!("cc could not set up nvcc: {e}"),
        };
        let nvcc = tool.path().display().to_string();
        let key = super::nvcc_override().map_or_else(|| "NVCC".into(), |(key, _)| key);
        match Command::new(tool.path()).arg("--version").output() {
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return if nvcc.is_empty() {
                    format!("{key} is set but empty. Unset it or set it to /path/to/nvcc")
                } else if tool.path().components().count() > 1 {
                    format!("{nvcc} does not exist. Point {key} at the toolkit's bin/nvcc")
                } else if nvcc == "nvcc" {
                    "nvcc is not on PATH. Install the CUDA toolkit (on Arch: pacman -S cuda) and add \
                     its bin directory to PATH (/opt/cuda/bin), or set NVCC=/path/to/nvcc"
                        .into()
                } else {
                    format!(
                        "{key}={nvcc} is not on PATH. Set {key} to an nvcc on PATH or to \
                         /path/to/nvcc, or unset it to use nvcc"
                    )
                };
            }
            Err(e) => return format!("cannot run {nvcc}: {e}"),
            Ok(out) if !out.status.success() => {
                return format!(
                    "{nvcc} --version failed: {}. Reinstall the CUDA toolkit or set NVCC",
                    excerpt(&out.stderr)
                );
            }
            Ok(_) => {}
        }

        let out_dir = env::var("OUT_DIR").unwrap_or_else(|_| ".".into());
        let probe = std::path::Path::new(&out_dir).join("br_cuda_header_probe.cu");
        let output = std::fs::write(&probe, "#include <cuda_runtime.h>\n").and_then(|()| {
            tool.to_command()
                .args(["-E", "-x", "cu"])
                .arg(&probe)
                .args(["-o", "/dev/null"])
                .output()
        });
        let Ok(output) = output else {
            return format!(
                "nvcc could not compile src/gpu/cuda/{name}.cu ({cc_error}); see its output above"
            );
        };
        let stderr = String::from_utf8_lossy(&output.stderr);
        let lower = stderr.to_lowercase();
        let ccbin = tool
            .args()
            .iter()
            .filter_map(|a| a.to_str()?.strip_prefix("-ccbin="))
            .next_back()
            .unwrap_or("the default host compiler")
            .to_string();
        let flags = env::var("NVCCFLAGS").ok().filter(|f| !f.trim().is_empty());

        if [
            "host compiler",
            "unsupported gnu",
            "unsupported clang",
            "ccbin",
        ]
        .iter()
        .any(|s| lower.contains(s))
        {
            format!(
                "nvcc rejected host compiler {ccbin} ({}). Cargo passes CXX (default c++) to nvcc \
                 as -ccbin, so set CXX to a version this nvcc supports, for example CXX=g++-14",
                excerpt(&output.stderr)
            )
        } else if missing_runtime_header(&stderr) {
            format!(
                "{nvcc} cannot find cuda_runtime.h ({}). Install the CUDA runtime headers that \
                 match this nvcc, or point NVCC at a complete toolkit",
                excerpt(&output.stderr)
            )
        } else if let (false, Some(flags)) = (output.status.success(), &flags) {
            format!(
                "nvcc rejects NVCCFLAGS=\"{flags}\" ({}). Fix or unset NVCCFLAGS",
                excerpt(&output.stderr)
            )
        } else if !output.status.success() {
            format!(
                "nvcc cannot preprocess cuda_runtime.h: {}",
                excerpt(&output.stderr)
            )
        } else if let Some(flags) = flags {
            format!(
                "nvcc failed on src/gpu/cuda/{name}.cu with NVCCFLAGS=\"{flags}\"; its errors are above. \
                 Check that the flags suit this nvcc (nvcc --list-gpu-arch), or unset NVCCFLAGS"
            )
        } else {
            format!(
                "nvcc failed on src/gpu/cuda/{name}.cu although the toolkit and host compiler work; its \
                 errors are above"
            )
        }
    }

    /// Whether the compiler says cuda_runtime.h itself is missing. A missing header
    /// that cuda_runtime.h includes also prints cuda_runtime.h, in the include chain
    /// and as the location, so look only at the file each error names.
    fn missing_runtime_header(stderr: &str) -> bool {
        stderr.lines().any(|line| {
            let Some((_, message)) = line.split_once("error:") else {
                return false;
            };
            // gcc: `cuda_runtime.h: No such file`; clang: `'cuda_runtime.h' file not
            // found`; nvcc's front end: `cannot open source file "cuda_runtime.h"`.
            let message = message.trim();
            let file = message
                .strip_prefix("cannot open source file")
                .unwrap_or(message)
                .trim_start()
                .trim_start_matches(['\'', '"', '<']);
            file.strip_prefix("cuda_runtime.h")
                .is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
        })
    }

    /// The lines of compiler output most likely to name the problem, on one line.
    fn excerpt(bytes: &[u8]) -> String {
        let text = String::from_utf8_lossy(bytes);
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let hits: Vec<&str> = lines
            .iter()
            .copied()
            .filter(|l| {
                let l = l.to_lowercase();
                l.contains("error") || l.contains("fatal") || l.contains("unsupported")
            })
            .collect();
        let pick = if hits.is_empty() { &lines } else { &hits };
        let joined = pick.iter().take(2).copied().collect::<Vec<_>>().join(" | ");
        if joined.is_empty() {
            "no output".into()
        } else {
            joined
        }
    }
}

#[path = "src/shader/blackbody.rs"]
mod blackbody;

// Emit the same fitted intervals for Metal and CUDA as the CPU interpreter.
fn device_blackbody() -> String {
    let mut code = String::from(
        "BR_SHADER(BR_FN BR_VEC blackbody(float k) {
            if (k<800) return {5.4132943f,0,0};
            float t=k/1000.0f;\n",
    );
    for (end, coefficients) in blackbody::BANDS {
        let [a, b, c, d, e, f, g, h, i, j] = coefficients.map(|x| format!("{x:?}f"));
        code.push_str(&format!(
            "if (k<{end}) return {{{a}/t + {b} + {c}*t, {d}/t + {e} + {f}*t,
             higher(0,{g} + t*({h} + t*({i} + t*{j})))}};\n"
        ));
    }
    code.push_str("return {0.8262955f,0.994508f,1.5663077f};})");
    code
}

// Scalar instruction set. Expressions use the common subset of Rust, CUDA and
// Metal. Register zero supplies unused operands. Opcode zero loads a literal.
fn shader_ops() {
    let ops = [
        ("Add", "a + b"),
        ("Sub", "a - b"),
        ("Mul", "a * b"),
        ("Div", "safe_div(a, b)"),
        ("Min", "lower(a, b)"),
        ("Max", "higher(a, b)"),
        ("Mix", "b + a * (c - b)"),
        ("Clamp", "lower(higher(a, b), c)"),
        ("Floor", "floor(a)"),
        ("Ceil", "ceil(a)"),
        ("Fract", "a - floor(a)"),
        ("Sqrt", "sqrt(higher(a, 0.0))"),
        ("Sin", "sin(a)"),
        ("Cos", "cos(a)"),
        ("Mod", "safe_mod(a, b)"),
        ("FloorMod", "safe_floor_mod(a, b)"),
        ("Pow", "safe_pow(a, b)"),
        ("Fresnel", "shader_fresnel(a, b)"),
        ("Facing", "shader_facing(a, b)"),
        ("Atan2", "atan2(a, b)"),
        ("Asin", "safe_asin(a)"),
        ("Ln", "natural_log(a)"),
    ];
    let integer_ops = [
        ("add", 2),
        ("subtract", 2),
        ("multiply", 2),
        ("multiply_add", 3),
        ("divide", 2),
        ("divide_floor", 2),
        ("divide_ceil", 2),
        ("divide_round", 2),
        ("modulo", 2),
        ("floored_modulo", 2),
        ("power", 2),
        ("minimum", 2),
        ("maximum", 2),
        ("absolute", 1),
        ("negate", 1),
        ("sign", 1),
        ("gcd", 2),
        ("lcm", 2),
    ];
    let mut integer_parser = String::new();
    let mut variants = String::new();
    let mut rust = String::new();
    let mut device = String::new();
    for (i, (name, expr)) in ops.iter().enumerate() {
        let code = i + 1;
        variants.push_str(&format!("{name} = {code},"));
        rust.push_str(&format!("{code} => {expr},"));
        device.push_str(&format!("case {code}: return {expr};\n"));
    }
    for (i, (name, arity)) in integer_ops.iter().enumerate() {
        integer_parser.push_str(&format!("(\"int_{name}\",{arity}) => Some({i}),"));
    }
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(
        out.join("shader_ops.rs"),
        format!(
            "#[derive(Clone, Copy)] enum Op {{ {variants} }}
        fn integer_op(name: &str, arity: usize) -> Option<u8> {{
            match (name,arity) {{ {integer_parser} _ => None }}
        }}
        fn apply(op: u8, a: f32, b: f32, c: f32) -> f32 {{
            match op {{ {rust} _ => unreachable!() }}
        }}"
        ),
    )
    .unwrap();
    std::fs::write(
        out.join("shader_ops.inc"),
        format!(
            "BR_SHADER(BR_FN float shaderApply(int op, float a, float b, float c) {{
            switch(op) {{ {device} default: return 0; }}
        }})\n{}",
            device_blackbody()
        ),
    )
    .unwrap();
}

fn main() {
    println!("cargo::rerun-if-changed=src/shader/blackbody.rs");
    shader_ops();
    println!("cargo:rerun-if-changed=src/materials/sheen_ltc.rs");
    #[expect(
        clippy::approx_constant,
        reason = "Cycles table samples are not mathematical constants"
    )]
    let table: [f32; 3072] = include!("src/materials/sheen_ltc.rs");
    println!("cargo:rerun-if-changed=src/materials/film_cmf.rs");
    #[expect(
        clippy::excessive_precision,
        reason = "preserve the converted Cycles table verbatim"
    )]
    let film: [f32; 3072] = include!("src/materials/film_cmf.rs");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    for (name, data) in [("sheenTable", table), ("filmTable", film)] {
        let values = data
            .iter()
            .map(|x| format!("{x:.8e}f"))
            .collect::<Vec<_>>()
            .join(",");
        let source = format!(
            "#ifdef __CUDACC__\nstatic __device__ __constant__ float {name}[]={{ {values} }};\n\
             #else\nBR_SHADER(constant float {name}[]={{ {values} }};)\n#endif\n"
        );
        std::fs::write(out.join(format!("{name}.inc")), source).unwrap();
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        // Cargo tracks the Rust modules separately. Only rebuild the native
        // kernels for their own sources, shared headers or generated inputs.
        println!("cargo::rerun-if-changed=src/gpu/shared");
        #[cfg(feature = "cuda")]
        {
            println!("cargo::rerun-if-changed=src/gpu/cuda");
            println!("cargo::rerun-if-env-changed=NVCCFLAGS");
            // Keep separate modules so lazy loading JITs only what a render launches: the
            // linear path skips BVH code, br_render skips the grouped kernels.
            for name in ["cuda", "cuda_bvh", "cuda_grouped", "cuda_bvh_grouped"] {
                let mut build = cc::Build::new();
                build
                    .include("src/gpu/shared")
                    .include(std::env::var_os("OUT_DIR").unwrap())
                    .cuda(true)
                    .std("c++17")
                    .file(format!("src/gpu/cuda/{name}.cu"));
                if std::env::var_os("NVCCFLAGS").is_some()
                    && let Err(e) = build.try_flags_from_environment("NVCCFLAGS")
                {
                    cuda_errors::cuda_error(&format!(
                        "cannot read NVCCFLAGS ({e}). Set it to space-separated nvcc flags, or unset it"
                    ));
                }
                if let Err(e) = build.try_compile(name) {
                    cuda_errors::cuda_error(&cuda_errors::cuda_diagnosis(
                        &build,
                        name,
                        &e.to_string(),
                    ));
                }
            }
            cudart_search();
        }
        #[cfg(feature = "metal")]
        {
            println!("cargo::rerun-if-changed=src/gpu/metal");
            cc::Build::new()
                .include("src/gpu/shared")
                .include(std::env::var_os("OUT_DIR").unwrap())
                .cpp(true)
                .std("c++17")
                .flag("-fobjc-arc")
                .file("src/gpu/metal/metal.mm")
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
    for key in nvcc_keys() {
        println!("cargo::rerun-if-env-changed={key}");
    }
    nvcc_override().map_or_else(|| "nvcc".into(), |(_, value)| value)
}

/// The NVCC variables in the order cc-rs reads them.
#[cfg(feature = "cuda")]
fn nvcc_keys() -> [String; 4] {
    use std::env;
    let target = env::var("TARGET").unwrap_or_default();
    let kind = if env::var("HOST").ok().as_deref() == Some(&target) {
        "HOST"
    } else {
        "TARGET"
    };
    [
        format!("NVCC_{target}"),
        format!("NVCC_{}", target.replace(['-', '.'], "_")),
        format!("{kind}_NVCC"),
        "NVCC".to_string(),
    ]
}

/// The first NVCC variable that is set, even to an empty value, as cc-rs takes it.
#[cfg(feature = "cuda")]
fn nvcc_override() -> Option<(String, std::ffi::OsString)> {
    nvcc_keys()
        .into_iter()
        .find_map(|key| std::env::var_os(&key).map(|value| (key, value)))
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
