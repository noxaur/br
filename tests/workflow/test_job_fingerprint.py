"""tools/job_fingerprint.py: which changes move the cache key, and when it bypasses the cache."""
import os
from pathlib import Path
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import job_fingerprint as fp  # noqa: E402

DIGEST = "ab" * 32
TRIPLE = "x86_64-unknown-linux-gnu"
MAC = "aarch64-apple-darwin"


class Fake:
    """Answers probes from a table keyed by the command's first two words and logs every call."""

    def __init__(self, triple=TRIPLE):
        self.calls = []
        self.out = {
            ("rustc", "-vV"): "rustc 1.102.0-nightly (995a63205 2026-12-14)\nhost: %s\n" % triple,
            ("cargo", "-vV"): "cargo 1.102.0-nightly (7eba9fe95 2026-12-11)\n",
            ("ld", "--version"): "GNU ld (GNU Binutils) 2.47\n",
            ("ld", "-v"): ("", "@(#)PROGRAM:ld PROJECT:ld-1115.7.3\n"),
            ("cc", "--version"): "cc (GCC) 16.2.1\n",
            ("c++", "--version"): "c++ (GCC) 16.2.1\n",
            ("xcrun", "--sdk"): None,  # set by tests that need an SDK
        }

    def __call__(self, args):
        self.calls.append(list(args))
        key = (os.path.basename(args[0]), args[1])
        if key not in self.out:
            key = (os.path.basename(args[0]), args[-1])
        value = self.out.get(key)
        if isinstance(value, Exception):
            raise value
        if value is None:
            raise fp.Uncertain("no such tool: %s" % args[0])
        return value if isinstance(value, tuple) else (value, "")

    def ran(self, name):
        return any(os.path.basename(c[0]) == name for c in self.calls)


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.home = self.tmp / "cargo-home"
        self.home.mkdir()
        self.bin = self.tmp / "bin"
        self.env = {"PATH": str(self.bin), "HOME": str(self.tmp), "CARGO_HOME": str(self.home)}
        for name in ("rustc", "cargo", "ld", "cc", "c++", "clang", "clang++", "ccache", "sccache", "g++-14"):
            self.tool(name)
        self.probe = Fake()

    def tool(self, name, folder=None, body="#!/bin/sh\n"):
        """An executable on PATH; probes are faked, but PATH resolution and stat are real."""
        path = (folder or self.bin) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)
        return path

    def checkout(self, name="job"):
        """A fresh job directory, as the transport unpacks one per job."""
        root = Path(tempfile.mkdtemp(prefix=name, dir=self.tmp))
        (root / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "nightly-2026-12-15"\n')
        return root

    def key(self, backend="cpu", root=None, digest=DIGEST, env=None, system="linux", probe=None):
        return fp.cache_key(root or self.checkout(), backend, digest, env=env or self.env,
                            system=system, machine="x86_64", probe=probe or self.probe)


class Keys(Base):
    def test_stable_across_fresh_job_directories(self):
        first = self.key()
        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertEqual(first, self.key())
        self.assertEqual(first, self.key(root=self.checkout("other")))

    def test_inputs_that_change_the_key(self):
        base = self.key()
        self.assertNotEqual(base, self.key(digest="cd" * 32))
        changed = {
            "rustc": (("rustc", "-vV"), "rustc 1.103.0-nightly (aaaaaaaaa 2026-12-20)\nhost: %s\n" % TRIPLE),
            "cargo": (("cargo", "-vV"), "cargo 1.103.0-nightly\n"),
            "linker": (("cc", "--version"), "cc (GCC) 16.3.0\n"),
            "ld": (("ld", "--version"), "GNU ld (GNU Binutils) 2.48\n"),
        }
        for what, (probe_key, text) in changed.items():
            with self.subTest(what):
                probe = Fake()
                probe.out[probe_key] = text
                self.assertNotEqual(base, self.key(probe=probe))

    def _with_nvcc(self):
        self.tool("nvcc")
        self.probe.out[("nvcc", "--version")] = "Cuda compilation tools, release 13.1, V13.1.80\n"
        return self.env

    def test_backend_changes_the_key(self):
        self.assertNotEqual(self.key("cpu"), self.key("cuda", env=self._with_nvcc()))

    def test_flags_and_overrides_change_the_key(self):
        base = self.key()
        for extra in ({"RUSTFLAGS": "-C target-cpu=native"},
                      {"CARGO_ENCODED_RUSTFLAGS": "-Copt-level=1"},
                      {"CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS": "-Ctarget-cpu=native"},
                      {"CARGO_PROFILE_RELEASE_LTO": "fat"},
                      {"CFLAGS_x86_64-unknown-linux-gnu": "-O1"},
                      {"CXXFLAGS": "-O1"},
                      {"CPPFLAGS": "-DBR_TEST"},
                      {"HOST_CPPFLAGS": "-DNDEBUG"},
                      {"CXXSTDLIB": ""},
                      {"HOST_CXXSTDLIB": "stdc++"},
                      {"CXXSTDLIB_aarch64-apple-darwin": "c++"},
                      {"CXXSTDLIB_STATIC_aarch64_apple_darwin": "1"},
                      {"LDFLAGS": "-L/opt/lib"},
                      {"HOST_CXX": "clang++"},
                      {"RUSTUP_TOOLCHAIN": "stable"},
                      {"NVCCFLAGS": "-arch=sm_90"},
                      {"MACOSX_DEPLOYMENT_TARGET": "14.0"},
                      {"SDKROOT": "/sdk"}):
            with self.subTest(extra):
                self.probe.out[("clang++", "--version")] = "clang version 21\n"
                self.assertNotEqual(base, self.key(env=dict(self.env, **extra)))

    def test_unrelated_environment_keeps_the_key(self):
        base = self.key()
        for extra in ({"PWD": "/tmp/job-1234"}, {"OLDPWD": "/x"}, {"TERM": "xterm"},
                      {"CARGO_TARGET_DIR": "/tmp/job-1234/target"}, {"CARGO_BUILD_JOBS": "4"},
                      {"BR_JOB_VERBOSE": "1"},
                      {"PATH": str(self.tmp / "empty") + os.pathsep + str(self.bin)},
                      {"CARGO_REGISTRIES_PRIVATE_TOKEN": "hunter2"}, {"CARGO_REGISTRY_TOKEN": "hunter2"},
                      {"CARGO_NET_OFFLINE": "true"}, {"CARGO_HTTP_PROXY": "http://proxy"},
                      {"CARGO_BUILD_SECRET_KEY": "x"}, {"CCACHE_DIR": "/tmp/ccache"},
                      {"MAKEFLAGS": "s -j8 --jobserver-auth=fifo:/tmp/GMfifo123"}, {"MAKEFLAGS": "ks"}):
            with self.subTest(extra):
                self.assertEqual(base, self.key(env=dict(self.env, **extra)))

    def test_target_linker_override_is_probed_and_keyed(self):
        base = self.key()
        env = dict(self.env, CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="clang")
        self.probe.out[("clang", "--version")] = "clang version 21\n"
        self.assertNotEqual(base, self.key(env=env))
        self.assertIn(["clang", "--version"], self.probe.calls)
        before = self.key(env=env)
        self.probe.out[("clang", "--version")] = "clang version 22\n"
        self.assertNotEqual(before, self.key(env=env))

    def test_cxx_override_is_probed_for_gpu_backends(self):
        env = dict(self._with_nvcc(), CXX="ccache g++-14")
        self.probe.out[("ccache", "g++-14")] = "g++-14 (GCC) 14.3.0\n"
        first = self.key("cuda", env=env)
        self.assertIn(["ccache", "g++-14", "--version"], self.probe.calls)
        self.probe.out[("ccache", "g++-14")] = "g++-14 (GCC) 14.4.0\n"
        self.assertNotEqual(first, self.key("cuda", env=env))

    def test_cargo_config_contents_change_the_key(self):
        root = self.checkout()
        base = self.key(root=root)
        (root / ".cargo").mkdir()
        (root / ".cargo/config.toml").write_text("[build]\nrustflags = ['-Ctarget-cpu=native']\n")
        in_checkout = self.key(root=root)
        self.assertNotEqual(base, in_checkout)
        (self.home / "config.toml").write_text("[profile.release]\nlto = true\n")
        with_home = self.key(root=root)
        self.assertNotEqual(in_checkout, with_home)
        (self.home / "config.toml").write_text("[profile.release]\nlto = false\n")
        self.assertNotEqual(with_home, self.key(root=root))

    def test_ancestor_config_keyed_by_contents_not_path(self):
        a, b = self.tmp / "a", self.tmp / "b"
        for parent in (a, b):
            (parent / ".cargo").mkdir(parents=True)
            (parent / ".cargo/config").write_text("[build]\njobs = 2\n")
        root_a, root_b = a / "job", b / "job"
        for root in (root_a, root_b):
            root.mkdir()
        self.assertEqual(self.key(root=root_a), self.key(root=root_b))
        (b / ".cargo/config").write_text("[build]\nincremental = false\n")
        self.assertNotEqual(self.key(root=root_a), self.key(root=root_b))

    def test_cargo_home_under_an_ancestor_keys_like_elsewhere(self):
        """A job unpacked under $HOME finds ~/.cargo as an ancestor too; it must key like one in /tmp."""
        home = self.tmp / ".cargo"
        home.mkdir()
        (home / "config.toml").write_text("[net]\noffline = true\n")
        env = dict(self.env, CARGO_HOME=str(home))
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside)
        self.assertEqual(self.key(root=self.checkout(), env=env), self.key(root=outside, env=env))

    def test_tool_replaced_on_path_changes_the_key(self):
        base = self.key()
        first = self.tmp / "first"
        self.tool("cc", first, "#!/bin/sh\n# a different cc reporting the same version\n")
        self.assertNotEqual(base, self.key(env=dict(self.env, PATH=str(first) + os.pathsep + str(self.bin))))

    def test_symlinked_spelling_of_one_tool_keeps_the_key(self):
        base = self.key()
        links = self.tmp / "links"  # like /opt/homebrew/bin -> Cellar, or ~/.cargo/bin proxies
        links.mkdir()
        for path in self.bin.iterdir():
            (links / path.name).symlink_to(path)
        self.assertEqual(base, self.key(env=dict(self.env, PATH=str(links))))

    def test_make_overrides_change_the_key(self):
        base = self.key()
        self.assertNotEqual(base, self.key(env=dict(self.env, MAKEFLAGS="s -j8 -- PROFILE=dev")))
        self.assertNotEqual(base, self.key(env=dict(self.env, MAKEFLAGS="es")))

    @unittest.skipUnless(sys.version_info >= (3, 11), "tomllib required")
    def test_cargo_sccache_identity_and_overrides(self):
        plain = self.key()
        config = self.home / "config.toml"
        config.write_text('[build]\nrustc-wrapper = "sccache"\n')
        self.assertIsNone(self.key())  # version probe fails
        for override in ("RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WRAPPER"):
            self.assertIsNotNone(self.key(env=dict(self.env, **{override: ""})))
        self.probe.out[("sccache", "--version")] = "sccache 0.10"
        first = self.key()
        self.assertIsNotNone(first)
        self.assertNotEqual(first, plain)
        self.assertEqual(first, self.key())
        self.probe.out[("sccache", "--version")] = "sccache 0.11"
        second = self.key()
        self.assertNotEqual(first, second)
        self.tool("sccache", body="#!/bin/sh\nexit 0\n")
        self.assertNotEqual(second, self.key())
        config.write_text('build.rustc-wrapper = "sccache"\n')
        self.assertIsNotNone(self.key())
        (self.bin / "sccache").unlink()
        self.assertIsNone(self.key())
        config.unlink()
        self.assertEqual(plain, self.key())

    def test_rustc_and_wrapper_overrides_are_probed(self):
        base = self.key()
        rustc = self.tool("rustc", self.tmp / "toolchain/bin")
        self.probe.out[(str(rustc), "-vV")] = "rustc 1.90.0\nhost: %s\n" % TRIPLE
        self.assertNotEqual(base, self.key(env=dict(self.env, RUSTC=str(rustc))))
        self.assertIn([str(rustc), "-vV"], self.probe.calls)
        self.probe.out[("sccache", "--version")] = "sccache 0.10.0\n"
        wrapped = self.key(env=dict(self.env, RUSTC_WRAPPER="sccache"))
        self.assertNotEqual(base, wrapped)
        self.assertIn(["sccache", "--version"], self.probe.calls)
        self.probe.out[("sccache", "--version")] = "sccache 0.11.0\n"
        self.assertNotEqual(wrapped, self.key(env=dict(self.env, RUSTC_WRAPPER="sccache")))

    def test_private_values_never_enter_the_fingerprint(self):
        env = dict(self.env, CARGO_REGISTRIES_CORP_TOKEN="hunter2", CARGO_HTTP_PROXY="http://u:hunter2@p",
                   CARGO_NET_GIT_FETCH_WITH_CLI="true", NPM_TOKEN="hunter2")
        data = fp.fingerprint(self.checkout(), "cpu", DIGEST, env=env, system="linux",
                              machine="x86_64", probe=self.probe)
        self.assertNotIn("hunter2", repr(data))
        self.assertNotIn("CARGO_NET", repr(data))

    def test_cpu_runs_no_gpu_probes(self):
        self.key("cpu")
        for tool in ("nvcc", "xcrun", "metal", "c++", "nvidia-smi"):
            self.assertFalse(self.probe.ran(tool), tool)


class Mac(Base):
    def setUp(self):
        super().setUp()
        self.probe = Fake(MAC)
        self.sdk = self.tmp / "MacOSX.sdk"
        (self.sdk / "System/Library/CoreServices").mkdir(parents=True)
        (self.sdk / "SDKSettings.json").write_text('{"Version": "26.2"}')
        self.plist(self.sdk / "System/Library/CoreServices/SystemVersion.plist", ProductBuildVersion="25C50")
        self.probe.out[("xcrun", "--sdk")] = str(self.sdk) + "\n"
        self.os_plist = self.tmp / "SystemVersion.plist"
        self.metal_plist = self.tmp / "Metal.plist"
        self.plist(self.os_plist, ProductVersion="26.2", ProductBuildVersion="25C56")
        self.plist(self.metal_plist, CFBundleVersion="368.12")
        for name, value in (("SYSTEM_VERSION", str(self.os_plist)),
                            ("METAL_PLISTS", (str(self.tmp / "missing.plist"), str(self.metal_plist)))):
            patcher = mock.patch.object(fp, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def plist(path, **data):
        with open(path, "wb") as f:
            plistlib.dump(data, f)

    def mac(self, backend="metal", **kw):
        return self.key(backend, system="darwin", **kw)

    def test_metal_key_and_probes(self):
        first = self.mac()
        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertEqual(first, self.mac())
        self.assertTrue(self.probe.ran("xcrun"))
        self.assertIn(["c++", "--version"], self.probe.calls)
        self.assertIn(["ld", "-v"], self.probe.calls)
        self.assertFalse(self.probe.ran("metal"), "the standalone Metal compiler is never needed")
        self.assertFalse(self.probe.ran("nvcc"))

    def test_sdk_toolchain_and_runtime_changes_move_the_key(self):
        base = self.mac()
        steps = [
            lambda: (self.sdk / "SDKSettings.json").write_text('{"Version": "26.4"}'),
            lambda: self.plist(self.sdk / "System/Library/CoreServices/SystemVersion.plist",
                               ProductBuildVersion="25E1"),
            lambda: self.plist(self.os_plist, ProductVersion="26.3", ProductBuildVersion="25D1"),
            lambda: self.plist(self.metal_plist, CFBundleVersion="370.1"),
            lambda: self.probe.out.__setitem__(("c++", "--version"), "Apple clang version 18.0.0\n"),
            lambda: self.probe.out.__setitem__(("ld", "-v"), ("", "@(#)PROGRAM:ld PROJECT:ld-1200\n")),
        ]
        seen = {base}
        for step in steps:
            step()
            key = self.mac()
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_sdkroot_skips_xcrun(self):
        self.mac(env=dict(self.env, SDKROOT=str(self.sdk)))
        self.assertFalse(self.probe.ran("xcrun"))

    def test_cpu_on_mac_skips_metal_runtime(self):
        os.remove(self.metal_plist)
        self.assertIsNotNone(self.mac("cpu"))
        self.assertIsNone(self.mac("metal"))

    def test_mac_bypasses(self):
        cases = {
            "no xcrun SDK": lambda: self.probe.out.__setitem__(("xcrun", "--sdk"), None),
            "no SDK settings": lambda: os.remove(self.sdk / "SDKSettings.json"),
            "unreadable OS version": lambda: self.os_plist.write_bytes(b"not a plist"),
        }
        for what, breaks in cases.items():
            with self.subTest(what):
                self.setUp()
                breaks()
                self.assertIsNone(self.mac())


class Bypass(Base):
    def test_bad_arguments(self):
        self.assertIsNone(self.key("vulkan"))
        self.assertIsNone(self.key(digest="AB" * 32))
        self.assertIsNone(self.key(digest="ab" * 31))
        self.assertIsNone(self.key(digest=None))
        self.assertIsNone(self.key(root=self.tmp / "missing"))
        self.assertIsNone(self.key("metal"))  # Metal never builds on Linux
        self.assertIsNone(self.key("cuda", system="darwin"))

    def test_failing_or_missing_tools(self):
        for probe_key in (("rustc", "-vV"), ("cargo", "-vV"), ("cc", "--version"), ("ld", "--version")):
            for failure in (None, fp.Uncertain("timed out")):
                with self.subTest(probe_key, failure=failure):
                    probe = Fake()
                    probe.out[probe_key] = failure
                    self.assertIsNone(self.key(probe=probe))

    def test_rustc_without_host(self):
        self.probe.out[("rustc", "-vV")] = "rustc 1.102.0-nightly\n"
        self.assertIsNone(self.key())

    def test_cuda_without_nvcc(self):
        with mock.patch.object(fp, "NVCC_DIRS", ()):
            self.assertIsNone(self.key("cuda"))
            self.assertIsNone(self.key("cuda", env=dict(self.env, NVCC="")))
            self.assertIsNone(self.key("cuda", env=dict(self.env, NVCC="/nonexistent/nvcc")))

    def test_nvcc_override_wins_over_path(self):
        env = self._nvcc_on_path()
        other = self.tool("nvcc", self.tmp / "toolkit/bin")
        self.key("cuda", env=dict(env, NVCC_x86_64_unknown_linux_gnu=str(other)))
        self.assertIn([str(other), "--version"], self.probe.calls)

    def _nvcc_on_path(self):
        self.tool("nvcc")
        self.probe.out[("nvcc", "--version")] = "release 13.1\n"
        return self.env

    def test_failing_nvcc_bypasses(self):
        env = self._nvcc_on_path()
        self.assertIsNotNone(self.key("cuda", env=env))
        self.probe.out[("nvcc", "--version")] = None
        self.assertIsNone(self.key("cuda", env=env))

    def test_empty_compiler_override(self):
        self.assertIsNone(self.key(env=dict(self.env, CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=" ")))
        self.assertIsNone(self.key("cuda", env=dict(self._nvcc_on_path(), CXX="")))

    def test_unusual_overrides_bypass(self):
        self.tool("nvcc")
        self.probe.out[("nvcc", "--version")] = "release 13.1\n"
        for extra in ({"RUSTFLAGS": "-C linker=/opt/mold/cc"},
                      {"CARGO_ENCODED_RUSTFLAGS": "-Clink-arg=-fuse-ld=lld"},
                      {"CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS": "-Clinker=clang"},
                      {"NVCCFLAGS": "-ccbin=/usr/bin/g++-13"},
                      {"NVCC_CCBIN": "/usr/bin/g++-13"},
                      {"MAKEFILES": "/tmp/extra.mk"},
                      {"CXX": "g++ -m32"},
                      {"CXX": "env CC=x g++"},
                      {"CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER": "ccache cc"},
                      {"RUSTC_WRAPPER": "sccache --flag"}):
            with self.subTest(extra):
                self.assertIsNone(self.key("cuda", env=dict(self.env, **extra)))

    def test_unpinned_cargo_config_bypasses(self):
        for text in ('[build]\nrustc = "/opt/rustc"\n', '[build]\nrustc-wrapper = "./sccache"\n',
                     "[target.x86_64-unknown-linux-gnu]\nlinker = 'clang'\n",
                     "[target.x86_64-unknown-linux-gnu]\nrustflags = ['-C', 'link-arg=-fuse-ld=mold']\n",
                     '[env]\nCC = "clang"\n', 'include = ["other.toml"]\n'):
            with self.subTest(text):
                root = self.checkout()
                (root / ".cargo").mkdir()
                (root / ".cargo/config.toml").write_text(text)
                self.assertIsNone(self.key(root=root))
        root = self.checkout()
        (root / ".cargo").mkdir()
        (root / ".cargo/config.toml").write_text("# linker = 'clang' is commented out\n[build]\n")
        self.assertIsNotNone(self.key(root=root))

    def test_failing_wrapper_bypasses(self):
        self.assertIsNone(self.key(env=dict(self.env, RUSTC_WORKSPACE_WRAPPER="sccache")))
        self.assertIsNone(self.key(env=dict(self.env, RUSTC_WRAPPER="/missing/wrapper")))

    def test_tool_missing_from_path_bypasses(self):
        os.remove(self.bin / "cc")
        self.assertIsNone(self.key())

    def test_unreadable_cargo_config(self):
        root = self.checkout()
        (root / ".cargo/config.toml").mkdir(parents=True)  # a directory cannot be read as a file
        self.assertIsNone(self.key(root=root))

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root reads any file")
    def test_permission_denied_cargo_config(self):
        (self.home / "config.toml").write_text("[build]\n")
        (self.home / "config.toml").chmod(0)
        self.addCleanup((self.home / "config.toml").chmod, stat.S_IRUSR | stat.S_IWUSR)
        self.assertIsNone(self.key())


class Cli(unittest.TestCase):
    def test_prints_only_the_key_or_reason(self):
        env = dict(os.environ, RUSTFLAGS="-Clinker=/private/hunter2/cc")
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, str(ROOT / "tools/job_fingerprint.py"), tmp, "cpu", DIGEST],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(out.returncode, 1)
        self.assertEqual(out.stdout, "bypass: RUSTFLAGS chooses a linker or host compiler\n")
        self.assertNotIn("hunter2", out.stdout + out.stderr)

    def test_make_flags(self):
        self.assertEqual(fp.make_flags("s -j8 --jobserver-auth=fifo:/tmp/GMfifo1"), "")
        self.assertEqual(fp.make_flags("ks -- PROFILE=dev X=1"), "PROFILE=dev X=1")
        self.assertEqual(fp.make_flags("es"), "-e")
        self.assertEqual(fp.make_flags(" --environment-overrides"), "-e")


@unittest.skipUnless(shutil.which("rustc") and shutil.which("cargo") and shutil.which("cc")
                     and shutil.which("ld") and sys.platform.startswith("linux"), "needs a Rust toolchain")
class Real(unittest.TestCase):
    """The real probes on this machine: same key in two fresh checkouts of one commit."""

    def test_real_probes_are_stable(self):
        keys = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                shutil.copy(ROOT / "rust-toolchain.toml", tmp)
                keys.append(fp.cache_key(Path(tmp), "cpu", DIGEST))
        if keys[0] is None:
            self.skipTest("this machine's toolchain could not be fingerprinted")
        self.assertRegex(keys[0], r"^[0-9a-f]{64}$")
        self.assertEqual(keys[0], keys[1])


if __name__ == "__main__":
    unittest.main()
