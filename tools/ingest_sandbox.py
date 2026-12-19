# SPDX-License-Identifier: GPL-3.0-or-later
"""Launch Blender with a read-only input tree and private writable output."""
import json
from pathlib import Path
import shutil
import sys


def isolate(command, inputs, output):
    executable = Path(command[0]).resolve()
    reads = {Path(path).resolve() for path in inputs}
    output = Path(output).resolve()
    if sys.platform == "darwin":
        launcher = shutil.which("sandbox-exec")
        if not launcher:
            raise OSError("sandbox-exec is unavailable")
        # Homebrew's Blender command is a shell wrapper. Launch the app
        # directly so no general-purpose shell needs execute permission.
        if executable.parent.name == ".homebrew-command-wrappers" and executable.name == "blender":
            executable = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if executable.parent.name != "MacOS" or not executable.is_file():
            raise OSError("pass the Blender.app/Contents/MacOS/Blender binary for sandboxing")
        reads.update((executable.parents[1], output))

        def literal(path):
            return json.dumps(str(path), ensure_ascii=False)

        read_paths = " ".join("(subpath %s)" % literal(path) for path in sorted(reads))
        profile = """
(version 1)
(deny default)
(import "system.sb")
(allow file-map-executable (subpath %s))
(allow process-exec (literal %s))
(allow sysctl-read mach-lookup iokit-open file-read-metadata)
(allow file-read* (subpath "/System/Library") (subpath "/usr/lib") (subpath "/usr/share")
 (subpath "/Library/Fonts") (subpath "/dev") (subpath "/private/etc")
 %s)
(allow file-write* (literal "/dev/null") (subpath %s))
""" % (literal(executable.parents[1]), literal(executable), read_paths, literal(output))
        return [launcher, "-p", profile, str(executable), *command[1:]]
    if sys.platform.startswith("linux"):
        launcher = shutil.which("bwrap")
        if not launcher:
            raise OSError("install bubblewrap to use --sandbox")
        args = [launcher, "--unshare-all", "--die-with-parent", "--new-session", "--proc", "/proc",
                "--dev", "/dev", "--tmpfs", "/tmp"]
        for path in ("/usr", "/lib", "/lib64", "/bin", "/etc/fonts", "/etc/ld.so.cache", "/etc/localtime"):
            if Path(path).exists():
                reads.add(Path(path))
        # Some distribution builds link GPU runtime libraries even in
        # background mode. Keep the rest of /opt outside the namespace.
        for runtime in ("/opt/rocm/lib", "/opt/cuda/lib64", "/opt/intel/oneapi/compiler/latest/lib"):
            if Path(runtime).is_dir():
                reads.add(Path(runtime))
        if Path("/usr") not in executable.parents:
            reads.add(executable.parent)
        for path in sorted(reads):
            args.extend(["--ro-bind", str(path), str(path)])
        return [*args, "--bind", str(output), str(output), "--chdir", str(output), "--",
                str(executable), *command[1:]]
    raise OSError("no ingestion sandbox for this OS")
