"""Rootless installation must expose tns in subsequent shell sessions."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class InstallerPathTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / "home"
        self.home.mkdir()
        self.bin = self.home / "local bin"
        self.env = {**os.environ, "HOME": str(self.home), "SHELL": "/bin/bash",
                    "PATH": "/usr/bin:/bin", "PYTHON": sys.executable,
                    "XDG_CONFIG_HOME": str(self.home / "config"),
                    "TENSORNETS_REPO": str(ROOT), "TENSORNETS_BRANCH": "main"}
        self.env.pop("TENSORNETS_TARBALL_URL", None)
        self.env.pop("TENSORNETS_HOME", None)
        self.env.pop("BASH_ENV", None)
        self.env.pop("ZDOTDIR", None)
        self.args = ["--prefix", str(self.home / "app"), "--bin-dir", str(self.bin),
                     "--config-dir", str(self.home / "tns-config"),
                     "--no-install", "--no-systemd", "--yes"]

    def install(self, *args, bootstrap=False):
        cmd = (["bash", "-s", "--"] if bootstrap else ["bash", str(ROOT / "setup.sh")])
        result = subprocess.run(cmd + self.args + list(args), env=self.env,
                                input=(ROOT / "install.sh").read_text() if bootstrap else None,
                                cwd=self.home, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_piped_bootstrap_installs_path_for_bash_and_reinstall_is_idempotent(self):
        rc = self.home / ".bashrc"
        login = self.home / ".bash_profile"
        rc.write_text("# existing bash configuration\n")
        login.write_text('. "$HOME/.bashrc"\n')
        out = self.install(bootstrap=True)
        self.assertIn("Configured CLI PATH", out)
        self.assertTrue((self.bin / "tns").is_file())
        before = (rc.read_bytes(), login.read_bytes())
        self.assertTrue(before[0].startswith(b"# existing bash configuration\n"))
        self.assertTrue(before[1].startswith(b'. "$HOME/.bashrc"\n'))
        self.install(bootstrap=True)
        self.assertEqual(before, (rc.read_bytes(), login.read_bytes()))
        # Source exactly the files Bash uses, twice, under a PATH lacking tns.
        result = subprocess.run(["bash", "--noprofile", "--norc", "-c",
                                 '. "$HOME/.bash_profile"; . "$HOME/.bashrc"; command -v tns; printf "%s\\n" "$PATH"; tns --help >/dev/null'],
                                env=self.env, cwd=self.home, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        location, path = result.stdout.splitlines()
        self.assertEqual(location, str(self.bin / "tns"))
        self.assertEqual(path.split(os.pathsep).count(str(self.bin)), 1)

    def test_zsh_custom_config_directory(self):
        self.env.update(SHELL="/bin/zsh", ZDOTDIR=str(self.home / "zdot"))
        self.install()
        rc = Path(self.env["ZDOTDIR"]) / ".zshrc"
        self.assertIn(str(self.bin), rc.read_text())
        self.assertIn(str(self.bin), rc.with_name(".zprofile").read_text())
        if shutil.which("zsh"):
            r = subprocess.run(["zsh", "-ic", "command -v tns; print -r -- $PATH"],
                               env=self.env, cwd=self.home, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            where, path = r.stdout.splitlines()
            self.assertEqual(where, str(self.bin / "tns"))
            self.assertEqual(path.split(os.pathsep).count(str(self.bin)), 1)

    def test_fish_conf_d(self):
        self.env["SHELL"] = "/usr/bin/fish"
        self.install()
        conf = Path(self.env["XDG_CONFIG_HOME"]) / "fish/conf.d/tensornets-path.fish"
        original = conf.read_bytes()
        self.assertIn(b"if not contains --", original)
        self.assertIn(str(self.bin).encode(), original)
        self.install()
        self.assertEqual(conf.read_bytes(), original)
        if shutil.which("fish"):
            r = subprocess.run(["fish", "-c", "command -v tns; string join : $PATH"],
                               env=self.env, cwd=self.home, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            where, path = r.stdout.splitlines()
            self.assertEqual(where, str(self.bin / "tns"))
            self.assertEqual(path.split(os.pathsep).count(str(self.bin)), 1)

    def test_no_path_and_dry_run_do_not_touch_user_files(self):
        self.install("--dry-run")
        self.assertFalse((self.home / ".bashrc").exists())
        self.assertFalse((self.home / ".profile").exists())
        self.install("--no-path")
        self.assertFalse((self.home / ".bashrc").exists())
        self.assertFalse((self.home / ".profile").exists())
        self.assertTrue((self.bin / "tns").is_file())


if __name__ == "__main__":
    unittest.main()
