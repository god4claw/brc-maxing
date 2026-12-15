from pathlib import Path
import tempfile
from unittest import TestCase, skipIf
from unittest.mock import patch

import brc


class MacInstall(TestCase):
    def test_existing_source_must_match(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(brc, "BASE", root), patch.object(brc, "run") as run:
                stamp = root / ".brc-revision"
                with self.assertRaises(SystemExit):
                    brc.mac_source()
                stamp.write_text("other")
                with self.assertRaises(SystemExit):
                    brc.mac_source()
                stamp.write_text(brc.SHA)
                brc.mac_source()
                run.assert_not_called()

    @skipIf(brc.WIN, "macOS symlinks")
    def test_switch_zip_but_leave_real_skill_directory_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            new = home / "Новая папка"
            old = home / "Old" / "skills/brc-maxing"
            old.mkdir(parents=True)
            (old / "SKILL.md").write_text("old")
            (old.parents[1] / "brc.py").touch()
            (new / "skills/brc-maxing").mkdir(parents=True)
            with (
                patch.object(Path, "home", return_value=home),
                patch.object(brc, "ROOT", new),
            ):
                link = home / ".codex/skills/brc-maxing"
                link.parent.mkdir(parents=True)
                link.symlink_to(old, target_is_directory=True)
                brc.link_skill("codex")
                brc.link_skill("codex")
                self.assertEqual(link.resolve(), (new / "skills/brc-maxing").resolve())
                self.assertEqual((old / "SKILL.md").read_text(), "old")
                link.unlink()
                link.mkdir()
                with self.assertRaises(SystemExit):
                    brc.link_skill("codex")
                self.assertFalse(link.is_symlink())
