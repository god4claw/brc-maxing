"""Cross-platform bootstrap. Run with the system Python, from any working directory."""

from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
PY = ROOT / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")
BASE = ROOT / ".runtime/scrawler"
SHA = "ed97ff135c8aee81236265cba5a3ec783ee60fab"


def run(*cmd, cwd=ROOT):
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def mac_source():
    """The /usr/bin/git stub on a new Mac requires developer tools."""
    stamp = BASE / ".brc-revision"
    if BASE.exists():
        if stamp.is_file() and stamp.read_text().strip() == SHA:
            return
        sys.exit(f"Проверьте версию Scrawler в {BASE}. Папка не изменена.")
    BASE.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BASE.parent) as tmp:
        bundle = Path(tmp) / "source.tar.gz"
        run(
            "curl",
            "-fsSL",
            "--retry",
            "3",
            f"https://codeload.github.com/Levos06/Scrawler-open/tar.gz/{SHA}",
            "-o",
            bundle,
        )
        expected = "8c8d0bad9ad22b8fafcae66ebce805fa288f6eab53e09906fabc23de127555ee"
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != expected:
            sys.exit("Не совпала контрольная сумма исходников Scrawler.")
        with tarfile.open(bundle) as archive:
            archive.extractall(tmp, filter="data")
        src = Path(tmp) / f"Scrawler-open-{SHA}"
        (src / stamp.name).write_text(SHA)
        src.rename(BASE)


def repair_math():
    npm = shutil.which("npm")
    if not npm or not shutil.which("node"):
        sys.exit(
            "Установите Node.js 22.17+ с npm, затем перезапустите терминал или Codex."
        )
    folder = BASE / "tools/mathjax"
    if not (folder / "layout.mjs").is_file():
        sys.exit("Сначала запустите brc.py install.")
    shutil.copyfile(
        ROOT / "scripts/mathjax/package-lock.json", folder / "package-lock.json"
    )
    run(npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund", cwd=folder)


def git_source():
    if not (BASE / ".git").is_dir():
        run("git", "init", BASE)
    if subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=BASE, capture_output=True
    ).returncode:
        run(
            "git",
            "fetch",
            "--depth",
            "1",
            "https://github.com/Levos06/Scrawler-open.git",
            SHA,
            cwd=BASE,
        )
        run("git", "checkout", "--detach", SHA, cwd=BASE)
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
        ).strip()
        != SHA
    ):
        sys.exit(
            "Версия Scrawler отличается. Сохраните изменения и переместите .runtime/scrawler перед установкой."
        )


def install(cuda=False):
    if sys.version_info[:2] != (3, 12):
        sys.exit("Запустите установку с Python 3.12.")
    use_archive = sys.platform == "darwin" and not (BASE / ".git").is_dir()
    tools = ["node", "npm", "curl"]
    if not use_archive:
        tools.append("git")
    for tool in tools:
        if not shutil.which(tool):
            sys.exit(f"Для установки нужен {tool}.")
    npm = shutil.which("npm")
    run(sys.executable, "-m", "venv", ROOT / ".venv")
    pip = [PY, "-m", "pip", "install"]
    if cuda:
        if sys.platform not in ("linux", "win32"):
            sys.exit(
                "CUDA поддерживается на Windows и Linux. Для Apple Silicon запустите обычную установку."
            )
        run(
            *pip,
            "torch==2.14.1+cu126",
            "--index-url",
            "https://download.pytorch.org/whl/cu126",
        )
    elif sys.platform in ("linux", "win32"):
        run(
            *pip, "torch>=2.7,<3", "--index-url", "https://download.pytorch.org/whl/cpu"
        )
    run(*pip, "-r", "requirements.txt")
    if use_archive:
        mac_source()
    else:
        git_source()
    # Pin patched XML dependencies in the generated runtime.
    repair_math()
    run(npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund")
    run(PY, "scripts/weights.py")
    run(npm, "run", "build")
    print("Установка завершена. Запустите brc.py start")


def link_skill(host):
    src = (ROOT / "skills/brc-maxing").resolve()
    dest = (
        Path.home() / (".codex" if host == "codex" else ".claude") / "skills" / src.name
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() == src:
        print(dest)
        return
    if os.path.lexists(dest):
        target = dest.resolve()
        if (
            dest.is_symlink()
            and target.parts[-2:] == ("skills", src.name)
            and (not target.exists() or (target.parent.parent / "brc.py").is_file())
        ):
            # A previous ZIP may have been moved or replaced. Switch only
            # the named skill link, leaving the old checkout untouched.
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                link = Path(tmp) / src.name
                link.symlink_to(src, target_is_directory=True)
                link.replace(dest)
            print(f"Обновлена ссылка {dest} → {src}")
            return
        sys.exit(
            f"Уже есть другой навык по пути {dest}. Папка сохранена. Откройте {src / 'SKILL.md'} напрямую."
        )
    if WIN:
        run("cmd.exe", "/d", "/c", "mklink", "/J", dest, src)
    else:
        dest.symlink_to(src, target_is_directory=True)
    print(dest)


def main():
    node = ROOT / ".runtime/node/bin"
    if sys.platform == "darwin" and (node / "node").is_file():
        os.environ["PATH"] = str(node) + os.pathsep + os.environ.get("PATH", "")
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("repair-math")
    subs.add_parser("install").add_argument("--cuda", action="store_true")
    for command in ("start", "doctor", "test"):
        sub = subs.add_parser(command)
        sub.add_argument(
            "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
        )
    subs.add_parser("skill").add_argument("host", choices=["codex", "claude"])
    args = parser.parse_args()
    os.environ["PYTHONUTF8"] = "1"
    if args.command == "install":
        return install(args.cuda)
    if not PY.is_file():
        sys.exit("Сначала запустите brc.py install")
    if args.command == "repair-math":
        repair_math()
        return run(PY, "-c", "from app.formulas import probe; probe()")
    if args.command == "skill":
        return link_skill(args.host)
    if args.device != "auto":
        os.environ["SCRAWLER_DEVICE"] = args.device
    if args.command == "test":
        return run(PY, "-m", "unittest", "discover", "-s", "tests", "-v")
    if args.command == "doctor":
        return run(PY, "-m", "app.device")
    if not (ROOT / "dist/index.html").is_file():
        sys.exit("Не найден интерфейс. Повторите brc.py install")
    run(PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8137")


if __name__ == "__main__":
    # Windows may pipe through a legacy code page before PYTHONUTF8 reaches subprocesses.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        main()
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
