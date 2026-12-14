import { spawnSync } from "node:child_process";
const python = process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python";
const child = spawnSync(python, ["brc.py", ...process.argv.slice(2)], {stdio: "inherit"});
if (child.error) throw child.error;
process.exitCode = child.status ?? 1;
