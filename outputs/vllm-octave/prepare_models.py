"""Fetch tokenizer/config files and repack the existing DFlash2 GGUF into /lab."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

TARGET = "Qwen/Qwen3.8-27B/resolve/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
DRAFT = "z-lab/Qwen3.8-27B-DFlash2/resolve/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
ASSETS = ("config.json", "generation_config.json", "tokenizer_config.json",
          "tokenizer.json", "merges.txt", "vocab.json", "chat_template.jinja",
          "preprocessor_config.json", "video_preprocessor_config.json")


def fetch(repo, name):
    with urlopen(f"https://huggingface.co/{repo}/{name}", timeout=90) as response:
        return response.read()


def prepare(lab, gguf, packed):
    scripts = Path(__file__).resolve().parent
    target = lab / "target"
    draft = lab / ("draft-packed" if packed else "draft")
    for folder in (target, draft):
        folder.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        (target / name).write_bytes(fetch(TARGET, name))
    config = json.loads(fetch(DRAFT, "config.json"))
    config["quantization_config"] = {"quant_method": "gguf"}
    config["gguf_uses_target_vocabulary"] = True
    if packed:
        config["dflash_config"]["gfx1100_packed_selector"] = True
    (draft / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    command = [sys.executable, str(scripts / "convert_draft.py"), str(gguf),
               str(scripts / "draft-header.json"), str(draft)]
    if packed:
        command.append("--packed-selector")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--lab", type=Path, default=Path("/lab"))
    parser.add_argument("--dense-selector", action="store_true")
    args = parser.parse_args()
    prepare(args.lab, args.gguf, not args.dense_selector)
