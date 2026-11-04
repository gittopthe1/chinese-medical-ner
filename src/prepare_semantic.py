"""Explicit, pinned download to reproduce the bundled offline BGE encoder."""
from hashlib import sha256
import json
from pathlib import Path

REPO="BAAI/bge-small-zh-v1.5"
REVISION="7999e1d3359715c523056ef9478215996d62a620"


def main():
    from huggingface_hub import snapshot_download
    root=Path(snapshot_download(REPO,revision=REVISION,local_dir="models/bge-small-zh-v1.5",
        allow_patterns=["config.json","model.safetensors","tokenizer.json","tokenizer_config.json",
                        "special_tokens_map.json","vocab.txt","README.md"],max_workers=2))
    data={"repo":REPO,"revision":REVISION,"source_url":"https://huggingface.co/"+REPO,
          "weight_sha256":sha256((root/"model.safetensors").read_bytes()).hexdigest()}
    (root/"provenance.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"已准备离线语义模型：{root}")


if __name__=="__main__":main()
