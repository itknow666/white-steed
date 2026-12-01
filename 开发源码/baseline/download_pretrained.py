"""下载 IG65M→K400 微调的 R(2+1)D-34 三通道预训练权重，并做 SHA-256 校验。

官方地址在 GitHub Releases。本机（以及不少校园网）直连 github.com 会超时，
所以失败时自动回退到 gh-proxy 镜像；两者下载的字节完全一致，仍由 SHA-256 判定。
权重固定落到项目根的 weights/pretrained.pth，与当前工作目录无关。
"""
from pathlib import Path
import hashlib, urllib.request

URL = "https://github.com/moabitcoin/ig65m-pytorch/releases/download/v1.0.0/r2plus1d_34_clip32_ft_kinetics_from_ig65m-ade133f1.pth"
MIRROR = "https://gh-proxy.com/" + URL
SHA = "ade133f18548b59da3a36d6a70d44a4a7cc4b90460654c338cb8a023e9a3e0e1"
TARGET = Path(__file__).resolve().parents[1] / "weights" / "pretrained.pth"


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, temp):
    with urllib.request.urlopen(url, timeout=120) as response, temp.open("wb") as out:
        while True:
            block = response.read(4 * 1024 * 1024)
            if not block:
                break
            out.write(block)


def main():
    p = TARGET
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and digest(p) == SHA:
        print(p, "verified")
        return
    temp = p.with_suffix(".pth.partial")
    errors = []
    for url in (URL, MIRROR):
        try:
            print("downloading", url, flush=True)
            fetch(url, temp)
        except Exception as error:  # 直连超时就走镜像，失败原因一并打印
            errors.append(f"{url} -> {error!r}")
            temp.unlink(missing_ok=True)
            continue
        if digest(temp) != SHA:
            errors.append(f"{url} -> SHA-256 mismatch")
            temp.unlink(missing_ok=True)
            continue
        temp.replace(p)
        print(p, "verified")
        return
    raise SystemExit("下载失败，请手动下载后放到 weights/pretrained.pth：\n" + "\n".join(errors))


if __name__ == "__main__":
    main()
