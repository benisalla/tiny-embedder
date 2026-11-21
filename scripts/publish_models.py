"""
Publish the finished checkpoints of this repo to the family's model store (and optionally a GitHub release),
where tiny-nn-search and tiny-rag load them from.

    python scripts/publish_models.py                  # -> $TINY_MODELS/<repo>/  (default ~/.cache/tiny-models)
    python scripts/publish_models.py --release        # + GitHub release v0.1.0 of this repo (needs gh)
    python scripts/publish_models.py --force          # also checkpoints without a .DONE marker (partial runs)

A checkpoint is "finished" when checkpoints/<name>.DONE exists (written at the end of its full training run),
so a partial run never lands in the store by accident. The store keeps a manifest.json: file, size, sha256,
training steps, git commit, date.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO = os.path.basename(ROOT)
# the checkpoints of each repo that the rest of the family uses
FILES = {
    "tiny-bert": ["pretrain", "sst2", "qnli"],
    "tiny-embedder": ["text", "image", "audio"],
    "tiny-reranker": ["text", "image", "audio"],
}


def model_store():
    return os.path.expanduser(os.environ.get("TINY_MODELS", "~/.cache/tiny-models"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def copy_weights(src, dst):
    """Copy a checkpoint without its optimizer state (~2/3 of the file, useless for inference)."""
    try:
        import torch
        ck = torch.load(src, map_location="cpu", weights_only=True)
    except Exception:  # not a torch checkpoint we can read: copy as is
        shutil.copy2(src, dst)
        return
    ck["optimizer"] = None
    torch.save(ck, dst)


def steps_of(path):
    try:
        import torch
        return torch.load(path, map_location="cpu", weights_only=True).get("iter_num")
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--names", default=",".join(FILES.get(REPO, [])), help="comma-separated checkpoint names")
    p.add_argument("--store", default=model_store())
    p.add_argument("--force", action="store_true", help="publish even without a .DONE marker")
    p.add_argument("--release", action="store_true", help="also upload to the GitHub release --tag of this repo")
    p.add_argument("--tag", default="v0.1.0")
    p.add_argument("--github_repo", default=f"benisalla/{REPO}")
    args = p.parse_args()

    out = os.path.join(args.store, REPO)
    os.makedirs(out, exist_ok=True)
    manifest_path = os.path.join(out, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {"repo": REPO, "models": {}}
    published = []
    for name in filter(None, args.names.split(",")):
        src = os.path.join(args.checkpoints, f"{name}.pt")
        done = os.path.exists(os.path.join(args.checkpoints, f"{name}.DONE"))
        if not os.path.exists(src):
            print(f"  {name}: no checkpoint, skipped")
            continue
        if not done and not args.force:
            print(f"  {name}: no {name}.DONE (partial run?), skipped; --force to publish anyway")
            continue
        dst = os.path.join(out, f"{name}.pt")
        copy_weights(src, dst)
        manifest["models"][name] = {"file": f"{name}.pt", "bytes": os.path.getsize(dst), "sha256": sha256(dst),
                                    "steps": steps_of(dst), "finished": done, "commit": git_commit(),
                                    "published": datetime.datetime.now().isoformat(timespec="seconds")}
        published.append(dst)
        print(f"  {name}: -> {dst}")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"manifest: {manifest_path}")

    if args.release and published:
        view = subprocess.run(["gh", "release", "view", args.tag, "--repo", args.github_repo], capture_output=True)
        if view.returncode != 0:
            subprocess.check_call(["gh", "release", "create", args.tag, "--repo", args.github_repo,
                                   "--title", f"{REPO} {args.tag}", "--notes", "Trained checkpoints (see manifest.json)."])
        subprocess.check_call(["gh", "release", "upload", args.tag, "--repo", args.github_repo, "--clobber",
                               *published, manifest_path])
        print(f"uploaded to https://github.com/{args.github_repo}/releases/tag/{args.tag}")


if __name__ == "__main__":
    main()
