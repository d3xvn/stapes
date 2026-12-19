"""Download Dutch VoxPopuli (all splits) and FLEURS train/validation parquet."""

from huggingface_hub import snapshot_download

snapshot_download("google/fleurs", repo_type="dataset", revision="refs/convert/parquet",
                  allow_patterns=["nl_nl/train/*", "nl_nl/validation/*"], local_dir="data/raw/fleurs")
print("fleurs done", flush=True)
snapshot_download("facebook/voxpopuli", repo_type="dataset", allow_patterns=["nl/*"],
                  local_dir="data/raw/voxpopuli", max_workers=4)
print("voxpopuli done", flush=True)
