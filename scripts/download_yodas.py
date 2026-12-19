"""Download the Dutch part of YODAS-Granary (audio plus Granary pseudo-label transcripts, about 155 GB)."""

from huggingface_hub import snapshot_download

snapshot_download("espnet/yodas-granary", repo_type="dataset",
                  allow_patterns=["data/nl000/*", "data/nl100/*"],
                  local_dir="data/raw/yodas", max_workers=8)
print("yodas done", flush=True)
