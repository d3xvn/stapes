from huggingface_hub import snapshot_download

snapshot_download(
    "facebook/multilingual_librispeech", repo_type="dataset", local_dir="data/raw/mls",
    allow_patterns=["dutch/train-*", "dutch/dev-*"], max_workers=4,
)
print("MLS DONE")
