from huggingface_hub import snapshot_download

snapshot_download(
    "fsicoli/common_voice_22_0", repo_type="dataset", local_dir="data/raw/common_voice_22",
    allow_patterns=["audio/nl/train/*", "audio/nl/dev/*", "audio/nl/test/*", "transcript/nl/*"],
)
print("CV DONE")
