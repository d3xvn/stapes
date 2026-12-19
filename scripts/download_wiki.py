"""Download the first shard of Dutch Wikipedia (2023-11-01 dump), part of the LM text corpus."""
from huggingface_hub import hf_hub_download
hf_hub_download("wikimedia/wikipedia", "20231101.nl/train-00000-of-00006.parquet", repo_type="dataset",
                local_dir="data/raw/wikipedia")
print("wiki done", flush=True)
