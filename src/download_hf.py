from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="sid220/asl-now-fingerspelling",
    repo_type="dataset",                    # without this, it looks for a *model* repo
    local_dir="data/raw/asl-now",
)