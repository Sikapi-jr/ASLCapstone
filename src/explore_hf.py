import os

for root, dirs, files in os.walk("data/raw/asl-now"):
    # Prune in place so os.walk never descends into .cache (or its subfolders)
    dirs[:] = [d for d in dirs if not d.startswith(".cache")]

    json_file_count = sum(1 for f in files if f.endswith(".json"))
    print(f"Directory: {root}")
    print(f"Number of JSON files in {root}: {json_file_count}")

