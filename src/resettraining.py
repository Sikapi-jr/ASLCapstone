import os

for root, dirs, files in os.walk("data/raw/asl-now"):
    # Prune in place so os.walk never descends into .cache (or its subfolders)
    dirs[:] = [d for d in dirs if not d.startswith(".cache")]

    for f in files:
        if f.startswith("_customtraining_"):
            os.remove(os.path.join(root, f))

    

    

