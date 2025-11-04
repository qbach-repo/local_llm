import os

def list_local_models():
    """
    Scan the current folder for directories ending with '_model' and return a dictionary
    where key = model name (folder name minus '_model'), value = path.
    """
    model_dirs = [name for name in os.listdir(".") if name.endswith("_model") and os.path.isdir(name)]
    if not model_dirs:
        print("❌ No local models found. Download a model first!")
        return {}

    models = {name.replace("_model", ""): os.path.join(".", name) for name in model_dirs}
    return models

if __name__ == "__main__":
    models = list_local_models()
    if models:
        print("📦 Available local models:")
        for i, (name, path) in enumerate(models.items(), 1):
            print(f"{i}. {name}  ->  {path}")
