import argparse
from huggingface_hub import snapshot_download

# CPU-friendly / lightweight models
MODEL_REPOS = {
    "phi3_mini": "microsoft/Phi-3-mini-4k-instruct",
    "llama2_1b": "meta-llama/Llama-2-1b-hf",
    "llama2_3b": "meta-llama/Llama-2-3b-hf",
    "dolly_v2_3b": "databricks/dolly-v2-3b",
    "guanaco_1b": "tloen/guanaco-1b"
}


parser = argparse.ArgumentParser(description="Download CPU-friendly LLM models locally")
parser.add_argument(
    "--model",
    type=str,
    choices=list(MODEL_REPOS.keys()) + ["all"],
    required=True,
    help=f"Which model to download: {', '.join(MODEL_REPOS.keys())} or 'all'"
)
args = parser.parse_args()

models_to_download = MODEL_REPOS.keys() if args.model == "all" else [args.model]

for model_key in models_to_download:
    repo_id = MODEL_REPOS[model_key]
    local_dir = f"./{model_key}_model"
    print(f"📥 Downloading {model_key} from {repo_id} to {local_dir} ...")
    snapshot_download(repo_id, local_dir=local_dir)
    print(f"✅ {model_key} downloaded successfully!")
