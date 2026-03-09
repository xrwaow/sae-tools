from datasets import load_dataset
from collections import Counter

def check_pile_set_names():
    # "NeelNanda/pile-10k"
    print("Loading dataset...")
    dataset = load_dataset("jannikbrinkmann/pile-100k", split="train")
    
    counts = Counter()
    for item in dataset:
        pile_set_name = item.get("meta", {}).get("pile_set_name")
        counts[pile_set_name] += 1
    
    print("\nUnique [meta][pile_set_name] counts:")
    for name, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{name}: {count}")

if __name__ == "__main__":
    check_pile_set_names()
