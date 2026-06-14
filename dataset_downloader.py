from datasets import load_dataset

dataset = load_dataset(
    "shunk031/MSCOCO",
    "2014-captions",
    split="train[:1%]",
    trust_remote_code=True
)

print(dataset[0])
