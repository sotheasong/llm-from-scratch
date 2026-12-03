from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
import pandas as pd

CLEAN_DIR = Path(__file__).resolve().parents[2] / "data" / "clean"
# written by scripts/prepare_spam_data.py

# 6.3 one padded, tokenised row per message, with its 0/1 label
class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [
                encoded_text[:self.max_length] for encoded_text in self.encoded_texts
            ]
       
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text)) for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )
    
    def __len__(self):
        return len(self.data)
    
    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length

# 6.3 the three loaders
# -> validation and test pad to the training set's longest sequence, so every
#    batch in every split is the same width and the model only ever sees one
# -> only the training loader shuffles and drops a short final batch; the other
#    two keep every example so the metrics cover the whole split
def create_spam_dataloaders(tokenizer, batch_size=8, num_workers=0, data_dir=None):
    data_dir = Path(data_dir) if data_dir else CLEAN_DIR

    train_dataset = SpamDataset(
        csv_file=data_dir / "train.csv",
        tokenizer=tokenizer,
        max_length=None,
    )
    val_dataset = SpamDataset(
        csv_file=data_dir / "validation.csv",
        tokenizer=tokenizer,
        max_length=train_dataset.max_length,
    )
    test_dataset = SpamDataset(
        csv_file=data_dir / "test.csv",
        tokenizer=tokenizer,
        max_length=train_dataset.max_length,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import tiktoken

    tokenizer = tiktoken.get_encoding("gpt2")
    torch.manual_seed(123)

    train_loader, val_loader, test_loader = create_spam_dataloaders(tokenizer)

    print("longest training sequence:", train_loader.dataset.max_length)

    for input_batch, target_batch in train_loader:
        pass
    # the last batch, to confirm every batch comes out the same shape
    print("Input batch dimensions:", input_batch.shape)
    print("Label batch dimensions", target_batch.shape)

    print(f"{len(train_loader)} training batches")
    print(f"{len(val_loader)} validation batches")
    print(f"{len(test_loader)} test batches")
