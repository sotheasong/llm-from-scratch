import os
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is one level down from the root, so parents[1], not the parents[2]
# the modules under src/<pkg>/ use

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = ROOT / "data" / "raw" / "sms_spam_collection.zip"
extracted_path = ROOT / "data" / "raw" / "sms_spam_collection"
data_file_path = extracted_path / "SMSSpamCollection.tsv"
dataset_path = ROOT / "data" / "clean"
# data/ is gitignored, so nothing here lands in a commit


# 6.2 fetch the SMS spam collection and give the extracted file a .tsv suffix
def download_and_unzip_spam_data(
    url, zip_path, extracted_path, data_file_path
):
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download")
        return

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response:
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    # the zip holds a file named SMSSpamCollection with no extension
    # -> renaming the directory instead of the file inside it would destroy
    #    everything else under data/
    os.rename(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")

def create_balanced_dataset(df):
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(
        num_spam, random_state=123
    )
    balanced_df = pd.concat([
        ham_subset, df[df["Label"] == "spam"]
    ])
    return balanced_df

def random_split(df, train_frac, validation_frac):
    df = df.sample(
        frac = 1, random_state = 123
    ).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df


if __name__ == "__main__":
    import pandas as pd
    # download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

    df = pd.read_csv(
        data_file_path, sep="\t", header=None, names=["Label", "Text"]
    )

    print(df["Label"].value_counts())
    balanced_df = create_balanced_dataset(df)
    print(balanced_df["Label"].value_counts())
    
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

    train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
    dataset_path.mkdir(parents=True, exist_ok=True)
    # data/clean is gitignored, so it will not exist on a fresh clone
    train_df.to_csv(Path(dataset_path) / "train.csv", index=None)
    validation_df.to_csv(Path(dataset_path) / "validation.csv", index = None)
    test_df.to_csv(Path(dataset_path) / "test.csv", index = None)