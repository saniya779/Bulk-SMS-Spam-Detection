
import pandas as pd

def prepare_dataset(file_path, output_file):
    messages = []

    with open(file_path, "r", encoding="latin-1") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            if line.endswith(",spam"):
                category = "spam"
                message = line[:-5].strip()

            elif line.endswith(",ham"):
                category = "genuine"
                message = line[:-4].strip()

            else:
                continue

            if message.startswith('"') and message.endswith('"'):
                message = message[1:-1]

            if message:
                messages.append({
                    "category": category,
                    "message": message
                })

    data = pd.DataFrame(messages)
    data = data.drop_duplicates()
    data.to_csv(output_file, index=False)

    print("Dataset prepared successfully!")
    print("Total messages:", len(data))
    print(data["category"].value_counts())


if __name__ == "__main__":
    prepare_dataset("english_big.txt", "training_data.csv")
