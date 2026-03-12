import os

DATA_DIR = "data/20_newsgroups"

documents = []
labels = []

for category in os.listdir(DATA_DIR):

    category_path = os.path.join(DATA_DIR, category)

    if os.path.isdir(category_path):

        for file in os.listdir(category_path):

            file_path = os.path.join(category_path, file)

            try:
                with open(file_path, "r", errors="ignore") as f:

                    text = f.read()

                    documents.append(text)
                    labels.append(category)

            except:
                continue

print("Total documents:", len(documents))
print("Categories:", len(set(labels)))