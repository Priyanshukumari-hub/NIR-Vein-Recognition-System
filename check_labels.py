import os

subjects = sorted(os.listdir("Veins_Dataset"))

print("Folder Order Used By Python:\n")

for i, subject in enumerate(subjects):
    print(f"Class {i} --> {subject}")