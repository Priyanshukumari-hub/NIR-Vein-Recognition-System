import os

hand_root = "Hand_Dataset"
vein_root = "Veins_Dataset"

subjects = sorted(os.listdir(hand_root))

print("Total Subjects:", len(subjects))
print()

for subject in subjects:

    hand_images = len(os.listdir(os.path.join(hand_root, subject)))
    vein_images = len(os.listdir(os.path.join(vein_root, subject)))

    print(subject)
    print("Hand Images :", hand_images)
    print("Vein Images :", vein_images)
    print("----------------")