import os

train_dir = "E:/DL PROJECT/brain_tumor_app/data/Training"

for cls in os.listdir(train_dir):
    cls_path = os.path.join(train_dir, cls)
    if os.path.isdir(cls_path):
        print(cls, ":", len(os.listdir(cls_path)), "images")
