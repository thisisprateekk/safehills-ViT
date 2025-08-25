from transformers import ViTForImageClassification, ViTImageProcessor, TrainingArguments, Trainer
from datasets import load_dataset
from torchvision import transforms
import torch

# Step 1: Define your labels
labels = ['landslide', 'fog', 'damaged_road', 'normal']
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for i, label in enumerate(labels)}

# Step 2: Load the processor & model (transfer learning)
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)


# Step 2: Load the processor
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

# Step 3: Define transformation (resizing, normalization)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])


# Step 4: Load dataset from your folders
dataset = load_dataset("imagefolder", data_dir="dataset", split={"train": "train", "validation": "validation"})




# Step 5: Apply transformation, encode labels

def transform_examples(example):
    example["pixel_values"] = transform(example["image"])
    return example


dataset = dataset.map(transform_examples)

# Step 6: Define training arguments
args = TrainingArguments(
    output_dir="./vit-terrain",
    per_device_train_batch_size=5,
    per_device_eval_batch_size=5,
    save_strategy="epoch",
    num_train_epochs=4,
    logging_dir="./logs",
)

# Step 7: Trainer sets everything up
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
)

# Step 8: Train!
trainer.train()

trainer.save_model("./vit-terrain")


