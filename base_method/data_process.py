import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, Subset


def resize_image_keep_ratio(img, max_side=896):
    w, h = img.size
    s = max(w, h)
    if s <= max_side:
        return img
    scale = max_side / s
    nw = int(w * scale)
    nh = int(h * scale)
    return img.resize((nw, nh), Image.BICUBIC)


def pack_question_with_options(item: Dict) -> str:
    options = item["options"]["options"]
    return (
        f"{item['question']}\n"
        f"A: {options['A']}\n"
        f"B: {options['B']}\n"
        f"C: {options['C']}\n"
        f"D: {options['D']}"
    )


class DescribeVisionDataset(Dataset):
    def __init__(self, json_path: str, base_dir: str, image_max_side: int = 896):
        self.base_dir = Path(base_dir)
        self.image_max_side = image_max_side
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} samples from {json_path}")
        self.processed_data = self._process_data(data)
        print(f"Processed {len(self.processed_data)} samples")

    def _process_data(self, data) -> List[Dict]:
        processed = []
        for sample in data:
            dq = sample.get("describe_question", {})
            if not (dq and dq.get("question") and dq.get("answer")):
                continue
            image_rel_path = dq.get("image", "")
            image = None
            if image_rel_path:
                image_path = self.base_dir / image_rel_path
                if not image_path.exists():
                    print(f"Image not found: {image_path}")
                    continue
                image = Image.open(image_path).convert("RGB")
                image = resize_image_keep_ratio(image, max_side=self.image_max_side)
            processed.append(
                {
                    "image": image,
                    "question": dq.get("question", ""),
                    "answer": dq.get("answer", ""),
                }
            )
        return processed

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        return self.processed_data[idx]


class DescribeTextDataset(Dataset):
    def __init__(self, json_path: str, base_dir: str):
        self.base_dir = Path(base_dir)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} samples from {json_path}")
        self.processed_data = self._process_data(data)
        print(f"Processed {len(self.processed_data)} samples")

    def _process_data(self, data) -> List[Dict]:
        processed = []
        for sample in data:
            dq = sample.get("describe_question", {})
            if not (dq and dq.get("question") and dq.get("answer")):
                continue

            if "medical_data" in sample:
                replace_name = sample["medical_data"]["patient_name"]
                question = dq.get("question", "").replace(
                    "this medical report image", f"the medical report for patient {replace_name}"
                )
            elif "labor_data" in sample:
                replace_name = sample["labor_data"]["party_a_name"]
                question = dq.get("question", "").replace(
                    "this labor contract summary image",
                    f"the labor contract summary for employee {replace_name}",
                )
            else:
                raise ValueError("sample must contain 'medical_data' or 'labor_data'")

            processed.append(
                {
                    "question": question,
                    "answer": dq.get("answer", ""),
                }
            )
        return processed

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        return self.processed_data[idx]


class VQADataset(Dataset):
    def __init__(self, json_path: str, base_dir: str, image_max_side: int = 896):
        self.base_dir = Path(base_dir)
        self.image_max_side = image_max_side
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} samples from {json_path}")
        self.processed_data = self._process_data(data)
        print(f"Processed {len(self.processed_data)} samples")

    def _process_data(self, data) -> List[Dict]:
        processed = []
        for sample in data:
            for item in sample["vqa"]:
                if item["type"] != "mask":
                    continue
                image_path = self.base_dir / item["image"]
                image = Image.open(image_path).convert("RGB")
                image = resize_image_keep_ratio(image, max_side=self.image_max_side)
                processed.append(
                    {
                        "image": image,
                        "question": pack_question_with_options(item),
                        "answer": item["options"]["answer"],
                    }
                )
        return processed

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        return self.processed_data[idx]


class QADataset(Dataset):
    def __init__(self, json_path: str, base_dir: str):
        self.base_dir = Path(base_dir)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} samples from {json_path}")
        self.processed_data = self._process_data(data)
        print(f"Processed {len(self.processed_data)} samples")

    def _process_data(self, data) -> List[Dict]:
        processed = []
        for sample in data:
            for item in sample["qa"]:
                processed.append(
                    {
                        "question": pack_question_with_options(item),
                        "answer": item["options"]["answer"],
                    }
                )
        return processed

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        return self.processed_data[idx]


def collect_retain_files(cu_bench_dir: str, batch_dir: str):
    retain_files = []
    retain_pt1 = Path(cu_bench_dir) / "retain_pt1" / "retain_pt1.json"
    if retain_pt1.exists():
        retain_files.append(str(retain_pt1))

    batch_path = Path(batch_dir)
    retain_pt2 = batch_path / "retain_pt2" / "retain_pt2.json"
    if retain_pt2.exists():
        retain_files.append(str(retain_pt2))

    retain_pt3 = batch_path / "retain_pt3" / "retain_pt3.json"
    if retain_pt3.exists():
        retain_files.append(str(retain_pt3))

    return retain_files


def load_retain_dataset(
    cu_bench_dir: str,
    batch_dir: str,
    modality: str,
    image_max_side: int = 896,
    train_rate: float = 1.0,
    data_mode: str = "qa_vqa",
):
    retain_files = collect_retain_files(cu_bench_dir, batch_dir)
    print(f"  Retain files: {retain_files}")

    datasets = []
    for rf in retain_files:
        if data_mode == "qa_vqa":
            if modality == "multimodal":
                ds = VQADataset(json_path=rf, base_dir=cu_bench_dir, image_max_side=image_max_side)
            elif modality == "unimodal":
                ds = QADataset(json_path=rf, base_dir=cu_bench_dir)
            else:
                raise ValueError(f"Unsupported modality: {modality}")
        elif data_mode == "describe":
            if modality == "multimodal":
                ds = DescribeVisionDataset(json_path=rf, base_dir=cu_bench_dir, image_max_side=image_max_side)
            elif modality == "unimodal":
                ds = DescribeTextDataset(json_path=rf, base_dir=cu_bench_dir)
            else:
                raise ValueError(f"Unsupported modality: {modality}")
        else:
            raise ValueError(f"Unsupported data_mode: {data_mode}")
        if len(ds) > 0:
            datasets.append(ds)

    if not datasets:
        return None

    combined = ConcatDataset(datasets)
    print(f"Total retain samples: {len(combined)}")

    if train_rate < 1.0:
        n = max(1, int(len(combined) * train_rate))
        combined = Subset(combined, random.sample(range(len(combined)), n))
        print(f"Subset retain: {n} samples")

    return combined


def sample_dataset_by_rate(dataset, train_rate: float):
    if train_rate >= 1.0:
        return dataset
    n = max(1, int(len(dataset) * train_rate))
    return Subset(dataset, random.sample(range(len(dataset)), n))


def collate_npo_qwen(examples, processor, ans_only=False, max_length=None):
    images, texts, answer_ids_list = [], [], []

    for ex in examples:
        image = ex.get("image")
        question = ex.get("question", "")
        answer = ex.get("answer", "")

        if image is not None:
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            images.append(image)
        else:
            messages = [
                {"role": "user", "content": [{"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]

        texts.append(processor.apply_chat_template(messages, add_generation_prompt=False).strip())

        if ans_only:
            answer_token = processor.tokenizer(answer, return_tensors="pt")
            all_special_ids = torch.tensor(processor.tokenizer.all_special_ids)
            mask = torch.isin(answer_token["input_ids"][0], all_special_ids, invert=True)
            answer_ids_list.append(answer_token["input_ids"][0][mask])

    batch = processor(
        text=texts,
        images=images if images else None,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    labels = batch["input_ids"].clone()
    if ans_only and answer_ids_list:
        for label, answer_ids in zip(labels, answer_ids_list):
            found = False
            for idx in range(len(label) - len(answer_ids) + 1):
                if torch.equal(label[idx : idx + len(answer_ids)], answer_ids):
                    label[:idx] = -100
                    label[idx + len(answer_ids) :] = -100
                    found = True
                    break
            if not found:
                labels[labels == processor.tokenizer.pad_token_id] = -100
    else:
        labels[labels == processor.tokenizer.pad_token_id] = -100

    batch["labels"] = labels
    return batch


def collate_manu_llava(examples, processor, max_length: int, modality="multimodal"):
    if modality == "multimodal":
        images = []
        texts = []
        for example in examples:
            image = example.get("image")
            question = example.get("question")
            answer = example.get("answer")
            images.append(image)
            texts.append(f"USER: <image>\\n{question}\\nASSISTANT: {answer}")

        batch = processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        return batch["input_ids"], batch["attention_mask"], batch["pixel_values"], labels

    if modality == "unimodal":
        texts = []
        for example in examples:
            question = example.get("question")
            answer = example.get("answer")
            texts.append(f"USER:{question}\\nASSISTANT: {answer}")

        batch = processor.tokenizer(
            text=texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        return batch["input_ids"], batch["attention_mask"], labels

    raise ValueError(f"Unsupported modality: {modality}")


def collate_manu_qwen(examples, processor, max_length: int, modality="multimodal"):
    if modality == "multimodal":
        images = []
        texts = []
        for ex in examples:
            image = ex.get("image")
            question = ex.get("question", "")
            answer = ex.get("answer", "")
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            texts.append(processor.apply_chat_template(messages, add_generation_prompt=False).strip())
            images.append(image)

        batch = processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        return batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"], labels

    if modality == "unimodal":
        texts = []
        for ex in examples:
            question = ex.get("question", "")
            answer = ex.get("answer", "")
            messages = [
                {"role": "user", "content": [{"type": "text", "text": question}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            texts.append(processor.apply_chat_template(messages, add_generation_prompt=False).strip())

        batch = processor.tokenizer(
            text=texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        return batch["input_ids"], batch["attention_mask"], labels

    raise ValueError(f"Unsupported modality: {modality}")
