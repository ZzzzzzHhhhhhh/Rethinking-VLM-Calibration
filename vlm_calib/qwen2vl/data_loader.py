
try:
    from vlm_calib.protocol.calibration_answers import (qa_turns, qa_normalize, qa_text_record, qa_check_length, qa_preprocess, qa_t5_check, CalibrationAnswerError)
except ImportError:
    from calibration_answers import (qa_turns, qa_normalize, qa_text_record, qa_check_length, qa_preprocess, qa_t5_check, CalibrationAnswerError)
import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from qwen_vl_utils import process_vision_info

DEFAULT_IMAGE_TOKEN = "<image>"
IMAGE_PLACEHOLDERS = ("<image>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
TEXT_KEYS = ("text", "text_input", "prompt", "question", "caption")


def _normalize_text_calibration_record(record, index):
    return qa_text_record(record, index)


def convert_text_to_qwen2vl(sample):
    conversations = sample["conversations"]
    messages = []
    for turn in conversations:
        role = "user" if turn["from"] == "human" else "assistant"
        content = turn["value"]
        if any(placeholder in content for placeholder in IMAGE_PLACEHOLDERS):
            raise ValueError(
                "Qwen ATV text-only calibration received an image placeholder."
            )
        messages.append({"role": role, "content": content})
    return messages


def convert_sharegpt4v_to_qwen2vl(sample, image_folder):
    """
    Convert a ShareGPT4V-style sample into Qwen2-VL message format.
    """
    if "image" not in sample:
        raise ValueError("Multimodal Qwen calibration row is missing 'image'.")
    image_path = os.path.join(image_folder, sample["image"])
    conversations = sample["conversations"]
    messages = []
    for turn in conversations:
        role = 'user' if turn["from"] == 'human' else 'assistant'

        if role == "user":
            if '<image>\n' not in turn['value']:
                raise ValueError(
                    "Multimodal Qwen calibration user turn must contain "
                    "'<image>\\n'."
                )
            messages.append(
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image', 'image': image_path},
                        {'type': 'text', 'text': turn['value'].replace('<image>\n', '')}
                    ]
                }
            )
        else:
            messages.append(
                {
                    'role': 'assistant',
                    'content': turn['value']
                }
            )

    return messages


class LazySupervisedDataset(Dataset):
    def __init__(self, processor, data_path: str, data_args):
        super(LazySupervisedDataset, self).__init__()
        self.list_data_dict = []

        if data_path.endswith(".json"):
            with open(data_path, "r", encoding="utf-8") as f:
                self.list_data_dict = json.load(f)
        else:
            raise ValueError("Only JSON dataset supported in this simplified version.")

        self.calibration_modality = getattr(
            data_args, "calibration_modality", "multimodal"
        )
        if self.calibration_modality not in ("multimodal", "text"):
            raise ValueError(
                "calibration_modality must be 'multimodal' or 'text', "
                f"got {self.calibration_modality!r}."
            )
        if self.calibration_modality == "text":
            self.list_data_dict = [
                _normalize_text_calibration_record(record, index)
                for index, record in enumerate(self.list_data_dict)
            ]

        if data_args.task_split_path is None:
            if self.calibration_modality != "text":
                raise ValueError(
                    "--task_split_path is required for multimodal calibration."
                )
            task_start_id, task_end_id = 0, len(self.list_data_dict)
        else:
            with open(data_args.task_split_path, "r", encoding="utf-8") as f:
                task_split_dict = json.load(f)
            if data_args.task_name not in task_split_dict:
                raise ValueError(
                    f"Task {data_args.task_name!r} is missing from split file "
                    f"{data_args.task_split_path}."
                )
            task_range = task_split_dict[data_args.task_name]
            if not (
                isinstance(task_range, (list, tuple))
                and len(task_range) == 2
                and all(isinstance(value, int) for value in task_range)
            ):
                raise ValueError(
                    f"Task {data_args.task_name!r} split must be [start, end], "
                    f"got {task_range!r}."
                )
            task_start_id, task_end_id = task_range
        if not 0 <= task_start_id < task_end_id <= len(self.list_data_dict):
            raise ValueError(
                f"Invalid task range [{task_start_id}, {task_end_id}) for "
                f"{len(self.list_data_dict)} calibration rows."
            )
        task_size = task_end_id - task_start_id
        if data_args.nsamples > task_size:
            raise ValueError(
                f"Requested {data_args.nsamples} calibration samples from task "
                f"{data_args.task_name!r}, which only has {task_size} rows."
            )
        if data_args.sample_select == 'random':
            sampled_indices = np.random.choice(
                np.arange(task_start_id, task_end_id),
                size=data_args.nsamples,
                replace=False
            )
        elif data_args.sample_select == 'longest':
            lang_length_list = []
            for i in range(task_start_id, task_end_id):
                total_lang_len = np.array([
                    len(conv["value"]) for conv in self.list_data_dict[i]["conversations"]
                ])
                lang_length_list.append(total_lang_len.sum())
            sampled_indices = np.argsort(lang_length_list)[-data_args.nsamples:]
            sampled_indices += task_start_id
        else:
            raise ValueError(
                f"Unsupported sample selection strategy: "
                f"{data_args.sample_select!r}"
            )

        self.sampled_indices = [int(idx) for idx in sampled_indices]
        self.list_data_dict = [
            self.list_data_dict[idx] for idx in self.sampled_indices
        ]

        self._qa_data_path = data_path
        self.processor = processor
        self.image_folder = data_args.image_folder

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        sample = qa_normalize(self.list_data_dict[i], self._qa_data_path)

        if self.calibration_modality == "text":
            messages = convert_text_to_qwen2vl(sample)
        else:
            messages = convert_sharegpt4v_to_qwen2vl(sample, self.image_folder)

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if self.calibration_modality == "text":
            inputs = self.processor(
                text=[text],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
        else:
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )

        qa_check_length(inputs["input_ids"], getattr(self.processor.tokenizer, "model_max_length", None))
        # remove the extra batch dimension for each tensor
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == 1:
                inputs[k] = v.squeeze(0)

        return inputs


def create_qwen2vl_dataloader(processor, data_args, num_workers=4):
    dataset = LazySupervisedDataset(processor, data_args.data_path, data_args)
    dataloader = DataLoader(
        dataset, batch_size=1, num_workers=num_workers, shuffle=False,
    )
    return dataloader


if __name__ == "__main__":
    class Args:
        data_path = "your_directory/LLaVA-NeXT-Data/llava_next_raw_format/llava_next_raw_format_processed.json"
        task_split_path = "your_directory/LLaVA-NeXT-Data/llava_next_raw_format/task_split.json"
        task_name = "sharegpt4v"
        image_folder = "your_directory/LLaVA-NeXT-Data/llava_next_raw_format"
        nsamples = 128
        sample_select = "random"

    data_args = Args()
    loader = create_qwen2vl_dataloader(data_args)
    for batch in loader:
        # print({k: v.shape if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
        batch
        # print('23424234234')
        # break
