"""
Unimodal (factorized) calibration wrappers for BLIP-2 pruning:
- T5-only on text (e.g., C4, CC3M captions, or benchmark prompts/answers),
- ViT-only on images (e.g., CC3M or benchmark images),
without a shared multimodal forward pass during calibration.
"""

import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from vlm_calib.protocol.calibration_answers import (
        CalibrationAnswerError,
        qa_t5_check,
        qa_turns,
    )
except ImportError:
    from lavis.compression.calibration_answers import (  # type: ignore
        CalibrationAnswerError,
        qa_t5_check,
        qa_turns,
    )


def _load_text_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not rows:
        raise CalibrationAnswerError("Expected nonempty calibration records")
    result = []
    for row in rows:
        turns = qa_turns(row, path, strip_visual=True)
        if len(turns) not in (1, 2):
            raise CalibrationAnswerError(
                "T5 calibration requires one question/reference pair"
            )
        result.append(
            {
                "text_input": turns[0]["value"],
                "text_output": (
                    turns[1]["value"] if len(turns) == 2 else turns[0]["value"]
                ),
                "reference_answer_present": len(turns) == 2,
            }
        )
    return result


class TextLinesDataset(Dataset):
    def __init__(self, texts, max_items=None):
        if max_items is not None:
            texts = texts[: int(max_items)]
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        row = self.texts[idx]
        if isinstance(row, dict):
            return row
        return {
            "text_input": row,
            "text_output": row,
            "reference_answer_present": False,
        }


def collate_text_only(batch):
    return {
        key: [b[key] for b in batch]
        for key in ("text_input", "text_output", "reference_answer_present")
    }


class T5EncoderTextOnlyView(nn.Module):
    """Text-only T5 encoder view (no decoder forward; ablation)."""

    def __init__(self, blip_model):
        super().__init__()
        # Register the pruned submodule FIRST so named_parameters() reports
        # "t5_model.*" rather than "_blip.t5_model.*".
        self.t5_model = blip_model.t5_model
        self._blip = blip_model
        self.t5_tokenizer = blip_model.t5_tokenizer
        self.max_txt_len = blip_model.max_txt_len

    def maybe_autocast(self, dtype=torch.float16):
        return self._blip.maybe_autocast(dtype=dtype)

    def forward(self, samples):
        texts = samples["text_input"]
        if isinstance(texts, str):
            texts = [texts]
        device = next(self.t5_model.parameters()).device
        input_tokens = self.t5_tokenizer(
            texts,
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)
        inputs_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids)
        bsz, seq_len = inputs_embeds.shape[:2]
        self.temp_label = torch.zeros(
            (bsz, seq_len), dtype=torch.bool, device=inputs_embeds.device
        )
        self.temp_encoder_atts = input_tokens.attention_mask.detach()
        if any(samples.get("reference_answer_present", [])):
            raise CalibrationAnswerError(
                "QA requires full T5 encoder/decoder calibration, not the encoder-only ablation"
            )
        enc = self.t5_model.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=input_tokens.attention_mask,
            return_dict=True,
        )
        return {"loss": enc.last_hidden_state.float().pow(2).mean()}


class T5Seq2SeqTextOnlyView(nn.Module):
    """
    Full T5 (encoder + decoder) text-only view with teacher-forced targets
    (no ViT or Q-Former visual prefix).
    """

    def __init__(self, blip_model):
        super().__init__()
        # Register the pruned submodule FIRST so named_parameters() reports
        # "t5_model.*" rather than "_blip.t5_model.*".
        self.t5_model = blip_model.t5_model
        self._blip = blip_model
        self.t5_tokenizer = blip_model.t5_tokenizer
        self.max_txt_len = blip_model.max_txt_len

    def maybe_autocast(self, dtype=torch.bfloat16):
        return self._blip.maybe_autocast(dtype=dtype)

    def forward(self, samples):
        texts = samples["text_input"]
        if isinstance(texts, str):
            texts = [texts]
        outputs_txt = samples.get("text_output", texts)
        if isinstance(outputs_txt, str):
            outputs_txt = [outputs_txt]
        device = next(self.t5_model.parameters()).device
        with self.maybe_autocast(dtype=torch.bfloat16):
            input_tokens = qa_t5_check(
                self.t5_tokenizer, texts, self.max_txt_len
            ).to(device)
            output_tokens = qa_t5_check(
                self.t5_tokenizer, outputs_txt, self.max_txt_len
            ).to(device)
            targets = output_tokens.input_ids.masked_fill(
                output_tokens.input_ids == self.t5_tokenizer.pad_token_id, -100
            )
            inputs_embeds = self.t5_model.encoder.embed_tokens(input_tokens.input_ids)
            bsz, enc_len = inputs_embeds.shape[:2]
            # Convention: True = vision/query, False = language. Text-only: all False.
            self.temp_label = torch.zeros(
                (bsz, enc_len), dtype=torch.bool, device=inputs_embeds.device
            )
            self.temp_encoder_atts = input_tokens.attention_mask.detach()
            out = self.t5_model(
                inputs_embeds=inputs_embeds,
                attention_mask=input_tokens.attention_mask,
                decoder_attention_mask=output_tokens.attention_mask,
                return_dict=True,
                labels=targets,
            )
            return {"loss": out.loss, "logits": out.logits}


class VisualEncoderImageOnlyView(nn.Module):
    """ViT-only view: ln_vision(visual_encoder(image)), without Q-Former / T5."""

    def __init__(self, blip_model):
        super().__init__()
        self.visual_encoder = blip_model.visual_encoder
        self._blip = blip_model

    def maybe_autocast(self, dtype=torch.float16):
        return self._blip.maybe_autocast(dtype=dtype)

    def encode_image(self, image):
        with self.maybe_autocast():
            x = self.visual_encoder(image)
            if hasattr(self._blip, "ln_vision"):
                x = self._blip.ln_vision(x)
            return x

    def forward(self, samples):
        return self.encode_image(samples["image"])


def build_text_only_dataloader(c4_json_path, num_data, batch_size, distributed=False):
    if not os.path.isfile(c4_json_path):
        raise FileNotFoundError(f"text calibration json not found: {c4_json_path}")
    texts = _load_text_lines(c4_json_path)
    ds = TextLinesDataset(texts, max_items=num_data)
    if num_data % batch_size != 0:
        raise ValueError(
            f"num_data ({num_data}) must be divisible by batch_size ({batch_size})"
        )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(4, batch_size),
        collate_fn=collate_text_only,
    )
    return loader


def wrap_model_for_unimodal_prune(full_blip_model, mode, t5_c4_encoder_only=False):
    if mode == "t5_c4_text":
        if t5_c4_encoder_only:
            return T5EncoderTextOnlyView(full_blip_model), full_blip_model
        return T5Seq2SeqTextOnlyView(full_blip_model), full_blip_model
    if mode == "vit_image_only":
        return VisualEncoderImageOnlyView(full_blip_model), full_blip_model
    raise ValueError(mode)
