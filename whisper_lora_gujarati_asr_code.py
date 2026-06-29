"""
Whisper LoRA Gujarati ASR Code Sample
-------------------------------------
Representative code sample based on an internship project for Gujarati
automatic speech recognition (ASR).

Project goal:
    Fine-tune and evaluate OpenAI Whisper for Gujarati speech recognition using
    parameter-efficient LoRA adapters.

Libraries demonstrated:
    - PyTorch
    - Hugging Face Transformers
    - Hugging Face Datasets
    - PEFT / LoRA
    - evaluate for WER/CER metrics
    - pandas / NumPy for data handling

What this sample shows:
    1. Loading Whisper and applying LoRA adapters.
    2. Loading train/validation/test metadata from TSV files.
    3. Casting audio paths into Hugging Face Audio objects.
    4. Gujarati text normalization.
    5. Audio feature extraction and label tokenization.
    6. Custom data collation for seq2seq ASR training.
    7. WER-based training with Seq2SeqTrainer.
    8. Evaluation of a trained LoRA adapter with WER and CER.

Note:
    This file is a cleaned and sanitized representative excerpt. Private
    machine paths from the original internship environment have been replaced
    with placeholders.

Documentation style:
    This sample is intentionally documented more heavily than production code.
    The goal is to make the workflow easy to review: what each function takes,
    what it returns, why that step exists, and where numerical/modeling
    decisions enter the pipeline.
"""

import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime

import evaluate
import numpy as np
import pandas as pd
import torch
from datasets import Audio, Dataset, DatasetDict
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


# ---------------------------------------------------------------------------
# Nomenclature
# ---------------------------------------------------------------------------
#
# config_...           : configuration object or configuration value
# dataset_...          : Hugging Face Dataset or DatasetDict object
# dataframe_...        : pandas DataFrame
# audio_...            : decoded audio array or audio metadata
# transcript_...       : ground-truth text transcript
# normalized_...       : cleaned text after Unicode/punctuation normalization
# processor            : WhisperProcessor, containing feature extractor/tokenizer
# model                : Whisper or PEFT-wrapped Whisper model
# input_features       : log-Mel features consumed by Whisper encoder
# label_ids            : tokenizer IDs used as decoder labels
# prediction_...       : generated model output
# reference_...        : cleaned ground-truth text used for metrics
# *_dir                : directory path
# *_path               : file path
#
# Why the naming is explicit:
#     ASR training touches several representations of the same example:
#     file paths, decoded waveforms, normalized text, model input features,
#     token IDs, generated text, and metric-ready references. The prefixes keep
#     those representations from being confused.
#
# Important convention:
#     Whisper expects audio at 16 kHz and input features from its own feature
#     extractor. Text labels are produced by the paired Whisper tokenizer.


@dataclass
class WhisperLoRAConfig:
    """
    Configuration values for the ASR training/evaluation workflow.

    Attributes:
        model_name:
            Hugging Face model identifier for the base Whisper checkpoint.
        base_dir:
            Directory containing audio clips.
        splits_dir:
            Directory containing train/validation/test TSV files.
        save_dir:
            Destination directory for LoRA adapter weights and processor files.
        language_token:
            Whisper language token for Gujarati.
        language_name:
            Human-readable language name used in generation prompts.
        task:
            Whisper task, usually "transcribe" for ASR.
        sample_rate:
            Audio sample rate expected by Whisper.
        min_duration:
            Minimum audio duration retained for training.
        max_duration:
            Maximum audio duration retained for training.
        train_batch_size:
            Per-device training batch size.
        eval_batch_size:
            Per-device evaluation batch size.
        gradient_accumulation_steps:
            Number of mini-batches accumulated before an optimizer step.
        max_steps:
            Maximum trainer update steps.
        learning_rate:
            LoRA adapter learning rate.
        warmup_steps:
            Warmup steps for the learning-rate schedule.
        lora_rank:
            Rank of the LoRA low-rank update matrices.
        lora_alpha:
            LoRA scaling factor.
        lora_dropout:
            Dropout applied inside LoRA adapters.

    Analysis:
        Keeping these values in one dataclass makes the experiment easier to
        reproduce and review. It also prevents hidden "magic constants" from
        being scattered across preprocessing, training, and evaluation.
    """

    model_name: str = "openai/whisper-small"
    base_dir: str = "PATH_TO_GUJARATI_ASR_DATASET"
    splits_dir: str = "PATH_TO_SPLITS_DIR"
    save_dir: str = "PATH_TO_SAVE_LORA_MODEL"
    language_token: str = "gu"
    language_name: str = "gujarati"
    task: str = "transcribe"
    sample_rate: int = 16000
    min_duration: float = 0.5
    max_duration: float = 30.0
    train_batch_size: int = 8
    eval_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    max_steps: int = 500
    learning_rate: float = 1e-4
    warmup_steps: int = 50
    lora_rank: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.05


def log_message(message: str) -> None:
    """
    Print timestamped progress messages.

    Args:
        message:
            Human-readable status message.

    Analysis:
        Training and dataset preprocessing can take a long time. Timestamped
        logs make it easier to identify which stage failed or took longest.
    """
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}")


def normalize_gujarati_text(text: str) -> str:
    """
    Normalize Gujarati transcript text before tokenization or metric scoring.

    Arguments:
        text (str):
            Raw transcript text.

    Returns:
        str:
            Cleaned Gujarati text.

    Analysis:
        ASR metrics are sensitive to punctuation and inconsistent whitespace.
        This function keeps Gujarati characters, digits, and spaces while
        removing bracketed annotations and punctuation that can distort WER/CER.
    """
    if not isinstance(text, str):
        return ""

    gujarati_range = r"\u0A80-\u0AFF"

    # NFKC reduces visually similar Unicode forms into a more consistent
    # representation before tokenization and metric scoring.
    text = unicodedata.normalize("NFKC", text).strip().lower()

    # Remove bracketed annotations such as [noise] or (laughs). These describe
    # recording conditions, not spoken Gujarati content.
    text = re.sub(r"[\[\(\{][^\]\)\}]*[\]\)\}]", " ", text)

    # Keep Gujarati characters, digits, and whitespace. Punctuation differences
    # are not the main target of this ASR evaluation.
    text = re.sub(fr"[^{gujarati_range}0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_tsv_as_dataset(tsv_path: str, base_dir: str) -> Dataset:
    """
    Load a TSV split into a Hugging Face Dataset.

    Arguments:
        tsv_path (str):
            Path to train/validation/test TSV metadata.
        base_dir (str):
            Base directory used to resolve relative audio paths.

    Returns:
        Dataset:
            Dataset with text and audio_path columns.

    Analysis:
        The original data used TSV metadata files with audio paths and
        transcripts. This function accepts either "Path"/"path" and
        "Text"/"text" column naming conventions to make the loader robust.
    """
    dataframe = pd.read_csv(tsv_path, sep="\t")

    path_column = "Path" if "Path" in dataframe.columns else "path"
    text_column = "Text" if "Text" in dataframe.columns else "text"

    # Some metadata files store paths without extensions. The loader resolves
    # both complete filenames and stem-only entries.
    dataframe[path_column] = dataframe[path_column].astype(str).apply(
        lambda path: path if path.lower().endswith((".wav", ".mp3")) else path + ".wav"
    )
    dataframe["audio_path"] = dataframe[path_column].apply(
        lambda path: os.path.join(base_dir, path) if not os.path.isabs(path) else path
    )

    dataset = Dataset.from_pandas(
        dataframe[[text_column, "audio_path"]].rename(columns={text_column: "text"})
    )
    return dataset


def build_dataset(config: WhisperLoRAConfig) -> DatasetDict:
    """
    Build train/validation/test datasets with audio decoding enabled.

    Arguments:
        config (WhisperLoRAConfig):
            Paths and ASR settings.

    Returns:
        DatasetDict:
            Hugging Face DatasetDict with train, validation, and test splits.

    Analysis:
        The function converts path metadata into Hugging Face Audio columns so
        audio decoding/resampling is handled consistently by the datasets
        library. This keeps preprocessing code focused on ASR-specific logic.
    """
    dataset = DatasetDict(
        {
            "train": load_tsv_as_dataset(
                os.path.join(config.splits_dir, "train.tsv"), config.base_dir
            ),
            "validation": load_tsv_as_dataset(
                os.path.join(config.splits_dir, "val.tsv"), config.base_dir
            ),
            "test": load_tsv_as_dataset(
                os.path.join(config.splits_dir, "test.tsv"), config.base_dir
            ),
        }
    )

    dataset = dataset.map(
        lambda row: {"audio": row["audio_path"]},
        remove_columns=dataset["train"].column_names,
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=config.sample_rate))
    return dataset


def load_whisper_lora_model(
    config: WhisperLoRAConfig,
) -> tuple[WhisperProcessor, WhisperForConditionalGeneration]:
    """
    Load Whisper and attach LoRA adapters for parameter-efficient training.

    Arguments:
        config (WhisperLoRAConfig):
            Model and LoRA settings.

    Returns:
        tuple:
            WhisperProcessor and PEFT-wrapped Whisper model.

    Analysis:
        LoRA trains a small number of adapter parameters rather than updating
        the full Whisper model. This reduces memory requirements and makes
        fine-tuning more practical on limited GPU resources.
    """
    processor = WhisperProcessor.from_pretrained(
        config.model_name,
        language=config.language_token,
        task=config.task,
    )
    model = WhisperForConditionalGeneration.from_pretrained(config.model_name)
    # Disable fixed decoder settings here so generation/training can be
    # controlled explicitly through the processor and trainer configuration.
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        # q_proj and v_proj are attention projection layers. Adapting them is
        # a common LoRA choice because it changes attention behavior while
        # training far fewer parameters than full fine-tuning.
        target_modules=["q_proj", "v_proj"],
        lora_dropout=config.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    return processor, model


def preprocess_batch(
    batch: dict,
    processor: WhisperProcessor,
    config: WhisperLoRAConfig,
) -> dict:
    """
    Convert raw audio/text examples into Whisper input features and token IDs.

    Arguments:
        batch (dict):
            Batched examples containing audio and text.
        processor (WhisperProcessor):
            Whisper feature extractor and tokenizer.
        config (WhisperLoRAConfig):
            Audio duration and sample-rate settings.

    Returns:
        dict:
            input_features and labels suitable for seq2seq training.

    Analysis:
        This step performs the representation change from raw dataset examples
        to model-ready tensors. Invalid or unsuitable examples are marked as
        None and filtered later, which keeps failure handling explicit.
    """
    outputs = {"input_features": [], "labels": []}

    for audio_item, transcript in zip(batch["audio"], batch["text"]):
        if audio_item is None or audio_item.get("array") is None:
            outputs["input_features"].append(None)
            outputs["labels"].append(None)
            continue

        audio_array = audio_item["array"]
        sample_rate = audio_item["sampling_rate"]
        duration = audio_array.shape[0] / float(sample_rate)

        # Very short clips often contain too little speech; very long clips can
        # exceed Whisper's practical training window and dominate memory use.
        if duration < config.min_duration or duration > config.max_duration:
            outputs["input_features"].append(None)
            outputs["labels"].append(None)
            continue

        normalized_text = normalize_gujarati_text(transcript)
        if not normalized_text:
            outputs["input_features"].append(None)
            outputs["labels"].append(None)
            continue

        # Whisper's feature extractor converts waveform audio into log-Mel
        # features expected by the encoder.
        input_features = processor.feature_extractor(
            audio_array,
            sampling_rate=sample_rate,
            return_tensors=None,
        ).input_features[0]

        # The tokenizer converts normalized Gujarati text into decoder labels.
        label_ids = processor.tokenizer(normalized_text).input_ids

        outputs["input_features"].append(np.asarray(input_features, dtype=np.float32))
        outputs["labels"].append(label_ids)

    return outputs


def keep_valid_example(example: dict) -> bool:
    """
    Return True only for examples that successfully preprocessed.

    Args:
        example:
            Dataset example containing input_features and labels.

    Returns:
        True if both model inputs and labels are present.
    """
    return example["input_features"] is not None and example["labels"] is not None


def data_collator(batch: list[dict]) -> dict[str, torch.Tensor]:
    """
    Pad Whisper input features and transcript labels.

    Arguments:
        batch (list[dict]):
            Preprocessed examples with input_features and labels.

    Returns:
        dict:
            Padded input_features and labels tensors.

    Analysis:
        Label padding uses -100 so padded positions are ignored by the loss.
        This is standard practice for seq2seq training in Hugging Face
        Transformers.

        Audio features and label sequences are variable-length after filtering.
        The collator pads them at batch time rather than padding the full
        dataset in advance, which is more memory efficient.
    """
    batch = [
        example
        for example in batch
        if example["input_features"] is not None and example["labels"] is not None
    ]

    feature_tensors = [
        torch.tensor(example["input_features"], dtype=torch.float32)
        for example in batch
    ]
    label_tensors = [
        torch.tensor(example["labels"], dtype=torch.long)
        for example in batch
    ]

    padded_features = pad_sequence(feature_tensors, batch_first=True)
    padded_labels = pad_sequence(label_tensors, batch_first=True, padding_value=-100)

    return {
        "input_features": padded_features,
        "labels": padded_labels,
    }


def build_compute_metrics(processor: WhisperProcessor):
    """
    Create a WER metric function for Seq2SeqTrainer.

    Arguments:
        processor (WhisperProcessor):
            Processor used to decode predicted and reference token IDs.

    Returns:
        callable:
            Function passed to Seq2SeqTrainer.

    Analysis:
        The trainer passes token IDs, while WER expects decoded strings.
        This helper localizes the decode-and-score logic so training and
        evaluation use the same text conversion path.
    """
    wer_metric = evaluate.load("wer")

    def compute_metrics(prediction_output):
        predicted_ids = prediction_output.predictions
        label_ids = prediction_output.label_ids

        decoded_predictions = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )

        decoded_labels = []
        for label_sequence in label_ids:
            # Remove -100 padding before decoding labels. Those positions are
            # ignored by the loss and should not appear in references.
            valid_ids = [token_id for token_id in label_sequence if token_id != -100]
            decoded_labels.append(
                processor.tokenizer.decode(valid_ids, skip_special_tokens=True)
            )

        wer = wer_metric.compute(
            predictions=decoded_predictions,
            references=decoded_labels,
        )
        return {"wer": wer}

    return compute_metrics


def train_lora_model() -> None:
    """
    Fine-tune Whisper with LoRA adapters.

    Analysis:
        Seq2SeqTrainer handles training, evaluation, checkpointing, and text
        generation during evaluation. The training objective is aligned with
        ASR quality through WER-based model selection.

        The model saved at the end is the LoRA adapter, not a full copy of
        Whisper. To run inference later, the adapter is loaded on top of the
        same base Whisper checkpoint.
    """
    config = WhisperLoRAConfig()
    os.makedirs(config.save_dir, exist_ok=True)

    log_message("Loading processor and Whisper-LoRA model.")
    processor, model = load_whisper_lora_model(config)

    log_message("Building dataset.")
    dataset = build_dataset(config)
    dataset = dataset.map(
        lambda batch: preprocess_batch(batch, processor, config),
        batched=True,
        batch_size=8,
        remove_columns=dataset["train"].column_names,
    )
    dataset = dataset.filter(keep_valid_example)

    training_args = Seq2SeqTrainingArguments(
        output_dir=config.save_dir,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        # Gradient accumulation increases the effective batch size without
        # requiring all examples to fit in GPU memory at once.
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        predict_with_generate=True,
        # Mixed precision is enabled only on CUDA because CPU fp16 training is
        # generally not useful for this workflow.
        fp16=torch.cuda.is_available(),
        report_to="none",
        load_best_model_at_end=True,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
        compute_metrics=build_compute_metrics(processor),
    )

    log_message("Starting LoRA fine-tuning.")
    trainer.train()

    log_message(f"Saving LoRA model to {config.save_dir}.")
    model.save_pretrained(config.save_dir)
    processor.save_pretrained(config.save_dir)


def evaluate_lora_model(
    model_dir: str,
    test_tsv: str,
    clips_dir: str,
    output_csv: str,
) -> None:
    """
    Evaluate a trained Whisper LoRA adapter on a held-out Gujarati test set.

    Arguments:
        model_dir (str):
            Directory containing the trained LoRA adapter and processor.
        test_tsv (str):
            Test metadata file with audio paths and reference text.
        clips_dir (str):
            Directory containing audio files.
        output_csv (str):
            Destination CSV for predictions and references.

    Analysis:
        Evaluation computes both WER and CER. WER measures word-level
        transcription quality, while CER is useful for scripts/languages where
        small character-level differences matter.
    """
    base_model_name = "openai/whisper-small"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # The LoRA adapter is lightweight, so evaluation reconstructs the full
    # model by loading the base checkpoint and then applying the adapter.
    processor = WhisperProcessor.from_pretrained(model_dir)
    base_model = WhisperForConditionalGeneration.from_pretrained(base_model_name)
    model = PeftModel.from_pretrained(base_model, model_dir)
    model.to(device)
    model.eval()

    dataframe = pd.read_csv(test_tsv, sep="\t").dropna(subset=["text"])
    dataframe = dataframe[dataframe["text"].str.strip() != ""]

    def resolve_audio_path(path: str) -> str:
        """Resolve metadata paths into audio file paths."""
        path = str(path).strip()
        if not path.lower().endswith((".wav", ".mp3")):
            path += ".wav"
        return path if os.path.isabs(path) else os.path.join(clips_dir, path)

    dataframe["path"] = dataframe["path"].apply(resolve_audio_path)
    dataset = Dataset.from_pandas(dataframe).cast_column(
        "path",
        Audio(sampling_rate=16000),
    )

    def transcribe(example: dict) -> dict:
        """
        Generate one transcript and attach cleaned prediction/reference text.

        Analysis:
            Beam search is used during evaluation to reduce unstable greedy
            decoding. Repetition controls help prevent repeated phrases, which
            can be a common ASR generation failure mode.
        """
        audio = example["path"]["array"]
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to(device)
        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language="gujarati",
            task="transcribe",
        )

        with torch.no_grad():
            predicted_ids = model.generate(
                **inputs,
                forced_decoder_ids=forced_decoder_ids,
                num_beams=5,
                repetition_penalty=1.1,
                max_length=300,
                no_repeat_ngram_size=2,
            )

        prediction = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )[0]
        example["prediction"] = prediction
        example["prediction_clean"] = normalize_gujarati_text(prediction)
        example["reference_clean"] = normalize_gujarati_text(example["text"])
        return example

    result_dataset = dataset.map(transcribe, desc="Transcribing test set")

    predictions = result_dataset["prediction_clean"]
    references = result_dataset["reference_clean"]
    valid_indices = [index for index, prediction in enumerate(predictions) if prediction]
    predictions = [predictions[index] for index in valid_indices]
    references = [references[index] for index in valid_indices]

    wer = evaluate.load("wer").compute(predictions=predictions, references=references)
    cer = evaluate.load("cer").compute(predictions=predictions, references=references)

    output_dataframe = pd.DataFrame(
        {
            "audio_path": result_dataset["path"],
            "ground_truth": result_dataset["text"],
            "prediction": result_dataset["prediction"],
            "ground_truth_clean": result_dataset["reference_clean"],
            "prediction_clean": result_dataset["prediction_clean"],
            "WER": wer,
            "CER": cer,
        }
    )
    output_dataframe.to_csv(output_csv, index=False, encoding="utf-8")

    print(f"WER: {wer:.2%}")
    print(f"CER: {cer:.2%}")


if __name__ == "__main__":
    # Uncomment when dataset paths are configured.
    # train_lora_model()
    pass
