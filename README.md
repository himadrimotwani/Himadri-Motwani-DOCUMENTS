# Selected Materials for Professor Onkar Sahni

Prepared by Himadri Motwani.

This folder contains a small curated set of materials rather than a large code
dump. The goal is to make the review easy: one direct numerical-programming
task, two selected PyTorch / Hugging Face code samples, and one technical
report writing sample.

## Recommended Review Order

1. `Perpendicular.py`
2. `vision_motion_analysis_code.py`
3. `whisper_lora_gujarati_asr_code.py`
4. `URP_Report_HimadriMotwani.pdf`

## Files

### `Perpendicular.py`

Python script for constructing one vector perpendicular to a given 3D vector.

Highlights:
- Implements the smallest-component-zero approach discussed in the interview.
- Handles invalid input, zero vector, `inf`, `nan`, and very large finite values.
- Uses scaled dot-product verification to avoid floating-point overflow during checking.
- Includes detailed nomenclature, edge-case discussion, function descriptions, return values, and reasoning.

### `vision_motion_analysis_code.py`

Representative computer-vision code excerpt from an optical-flow and motion-analysis workflow.

Highlights:
- Uses OpenCV Farneback optical flow as a classical baseline.
- Uses PyTorch / torchvision RAFT optical flow as a learned model comparison.
- Estimates focus of expansion with a RANSAC geometry routine.
- Combines centroid displacement and in-mask optical flow to detect independent object motion.
- Includes documentation explaining inputs, outputs, nomenclature, and the reasoning behind the main algorithmic choices.

### `whisper_lora_gujarati_asr_code.py`

Representative, sanitized code sample from an internship Gujarati ASR workflow.

Highlights:
- Uses PyTorch, Hugging Face Transformers, Hugging Face Datasets, PEFT/LoRA, and `evaluate`.
- Fine-tunes OpenAI Whisper with LoRA adapters for Gujarati speech recognition.
- Includes TSV metadata loading, Gujarati text normalization, audio feature extraction, label tokenization, custom seq2seq collation, WER-based training, and WER/CER evaluation.
- Private machine paths from the original environment have been replaced with placeholders.
- Includes documentation explaining inputs, outputs, nomenclature, and the reasoning behind each major workflow step.

### `URP_Report_HimadriMotwani.pdf`

Technical writing sample for the Fashion Supply Chain Simulation URP project.

Highlights:
- Describes a full-stack educational simulation for supply chain negotiation and decision-making.
- Covers simulation modeling, FastAPI backend design, frontend interaction, AI-assisted negotiation, data collection, instructor features, limitations, and future work.
- This is the preferred report file to review.

## Note

The code samples are representative excerpts reconstructed or sanitized from
prior coursework/internship work so they can be shared without private paths,
tokens, datasets, or environment-specific details.

If reviewing through GitHub, the three `.py` files and this README are the main
code-review materials. The PDF report is best reviewed separately as the writing
sample.
