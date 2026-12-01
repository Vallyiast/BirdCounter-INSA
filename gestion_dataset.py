"""Module for processing the downloaded souds : slice the recordings into 3 seconds files and labels them with BirdNet model. 
Also add the soft probabilities predictions from birdnet.
"""

import os
import json
import numpy as np
import soundfile as sf
import librosa
import birdnet

# 1. Configuration
RAW_AUDIO_DIR = "raw_audio"          # Subfolders: blackbird/, blue_tit/, robin/, noise/
OUTPUT_DIR = "distilled_dataset"     # Output clips + metadata
SR = 32000                           # 32 kHz matches BirdNET+ V3.0 input rate
WIN_SEC = 3.0
HOP_SEC = 1.5                        # 50% overlap (use 3.0 for non-overlapping)
CONF_THRESHOLD = 0.65                # Minimum BirdNET score to accept a bird window

TARGET_SPECIES = {
    "blackbird": "Turdus merula_Common Blackbird",
    "blue_tit": "Cyanistes caeruleus_Eurasian Blue Tit",
    "robin": "Erithacus rubecula_European Robin",
}


RMS_THRESHOLD = 0.01  # Tune on your actual audio; ~0.005–0.02 typical for normalized float32 audio


def slice_audio(
    path: str,
    sr: int,
    win_sec: float,
    hop_sec: float,
    rms_threshold: float = RMS_THRESHOLD,
):
    """Load mono audio at `sr` and yield (start_sec, 3s_chunk) windows above an RMS floor."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    win_len = int(round(win_sec * sr))
    hop_len = int(round(hop_sec * sr))

    if len(y) < win_len:
        return

    for start in range(0, len(y) - win_len + 1, hop_len):
        chunk = y[start : start + win_len]

        # Skip near-digital silence
        if np.max(np.abs(chunk)) < 1e-4:
            continue

        # Fast RMS energy check to skip quiet/empty 3s windows before BirdNET
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32))))
        if rms < rms_threshold:
            continue

        yield start / sr, chunk


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = birdnet.load("acoustic", "3.0", "onnx")  # Auto-downloads model on first run

    manifest = []
    clip_id = 0

    for folder_label in ["robin", "noise"]:
        in_dir = os.path.join(RAW_AUDIO_DIR, folder_label)
        out_dir = os.path.join(OUTPUT_DIR, folder_label)
        os.makedirs(out_dir, exist_ok=True)

        if not os.path.isdir(in_dir):
            continue

        for fname in sorted(os.listdir(in_dir)):
            if not fname.lower().endswith((".wav", ".flac", ".mp3", ".ogg")):
                continue

            src_path = os.path.join(in_dir, fname)
            base_name = os.path.splitext(fname)[0]

            for start_sec, chunk in slice_audio(src_path, SR, WIN_SEC, HOP_SEC):



                temp_wav = os.path.join(OUTPUT_DIR, "_tmp_chunk.wav")
                sf.write(temp_wav, chunk, SR)

                pred = model.predict(temp_wav)
                # Extract species -> score map for this 3s window
                # (Inspect `pred` structure once on a sample file to match exact column names)

                df = pred.to_dataframe()

                scores_map = {}
                if df is not None and not df.empty:
                    for row in df.to_dict(orient="records"):
                        label = str(row.get("species_name") or "").strip()
                        conf = float(row.get("confidence") or 0.0)
                        if label:
                            scores_map[label] = max(scores_map.get(label, 0.0), conf)



                keep = False
                soft_targets = {}

                if folder_label == "noise":
                    # Keep noise windows only if no bird scores strongly
                    max_bird_score = max(scores_map.values(), default=0.0)
                    if max_bird_score < 0.20:
                        keep = True
                        soft_targets = {"noise": 1.0 - max_bird_score}
                else:
                    expected_label = TARGET_SPECIES[folder_label]
                    target_score = scores_map.get(expected_label, 0.0)
                    # Reject if another bird dominates or target confidence is too low
                    top_score = max(scores_map.values(), default=0.0)
                    if target_score >= CONF_THRESHOLD and target_score >= top_score * 0.9:
                        keep = True
                        soft_targets = {
                            k: v for k, v in TARGET_SPECIES.items()
                        }
                        soft_targets = {
                            cls_key: scores_map.get(sp_label, 0.0)
                            for cls_key, sp_label in TARGET_SPECIES.items()
                        }

                if keep:
                    out_name = f"{base_name}_{start_sec:.1f}s_{clip_id:05d}.wav"
                    out_path = os.path.join(out_dir, out_name)
                    sf.write(out_path, chunk, SR)
                    manifest.append({
                        "file": os.path.join(folder_label, out_name),
                        "source_file": fname,   # Keep for group train/val/test splitting
                        "label": folder_label,
                        "soft_targets": soft_targets,
                    })
                    clip_id += 1

    if os.path.exists(os.path.join(OUTPUT_DIR, "_tmp_chunk.wav")):
        os.remove(os.path.join(OUTPUT_DIR, "_tmp_chunk.wav"))

    with open(os.path.join(OUTPUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved {len(manifest)} filtered 3s clips to {OUTPUT_DIR}/manifest.json")


if __name__ == "__main__":
    main()