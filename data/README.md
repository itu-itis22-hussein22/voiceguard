# Data

No audio is stored in this repository. All datasets are read on Kaggle:

| Dataset | Kaggle source | License |
|---|---|---|
| ASVspoof 2019 LA | `hahunavth/asvspoof2019-la` | ODC-By |
| In-the-Wild | `abdallamohamed312/in-the-wild-audio-deepfake` | CC BY-SA 4.0 (original Hugging Face card) |
| Speech Accent Archive | `rtatman/speech-accent-archive` | CC BY-NC-SA |
| LibriSpeech dev-clean / test-clean | downloaded inside the job from `openslr.elda.org` (the `us.openslr.org` mirror has a broken certificate) | CC BY 4.0 |
| Our TTS speech (Piper, Kokoro) | output of the `voiceguard-k1-tts` Kaggle job | generated, built-in voices only |

Do not use VCTK for testing: ASVspoof 2019 was built from it.
Datasets are used for coursework only and are not redistributed.
