# ImageCompare (OpenCLIP Similarity)

ImageCompare is a lightweight iOS app that calculates how similar two images are using an on‑device CLIP encoder (OpenCLIP ViT‑B/32) via Core ML. Pick two photos from your library, tap “Compute Similarity,” and the app returns a cosine similarity score. All processing happens on device — no network calls.

## Important Notice
AI models can make mistakes. The similarity score is provided for reference only and should not replace your own judgment. Use at your discretion.

## Features
- On‑device inference: images never leave your device.
- Fast CLIP cosine similarity between two photos.
- Simple, accessible UI using the system Photos picker.
- Built‑in Licenses viewer and a clear usage disclaimer.

## How It Works
- The app loads an OpenCLIP image encoder exported to Core ML (`.mlmodelc` preferred, `.mlpackage` supported).
- Each image is center‑cropped and resized to the model’s expected size, embedded, L2‑normalized, then compared via cosine similarity.
- The model base name is defined in `ImageCompare/ContentView.swift` as `modelBaseName`.
- Preferred load order: compiled model in the bundle → uncompiled package in the bundle.

## Requirements
- Xcode 15 or later
- iOS 16.0+ (uses `PhotosPicker` from PhotosUI)

## Setup (Developers)
1. Add your model to the app bundle using one of these options:
   - Compiled: `ViT-B-32_laion2b_s34b_b79k_ImageEncoder.mlmodelc`
   - Uncompiled: `ViT-B-32_laion2b_s34b_b79k_ImageEncoder.mlpackage`
2. Ensure the file is added to the app target’s “Copy Bundle Resources”.
3. If you use a different filename, update `modelBaseName` in `ContentView.swift` to match (exclude the extension).
4. Build and run on device or simulator.

## Usage
- Tap each image placeholder to choose Image 1 and Image 2.
- Tap “Compute Similarity” to get a score (`-1.0` to `1.0`). Higher means more similar.
- Use the toolbar to view Licenses or read the Disclaimer.

Notes on interpretation:
- ~1.0: nearly identical or very similar
- ~0.5: related content
- ~0.0: likely unrelated
- Negative: dissimilar, possibly opposite content

These are rough guidelines; actual ranges depend on the model, images, and preprocessing.

## Privacy
- No analytics or tracking. See `PrivacyInfo.xcprivacy` in the project.
- Photos access is only used to let you select images and runs fully on device.
- Full Privacy Policy: https://sites.google.com/view/image-compare/home

## Support
- App guidance: Use the in‑app Disclaimer for important usage notes.
- Privacy Policy: https://sites.google.com/view/image-compare/home
- Report issues or ask questions: open a GitHub issue in this repository.
- When reporting, include: iOS version, device, steps to reproduce, and any on‑screen error messages.

## Troubleshooting
- “Model not found … .mlmodelc or .mlpackage”
  - Ensure the model file is included in the app bundle and its name matches `modelBaseName`.
  - Verify it appears under “Copy Bundle Resources” in your target settings.
- Photos not showing / permission denied
  - Check Settings → Privacy → Photos and allow access for the app.
- Slow or high CPU/GPU usage
  - The simulator runs CPU‑only; performance is better on real devices.
- Scores seem inconsistent
  - Try consistent cropping/framing and lighting; CLIP is robust but not perfect.

## Acknowledgements
- OpenCLIP — MIT License — https://github.com/mlfoundations/open_clip
- CLIP ViT‑B/32 ("laion2b_s34b_b79k") weights — MIT License — https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K

See `Licenses.txt` in the app bundle for full license text and recommended citations.
