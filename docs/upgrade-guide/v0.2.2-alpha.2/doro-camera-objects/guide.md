---
kind: upgrade-guide
description: "RSI camera observations replace separate detection and geometry lists with objects."
---

# RSI camera observations

English | [中文](guide.zh.md)

## Change

RSI policies and clients of `POST /body/camera` and `POST /body/camera/refresh` now receive one `objects` array per observation. The former `visible`, `surfaceLandmarks.regions`, and `rgbdInBase` lists are absent. Existing recordings retain their original fields.

## Migration

1. In your `--rsi-policy` file and camera readers, read `category`, `centerM`, `sizeM`, `yawDeg` and `topM` from the same object. Check `frame` before using coordinates. Read the optional support height from `surfaceZ`.
2. Use `id` within the camera exposure only. Use a non-null `maskId` to find pixels in the recorded `ego_mask`. An object found only by depth can have a null `maskId` and an unknown category.
3. Start a new episode and request a named camera with `Observe`. Check that `objects` contains the measurements and that the JPEG still accompanies the tool result for an image-capable model.
