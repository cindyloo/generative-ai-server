# Test grid for the CHI LBW: what to run and what to save

## Why
The paper needs one figure that shows what the pipeline can and cannot do: a grid of characters across body types and drawing styles, each marked as works, partly works or fails. We also want learning curves for the training figure. Running the wooden robot by hand took about an hour, so we'd like to run the grid as a batch on your side.

## Inputs
Could you generate the 16 input images too? Any image generator is fine. For the wooden robot I used Gemini in three styles:
- **ink:** a clean ink drawing of the character in a T-pose
- **kid T-pose:** the same character as a 7-year-old's drawing, in a T-pose
- **kid natural pose:** the same character as a 7-year-old's drawing, standing naturally

I can send the three robot images as examples. Please keep each character the same across its three styles, with one character per image on a plain background.

Put the images in one folder, with a `grid.csv` listing each image's id, file name, the prompt used to generate it and the rendering prompt. File names: `<id>_<body>_<style>_<object>.png`, e.g. `07_animal_kid-natural_tapir.png`.

| Body type | Object | Styles |
|---|---|---|
| Humanoid | Wooden robot (reference, already run by hand) | ink, kid T-pose, kid natural pose |
| Animal | Tapir | ink, kid T-pose, kid natural pose |
| Vehicle | Car | ink, kid T-pose, kid natural pose |
| Fish or bird | Fish | ink, kid T-pose, kid natural pose |
| Other | Teapot | ink, kid T-pose, kid natural pose |
| Humanoid | Stick figure | kid natural pose |

Generated images are fine for now. We may swap in real drawings for the final figure.

## Steps for each image
Run the same steps as the web app, with the same settings for every image:
1. **Render** with the image's prompt in "Cartoon animation" mode. Use a fixed seed if fal.ai allows it.
2. **Build the avatar:** classify, mesh, joints, rig. Then the T-pose step, if classify asks for it.
3. **Moves:** keep the clips that come with the model, and make two moves from words:
   - "waves arms in the air" (from the keyword library)
   - "scratches its head" (goes to the language model)
4. **Train** each move: match the target pose = 1.0, all other rewards 0, 300 tries, 3 rounds, each continuing from the best round. Use a fixed seed.
5. **Contrast run** for the robot, the tapir and the fish only: the "waves arms in the air" target again, with get the hands up high = 1.0 and match = 0.2.
6. **Video:** 5 s of the first trained move, with Clean studio, Stay still and Normal speed.

If a step does not apply (e.g. arm moves on a car), write `n/a` and the reason. If a step fails, retry once, then record the error and move on. Please don't fix results by hand: failures are results for this figure.

## What to save
One folder per image, named by its id:

| File | What |
|---|---|
| `input.png` | the image we sent |
| `render.png` | the fal.ai render |
| `tpose.png` | the T-pose image, if one was made |
| `avatar.json` | the avatar record: classify result, joints, rig type |
| `avatar.glb` | the rigged model |
| `avatar.usdz` | the AR export |
| `avatar-export.glb` | the model with every move baked in |
| `runs/<move>-<round>.json` | each training run's `export.json` |
| `runs/<move>-curve.json` | the episode history from `/events` |
| `runs/<move>.glb` | the learned move |
| `video.webm` | the 5 s video |
| `log.json` | start and end time of each step, errors, retries |

Plus one `results.csv` for the whole grid, with one row per image: id, body type, style, classify category and rig type, the last step completed, the time per step, the match after each round, errors, and the commit hashes of `codeai-hackathon` and `generative-ai-server`. Leave two empty columns, `label` (works / partly / fails) and `note`; we'll fill them in together.

## Cost
16 generated input images, about 16 Meshy meshes, 16 or more fal.ai renders and up to 16 T-pose images. Training runs on the server and costs nothing extra. The web app limits renders and T-poses per minute and per day, so the batch should wait between calls.

## Questions for you
- Can the render and the trainer take a fixed seed?
- Is it easier to run this through the web app's API (`/api/...`) or straight against `generative-ai-server`? Either is fine if the files above come out.
- Where should the results go? A shared Dropbox or Drive folder works for us.
- Is anything here hard to produce, or is something missing that you'd want in the figure?
