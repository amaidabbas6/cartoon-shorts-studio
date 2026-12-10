# Cartoon Shorts Studio

Type prompts → AI generates cartoon clips → the app joins them into a vertical
9:16 short with a caption on top (with emoji) and optional music, like a
"POV: ..." TikTok/Reels video.

## Start
Double-click **start.bat**. It opens http://127.0.0.1:5000 in your browser.

## Make real AI videos
Your PC has no big GPU, so clips are made in the cloud by **Replicate**
(Kling, Google Veo 3, Hailuo, Seedance, Wan — one account for all):
1. Sign up at https://replicate.com and add billing.
2. Copy your token from https://replicate.com/account/api-tokens
3. In the app: ⚙ Settings → paste token → Save. Choose "AI video (Replicate API)".

Without a token, **Demo mode** makes free placeholder clips so you can test.

## Tips for videos like the reference
- Keep the *Art style* and *Characters* text identical for every scene; the app adds them to every prompt.
- For the most consistent characters, make one picture of your characters and set it as each scene's **Start image**.
- Kling 2.5 gives the best cute 3D cartoon look; Veo 3 also makes sound and voices.
- Already have clips (e.g. from the Kling website)? Use "…or use my own clip" to just add the caption, layout and music.

Finished videos are saved in the `output` folder.

## 🔁 Remake a video (free, no API keys)
Copy the story, timing and layout of a video you like, with **your own characters**.
Open the **🔁 Remake a video** tab at the top of the app.

1. **Original video:** choose the video and click **Analyse**. The app measures its length,
   shots, big movements, layout (black bars, caption position) and sound, and saves clean
   first/last frames (no bars, no caption), key frames, a frame sheet and the sound.
2. **New characters:** give each one a name, who they replace, and their look. Change the
   setting too. **Save these characters** to reuse them in every video.
3. **What happens:** click **Copy** for the AI helper prompt and paste it into Gemini (attach the
   original video) or ChatGPT (attach the frame sheet). Paste its answer back and click
   **Fill in from answer**. You can also type the beats yourself.
4. **Prompts to use:** copy the ready prompts:
   - Picture 1 and 2: in ChatGPT/Gemini, with the clean first/last frame as reference.
   - Video clip(s): in Kling/Hailuo/Veo, Image to Video, start frame = picture 1,
     end frame = picture 2. Videos longer than 10 s are split into parts automatically.
5. **Finish:** upload your clip(s) and click **Make my video**. The app puts them in the same
   layout as the original (same picture position, caption size and place), can stretch them
   to the original's exact length, and adds your caption and sound.
   It also finds and removes the logos video sites add (like Kling's "AI" and "KlingAI 4.0"):
   **Remove** takes them off with no blur, **Zoom past them** zooms in just enough to hide them.

Your analyses are saved in the `remakes` folder, so you can come back later.
Tip: rewrite the caption in your own words, and add the trending sound inside
TikTok/Instagram when posting instead of reusing the original's sound.
