# 畫風與角色定妝提示詞準則

## 預設混搭畫風（平時風格 A ＋ 搞笑名場面切換風格 C 劇畫顏藝）
- `global_style_prompt`（風格 A：現代日系少年動畫平塗風）：
  `Japanese shonen action-comedy anime style, clean black ink lineart, flat cel shading, vibrant grounded palette, expressive anime acting`
- `style_presets.gekiga_gag`（風格 C：劇畫誇張熱血顏藝風，用於每話 2–4 格最關鍵的吐槽、震怒或中二覺醒反差格）：
  `Dramatic Japanese gekiga action-comedy manga style, heavy bold ink contours, intense angular ink hatching, deep black cast shadows, serious high-contrast cinematic lighting applied to comedic expression`
- `negative_prompt`:
  `3d render, photorealistic, blurry, lowres, deformed hands, extra fingers, watermark, signature, speech bubble, text, comic frame border`

## 角色定妝照（Stage 2 Character Anchor）組裝模板
- 正面／半身清晰立繪、純白或淺灰乾淨背景，避免複雜場景干擾 Stage 3 的圖像編輯主體抽取：
  `Character reference sheet, front three-quarter upper body portrait, clean neutral white background, crisp studio lighting, neutral expressive pose, {visual_tags}, {global_style_prompt}`

## 鏡頭語言建議詞庫（`shot_type`）
- 建立鏡頭：`establishing wide shot, high angle`
- 人物特寫：`close-up shot, dramatic rim lighting`
- 半身中景：`medium close-up, eye level`
- 雙人互動：`over-the-shoulder two-shot` / `medium two-shot, side angle`
- 情緒張力／劇畫顏藝：`extreme close-up, dramatic gekiga shadow lines, dutch tilt`

