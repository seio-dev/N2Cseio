# 畫風與角色定妝提示詞準則

## 預設全域畫風（Seinen Manga / 青年漫畫風格）
- `global_style_prompt`:
  `Japanese seinen manga style, clean ink lineart, cel shading, muted atmospheric palette, consistent screen tone, cinematic lighting`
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
- 情緒張力：`low angle shot, dutch tilt`
