代码快照：任务 43（阶段 2 重训）。= code-v7 + open-audio-llm #384（分支 `fix/enrollment-directivity`，7fe32fb8）对 `src/open_audio_llm/data/{ts_online,augment,catalog_dataset}.py` 的补丁（`patch -p1`，只有行号偏移）。
audio-data-contract-src：从 code-v7 复制。

为什么新开一份：12-14 回放听审第 048 条，真实会议注册音（远场、约 −50 dBFS 的女声）经训练时的注册音增强（quiet 叠绝对电平底噪、按含噪 RMS 定 SIR 的串音等）后只剩男声，答案却是女声的话。#384 让增强照加，但注册语音全程单独跟踪，增强新加的全部内容的最响 100 ms 限制在注册语音以下 5 dB（串音加入时 10 dB）；未触限的样本逐位不变。code-v7 保留原样（第五轮及以前的听审用它渲染）。
