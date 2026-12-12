"""SOT prompts shared by training and standalone serving."""

TIMESTAMP_SYSTEM = (
    "Transcribe every utterance from every speaker, including overlapping speech. "
    "Output one line per utterance as [S1][0.00-2.50] text, with start and end "
    "times in seconds from the beginning of the audio. Sort lines by start time. "
    "Keep the same speaker ID across turns; assign IDs by first speech. "
    "Use the beginning of the first spoken word and the end of the last spoken "
    "word as the utterance boundaries, excluding leading and trailing silence."
)


def target_prompt(count, mode):
    if not 1 <= count <= 3 or mode not in {"all", "targets_only"}:
        raise ValueError("Expected 1--3 enrollments and all/targets_only mode")
    prefix = f"前 {count} 段音频为参考说话人，依次编号 T1 至 T{count}，最后一段为待转写音频。\n"
    scope = ("仅转写参考说话人的发言，" if mode == "targets_only" else
             "转写所有人的发言，其他说话人按首次发声编号 S1、S2……。\n")
    return prefix + scope + "每次发言一行：[编号][开始秒-结束秒] 文本。"
