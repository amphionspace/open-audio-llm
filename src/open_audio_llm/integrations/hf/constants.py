"""Shared constants for the AmphionASR HuggingFace integration."""

DEFAULT_SPEECH_TOKEN = "<speech>"
START_TEXT_TOKEN = "<start_text>"
END_TEXT_TOKEN = "<end_text>"
START_SPEECH_TOKEN = "<start_speech>"
END_SPEECH_TOKEN = "<end_speech>"

SPECIAL_TOKENS = [
    DEFAULT_SPEECH_TOKEN,
    START_TEXT_TOKEN,
    END_TEXT_TOKEN,
    START_SPEECH_TOKEN,
    END_SPEECH_TOKEN,
]

CHAT_CONTENT_MACRO = """\
{%- macro render_content(content, user=false) -%}
    {%- if content is string -%}
        {{- content.replace('<audio>', '<start_speech><speech><end_speech>') if user else content -}}
    {%- elif content -%}
        {%- for part in content -%}
            {%- if part.type == 'text' -%}
                {{- part.text -}}
            {%- elif part.type in ['audio', 'input_audio', 'audio_url'] -%}
                {{- '<start_speech><speech><end_speech>' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
"""
