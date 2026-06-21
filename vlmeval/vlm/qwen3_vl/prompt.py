from __future__ import annotations

import json
from pathlib import Path


class Qwen3VLPromptMixin:
    """
    Mixin class for Qwen3VLChat to build prompts consistent with Qwen3-VL README.

    Requires the following methods to be implemented in the subclass:
        - dump_image(line, dataset: str) -> str | list[str]

    Implements the following methods:
        - use_custom_prompt(dataset: str) -> bool
        - build_prompt(line, dataset: str) -> list[dict[str, str]]
    """

    def __init__(
        self,
        *args,
        use_custom_prompt: bool = True,
        text_helper_jsonl: str | None = None,
        text_helper_variant: str | None = None,
        text_helper_label: str = "Visual notes",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._use_custom_prompt = use_custom_prompt
        self.text_helper_jsonl = text_helper_jsonl
        self.text_helper_variant = text_helper_variant
        self.text_helper_label = text_helper_label
        self.text_helpers = self._load_text_helpers(text_helper_jsonl)

    def _load_text_helpers(self, path: str | None) -> dict[tuple[str, str, str], str]:
        helpers: dict[tuple[str, str, str], str] = {}
        if not path:
            return helpers
        helper_path = Path(path)
        if not helper_path.exists():
            raise FileNotFoundError(f"text_helper_jsonl does not exist: {helper_path}")
        with helper_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                benchmark = str(row.get("benchmark") or row.get("dataset") or "")
                index = str(row.get("index") or row.get("dataset_idx") or "")
                variant = str(row.get("helper_variant") or row.get("text_helper_variant") or "")
                text = str(row.get("helper_text") or row.get("text_helper_text") or "").strip()
                if benchmark and index and variant and text:
                    helpers[(benchmark, index, variant)] = text
        return helpers

    def _helper_for(self, line, dataset: str) -> str:
        if not self.text_helpers:
            return ""
        index = str(line["index"])
        if self.text_helper_variant:
            return self.text_helpers.get((dataset, index, self.text_helper_variant), "")
        candidates = [
            text
            for (benchmark, helper_index, _variant), text in self.text_helpers.items()
            if benchmark == dataset and helper_index == index
        ]
        return candidates[0] if candidates else ""

    def _inject_text_helper(self, prompt: str, line, dataset: str) -> str:
        helper = self._helper_for(line, dataset)
        if not helper:
            return prompt
        return f"{self.text_helper_label}:\n{helper}\n\n{prompt}"

    def set_dump_image(self, dump_image_func):
        self.dump_image_func = dump_image_func

    def dump_image(self, line, dataset):
        return self.dump_image_func(line)

    def use_custom_prompt(self, dataset: str) -> bool:
        from vlmeval.dataset import DATASET_TYPE
        dataset_type = DATASET_TYPE(dataset, default=None)

        if not self._use_custom_prompt:
            return False
        if dataset in {"SSI_Bench"}:
            return False
        # Follow Qwen3-VL convention: apply concise, task-specified prompts for MCQ/YN/VQA
        if dataset in {'MMMU_DEV_VAL', 'MMMU_TEST'}:
            return True
        if dataset_type == 'MCQ':
            return True
        if dataset_type == 'Y/N':
            return True
        if dataset_type == 'VQA':
            return True
        return False

    def build_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        from vlmeval.dataset import DATASET_TYPE

        if dataset in {'MMMU_DEV_VAL', 'MMMU_TEST'}:
            return self._build_mmmu_prompt(line, dataset)

        dataset_type = DATASET_TYPE(dataset, default=None)
        if dataset_type == 'MCQ':
            return self._build_mcq_prompt(line, dataset)
        if dataset_type == 'Y/N':
            return self._build_yorn_prompt(line, dataset)
        if dataset_type == 'VQA':
            return self._build_vqa_prompt(line, dataset)
        raise ValueError(f'Unsupported dataset: {dataset}')

    def _build_mmmu_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """Keep all images at the beginning; then a single user text message.
        Matches Qwen3-VL multi-image style shown in README examples.
        """
        import string

        import pandas as pd

        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        options = {cand: line[cand] for cand in string.ascii_uppercase if cand in line and not pd.isna(line[cand])}

        options_prompt = ''
        if len(options):
            options_prompt = 'Options:\n'
            for key, item in options.items():
                options_prompt += f'{key}. {item}\n'

        hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
        prompt = ''
        if hint is not None:
            prompt += f'Hint: {hint}\n'
        prompt += f'Question: {question}\n'
        if len(options):
            prompt += options_prompt
            prompt += 'Please select the correct answer from the options above.'
        prompt = self._inject_text_helper(prompt.rstrip(), line, dataset)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def _build_mcq_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """Multi-choice prompt: include options and require a single option letter.
        Keep images before the text per Qwen3-VL convention.
        """
        import string

        import pandas as pd

        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        options = {cand: line[cand] for cand in string.ascii_uppercase if cand in line and not pd.isna(line[cand])}

        options_prompt = ''
        if len(options):
            options_prompt = 'Options:\n'
            for key, item in options.items():
                options_prompt += f'{key}. {item}\n'

        hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
        prompt = ''
        if hint is not None:
            prompt += f'Hint: {hint}\n'
        prompt += f'Question: {question}\n'
        if len(options):
            prompt += options_prompt
            prompt += 'Answer with the option letter only.'
        prompt = self._inject_text_helper(prompt.rstrip(), line, dataset)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def _build_yorn_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """Yes/No prompt: require explicit yes or no answer only.
        Keep images before the text.
        """
        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        prompt = f'{question} Please answer yes or no.'
        prompt = self._inject_text_helper(prompt, line, dataset)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def _build_vqa_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        """VQA prompt: concise question with preference for short answers.
        Keep images before the text.
        """
        tgt_path = self.dump_image(line, dataset)
        question = line['question']
        prompt = question + '\nPlease answer concisely with short words or phrases when possible.'
        prompt = self._inject_text_helper(prompt, line, dataset)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return msgs
