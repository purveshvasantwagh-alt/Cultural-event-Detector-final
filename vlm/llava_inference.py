import gc
import importlib.util
import os
import re
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

from utils.config import (
    LLAVA_OFFLOAD_DIR,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    VLM_MAX_MEMORY_CPU,
    VLM_MAX_MEMORY_GPU,
    VLM_MODEL_NAME,
    VLM_USE_4BIT,
)


class LLaVAInference:
    """
    Memory-conscious LLaVA inference for Colab T4.
    """

    def __init__(self):
        print("\n[INFO] Loading LLaVA model...")

        self.use_gpu = torch.cuda.is_available()
        self.device = "cuda" if self.use_gpu else "cpu"
        self.input_device = torch.device("cuda:0" if self.use_gpu else "cpu")

        if self.use_gpu:
            print("[INFO] CUDA GPU detected.")
        else:
            print("[WARNING] No GPU detected. Falling back to CPU.")

        self.processor = AutoProcessor.from_pretrained(VLM_MODEL_NAME, use_fast=False)

        tokenizer = getattr(self.processor, "tokenizer", None)
        self.pad_token_id = None
        self.eos_token_id = None
        if tokenizer is not None:
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"
            self.pad_token_id = tokenizer.pad_token_id
            self.eos_token_id = tokenizer.eos_token_id

        self.use_4bit = False
        quant_config = None
        has_bitsandbytes = importlib.util.find_spec("bitsandbytes") is not None

        if self.use_gpu and VLM_USE_4BIT and has_bitsandbytes:
            try:
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                self.use_4bit = True
                print("[INFO] 4-bit quantization enabled.")
            except Exception as e:
                print(f"[WARNING] Could not create 4-bit config: {e}")
                self.use_4bit = False
        elif self.use_gpu and VLM_USE_4BIT and not has_bitsandbytes:
            print("[WARNING] bitsandbytes is not installed; using CPU offload instead of 4-bit.")

        load_kwargs = {
            "low_cpu_mem_usage": True,
            "offload_state_dict": True,
        }

        if self.use_gpu:
            load_kwargs.update({
                "torch_dtype": torch.float16,
                "device_map": "auto",
                "max_memory": {
                    0: VLM_MAX_MEMORY_GPU,
                    "cpu": VLM_MAX_MEMORY_CPU,
                },
                "offload_folder": LLAVA_OFFLOAD_DIR,
            })

            if self.use_4bit and quant_config is not None:
                load_kwargs["quantization_config"] = quant_config

            self.model = self._load_with_fallback(load_kwargs)
        else:
            self.model = LlavaForConditionalGeneration.from_pretrained(
                VLM_MODEL_NAME,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            self.model.to(self.device)

        self.model.eval()

        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

        if self.pad_token_id is not None and hasattr(self.model, "generation_config"):
            self.model.generation_config.pad_token_id = self.pad_token_id
        if self.eos_token_id is not None and hasattr(self.model, "generation_config"):
            self.model.generation_config.eos_token_id = self.eos_token_id

        print("[INFO] LLaVA loaded successfully.")

    def _load_with_fallback(self, load_kwargs):
        attempts = [
            load_kwargs,
            {**load_kwargs, "max_memory": {0: "8GiB", "cpu": VLM_MAX_MEMORY_CPU}},
            {**load_kwargs, "max_memory": {0: "7GiB", "cpu": VLM_MAX_MEMORY_CPU}},
        ]

        last_error = None
        for kwargs in attempts:
            try:
                return LlavaForConditionalGeneration.from_pretrained(
                    VLM_MODEL_NAME,
                    **kwargs,
                )
            except Exception as e:
                last_error = e
                print(f"[WARNING] Model load attempt failed: {e}")

        raise last_error

    @staticmethod
    def load_image(image_path: str):
        return Image.open(image_path).convert("RGB")

    @staticmethod
    def clean_response(response: str) -> str:
        response = (response or "").strip()
        response = response.strip('"').strip("'")

        if "ASSISTANT:" in response:
            response = response.split("ASSISTANT:")[-1].strip()

        response = re.sub(
            r"^\s*(question\s*\(revised\)|question|answer|response|caption|description)\s*:\s*",
            "",
            response,
            flags=re.IGNORECASE,
        )

        response = re.sub(r"^\s*[-•]+\s*", "", response)

        # Remove obvious prompt-echo tails.
        echo_markers = [
            r"\s*==+\s*question(?:\s*\(revised\))?\s*:\s*",
            r"\s*==+\s*answer\s*:\s*",
            r"\s*==+\s*response\s*:\s*",
            r"\n\s*question(?:\s*\(revised\))?\s*:\s*",
            r"\n\s*answer\s*:\s*",
            r"\n\s*response\s*:\s*",
        ]
        for marker in echo_markers:
            split_result = re.split(marker, response, maxsplit=1, flags=re.IGNORECASE)
            if split_result and split_result[0].strip():
                response = split_result[0].strip()

        response = re.sub(r"\s+", " ", response).strip()
        response = re.sub(r"\s+([,.!?;:])", r"\1", response)
        response = re.sub(r"([,.!?;:])([A-Za-z])", r"\1 \2", response)

        # If the model starts with a refusal and then continues with a concrete description,
        # keep the descriptive tail.
        refusal_with_tail = re.match(
            r"^(none|no cultural tradition(?: visible)?|no tradition(?: visible)?|cannot determine|can't determine|not enough information|hard to say|insufficient info|cannot confidently identify)\s*(?:[.\-:–—]\s*|\s+)(.+)$",
            response,
            flags=re.IGNORECASE,
        )
        if refusal_with_tail:
            tail = refusal_with_tail.group(2).strip()
            if len(tail) >= 8:
                response = tail

        lower = response.lower().strip()

        bare_refusals = {
            "none",
            "none.",
            "no cultural tradition",
            "no cultural tradition visible",
            "no tradition",
            "no tradition visible",
            "cannot determine",
            "can't determine",
            "not enough information",
            "hard to say",
            "insufficient info",
            "cannot confidently identify",
        }
        if lower in bare_refusals:
            return "The image is too ambiguous to identify confidently."

        compact = re.sub(r"[^A-Za-z]+", "", response)
        if len(compact) > 3 and compact.isupper():
            response = response.lower().title()

        return response.strip()

    def clear_cuda_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        gc.collect()

    def _model_generate(
        self,
        inputs,
        max_new_tokens,
        temperature,
        do_sample,
        top_p,
        repetition_penalty,
        min_new_tokens: Optional[int] = None,
    ):
        gen_kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": 3,
            "use_cache": False,
        }

        if self.pad_token_id is not None:
            gen_kwargs["pad_token_id"] = self.pad_token_id
        if self.eos_token_id is not None:
            gen_kwargs["eos_token_id"] = self.eos_token_id

        if min_new_tokens is not None:
            gen_kwargs["min_new_tokens"] = int(min_new_tokens)

        if do_sample:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False

        if self.use_gpu:
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    return self.model.generate(**inputs, **gen_kwargs)
        else:
            with torch.inference_mode():
                return self.model.generate(**inputs, **gen_kwargs)

    def _decode_generated(self, output_ids, input_len: int) -> str:
        generated_ids = output_ids[0][input_len:]
        response = self.processor.decode(generated_ids, skip_special_tokens=True)
        return self.clean_response(response)

    def _generate_with_retry(
        self,
        inputs,
        max_new_tokens: int,
        temperature: float,
        do_sample: bool,
        top_p: float,
        repetition_penalty: float,
        min_new_tokens: Optional[int] = None,
    ) -> str:
        attempts = [
            {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "do_sample": do_sample,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "min_new_tokens": min_new_tokens,
            },
            {
                "max_new_tokens": max(32, max_new_tokens // 2),
                "temperature": 0.0,
                "do_sample": False,
                "top_p": 1.0,
                "repetition_penalty": max(1.0, repetition_penalty),
                "min_new_tokens": None,
            },
        ]

        input_len = inputs["input_ids"].shape[1]
        last_error = None

        for i, attempt in enumerate(attempts, start=1):
            try:
                output = self._model_generate(
                    inputs=inputs,
                    max_new_tokens=attempt["max_new_tokens"],
                    temperature=attempt["temperature"],
                    do_sample=attempt["do_sample"],
                    top_p=attempt["top_p"],
                    repetition_penalty=attempt["repetition_penalty"],
                    min_new_tokens=attempt["min_new_tokens"],
                )
                return self._decode_generated(output, input_len)
            except RuntimeError as e:
                last_error = e
                if "out of memory" not in str(e).lower():
                    raise
                print(f"[WARNING] Generation OOM on attempt {i}; retrying with a smaller decoding budget.")
                self.clear_cuda_cache()

        if last_error is not None:
            raise last_error

        return ""

    def generate(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        do_sample: bool = False,
        top_p: float = TOP_P,
        repetition_penalty: float = 1.08,
        min_new_tokens: Optional[int] = None,
    ) -> str:
        image = self.load_image(image_path)

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        formatted_prompt = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
        )

        inputs = self.processor(
            images=image,
            text=formatted_prompt,
            return_tensors="pt",
        )

        inputs = {k: v.to(self.input_device) for k, v in inputs.items()}

        try:
            response = self._generate_with_retry(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                min_new_tokens=min_new_tokens,
            )
            return response
        finally:
            del inputs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_response(
        self,
        prompt: str,
        image_path: str,
        max_new_tokens: Optional[int] = None,
        temperature: float = TEMPERATURE,
        do_sample: bool = False,
        top_p: float = TOP_P,
        repetition_penalty: float = 1.08,
        min_new_tokens: Optional[int] = None,
    ):
        if max_new_tokens is None:
            return self.generate(
                image_path=image_path,
                prompt=prompt,
                temperature=temperature,
                do_sample=do_sample,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                min_new_tokens=min_new_tokens,
            )

        return self.generate(
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
        )


if __name__ == "__main__":
    sample_image = "data/test_images/sample.jpg"
    sample_prompt = "What cultural symbolism is represented in this image?"

    llava = LLaVAInference()

    try:
        response = llava.generate(
            image_path=sample_image,
            prompt=sample_prompt,
        )

        print("\n========================")
        print("LLaVA RESPONSE")
        print("========================\n")
        print(response)

    except Exception as e:
        print("\n[ERROR]")
        print(e)