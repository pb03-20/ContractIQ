"""Chat LLM backends: a local Hugging Face model or the Hugging Face Inference API."""
import os


class HFLocalLLM:
    def __init__(self, model_name: str, max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
        self.max_new_tokens = max_new_tokens
        self.name = f"hf-local:{model_name}"

    def chat(self, messages: list[dict]) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class HFApiLLM:
    def __init__(self, model_name: str, max_new_tokens: int = 256):
        from huggingface_hub import InferenceClient

        self.client = InferenceClient(model=model_name, token=os.environ.get("HF_TOKEN"))
        self.max_new_tokens = max_new_tokens
        self.name = f"hf-api:{model_name}"

    def chat(self, messages: list[dict]) -> str:
        response = self.client.chat_completion(messages, max_tokens=self.max_new_tokens, temperature=0.0)
        return response.choices[0].message.content.strip()


def load_llm(backend: str, model_name: str, max_new_tokens: int):
    """None means extractive mode: answers are stitched from the retrieved clauses themselves."""
    if backend == "extractive":
        return None
    if backend == "hf-api":
        return HFApiLLM(model_name, max_new_tokens)
    if backend == "hf-local":
        return HFLocalLLM(model_name, max_new_tokens)
    raise ValueError(f"Unknown LLM backend {backend!r}")
