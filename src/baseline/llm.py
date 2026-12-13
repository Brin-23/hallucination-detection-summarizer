"""Local Transformers inference. No remote inference API is used."""
class QwenGreedy:
    def __init__(self, model_id, load_in_4bit=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for the configured 4-bit Colab run.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True) if load_in_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", quantization_config=quant,
            torch_dtype=torch.float16, trust_remote_code=False
        )
        self.max_new_tokens = 512

    def generate(self, prompt):
        import torch
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                     tokenize=True, return_dict=True,
                                                     return_tensors="pt").to(self.model.device)
        generation_config = self.model.generation_config
        generation_config.do_sample = False
        generation_config.num_beams = 1
        generation_config.temperature = None
        generation_config.top_p = None
        generation_config.top_k = None
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                         generation_config=generation_config, use_cache=True)
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:],
                                     skip_special_tokens=True).strip()
