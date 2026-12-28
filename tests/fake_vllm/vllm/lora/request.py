class LoRARequest:
    def __init__(self, lora_name, lora_int_id, lora_path=""):
        assert lora_int_id >= 1 and lora_path
        self.name, self.id = lora_name, lora_int_id
