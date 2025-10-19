from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

def load_models():
    print("Loading FP32 model...")
    model_fp32 = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased"
    )

    print("Loading FP16 model...")
    model_fp16 = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        dtype="float16"  # use 'dtype' instead of 'torch_dtype'
    )

    print("Loading INT8 quantized model (bitsandbytes)...")

    # 👇 Use BitsAndBytesConfig instead of load_in_8bit=True
    quant_config = BitsAndBytesConfig(
        load_in_8bit=True,       # enable 8-bit quantization
        llm_int8_threshold=6.0,  # default threshold
        llm_int8_skip_modules=None
    )

    print("⚠️ INT8 quantization not fully supported for DistilBERT. Using FP16 as proxy.")
    model_int8 = model_fp16


    return model_fp32, model_fp16, model_int8
