from model_loader import load_models
from utils import print_model_summary
from benchmark import benchmark

if __name__ == "__main__":

    model_fp32,model_fp16,model_int8 = load_models()

    #model size comparison
    models ={
        "FP32": model_fp32,
        "FP16" : model_fp16,
        "INT8" : model_int8

    }
    print("\n Model Parameter Summary:")
    print_model_summary(models)

    # Inference benchmark
    print("\n Inference Speed Comparison:")
    print("FP32:")
    benchmark(model_fp32)
    print("\n INT8:")
    benchmark(model_int8)

    print("\n Quantization experiment Completed")
    print("Use Nvidia- smi to compare GPU memory usage")