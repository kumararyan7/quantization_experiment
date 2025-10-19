def get_model_size(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params , trainable_params

def print_model_summary(models):
    for name , m in models.items():
        total , trainable = get_model_size(m)
        print (f"{name}:total ={total:,},trainable ={trainable:,}")
