from transformers import AutoTokenizer,pipeline
import time 

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def benchmark(model,text ="I love studying AI and LLMs!"):
    nlp = pipeline("sentiment-analysis",model = model, tokenizer = tokenizer)
    start = time.time()
    out = nlp(text)
    duration = round(time.time()- start,3)
    print(out,"time:", duration ,"s")
    return duration
    