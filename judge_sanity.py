import json, os, random
from data import load_pairs
from generate_and_judge import load_dotenv, judge_pair, JUDGE_MODEL

load_dotenv()
random.seed(0)
from openai import OpenAI
client = OpenAI()

ds = load_pairs("test", apply_filter=False).select(range(300))
correct = 0

for i in range(300):
    desc = ds[i]["prompt"].split("Cartoon description:")[-1].replace("Caption:", "").strip()
    winner_is_a = random.random() < 0.5
    a, b = ((ds[i]["chosen"], ds[i]["rejected"]) if winner_is_a
            else (ds[i]["rejected"], ds[i]["chosen"]))
    v = judge_pair(client, desc, a, b)
    if v != "TIE" and (v == "A") == winner_is_a:
        correct += 1
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/300  running {correct/(i+1):.1%}")

